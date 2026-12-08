"""Real-data fetch, Neo/odML loading, selection, extraction, surrogates, and calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
import xarray as xr
from scipy.stats import ks_2samp, wasserstein_distance

from readsync.circuits import CSCircuit
from readsync.generate import generate_batch
from readsync.hmm import FittedHMMResult, HMMParams, O2Observer, fit_hmm_ml
from readsync.io import load_results_zarr, save_results_zarr
from readsync.metrics import bootstrap_ci, calibrate_threshold, evaluate_scores, extract_alarms
from readsync.seeds import Phase, make_rngs
from readsync.types import (
    Condition,
    EvaluationConfig,
    GenParams,
    ObserversConfig,
    RealDataConfig,
    SpikeBatch,
    load_grid_config,
    load_observers_config,
    load_realdata_config,
)
from readsync.uea import (
    UEAMethod,
    _bin_spike_batch,
    _compute_window_grid,
    run_pairs_uea,
    run_uea,
)

KNOWN_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "l101210-001-02.nev": (
            "b617695399004bba70231a66709d30a2dfdc8c0e50291f630303e6a5481bcf43"
        ),
        "l101210-001.odml": (
            "0dc603947ac3978dd5551a02afed3195c305907a1bef86ca3e48ba7264185748"
        ),
    }
)

ISI_PPC_EDGES_MS: np.ndarray = np.concatenate(
    (
        np.arange(1.0, 20.0, 1.0, dtype=np.float64),
        np.arange(20.0, 205.0, 5.0, dtype=np.float64),
    )
)


@dataclass(frozen=True)
class UnitRecord:
    """Single recorded unit with spike times in seconds and sorting metadata."""

    channel_id: int
    unit_id: int
    is_sua: bool
    is_mua: bool
    is_noise: bool
    spike_times_s: np.ndarray
    snr: float = float("nan")


@dataclass(frozen=True)
class TrialRecord:
    """Behavioral trial alignment timestamp and condition labels."""

    trial_id: int
    performance_code: int
    trial_type: str
    stratum: str
    align_time_s: float


@dataclass(frozen=True)
class LoadedSession:
    """In-memory representation of a spike-sorted recording session."""

    session_id: str
    subject: str
    t_start_s: float
    t_stop_s: float
    units: tuple[UnitRecord, ...]
    trials: tuple[TrialRecord, ...]


@dataclass(frozen=True)
class UnitSelectionMetrics:
    """Per-unit quality, firing-rate, drift, and exclusion audit record."""

    channel_id: int
    unit_id: int
    is_sua: bool
    isi_violation_frac: float
    mean_rate_hz: float
    half_session_rel_drift: float
    block_presence_frac: float
    snr: float
    selected: bool
    exclusion_reason: str


@dataclass(frozen=True)
class ExclusionLog:
    """Complete unit, trial, and pair exclusion funnel for one recording session."""

    session_id: str
    n_total_units: int
    n_excluded_non_sua: int
    n_sua_units: int
    n_excluded_isi: int
    n_excluded_low_rate: int
    n_excluded_drift: int
    n_excluded_presence: int
    n_selected_units: int
    n_total_pairs: int
    n_excluded_same_electrode: int
    n_valid_pairs: int
    n_total_trials: int
    n_valid_trials: int
    trials_per_stratum: Mapping[str, int]
    unit_metrics: tuple[UnitSelectionMetrics, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize aggregate exclusion counts to a JSON-safe dictionary."""
        return {
            "session_id": self.session_id,
            "n_total_units": self.n_total_units,
            "n_excluded_non_sua": self.n_excluded_non_sua,
            "n_sua_units": self.n_sua_units,
            "n_excluded_isi": self.n_excluded_isi,
            "n_excluded_low_rate": self.n_excluded_low_rate,
            "n_excluded_drift": self.n_excluded_drift,
            "n_excluded_presence": self.n_excluded_presence,
            "n_selected_units": self.n_selected_units,
            "n_total_pairs": self.n_total_pairs,
            "n_excluded_same_electrode": self.n_excluded_same_electrode,
            "n_valid_pairs": self.n_valid_pairs,
            "n_total_trials": self.n_total_trials,
            "n_valid_trials": self.n_valid_trials,
            "trials_per_stratum": dict(self.trials_per_stratum),
        }


@dataclass(frozen=True)
class ExtractedSession:
    """Selected units, cross-electrode pairs, audit log, and dense trial SpikeBatches."""

    session_id: str
    subject: str
    selected_units: tuple[UnitRecord, ...]
    valid_pairs: np.ndarray  # int64, [n_valid_pairs, 2]
    exclusion_log: ExclusionLog
    batches_by_stratum: Mapping[str, SpikeBatch]
    clipped_multi_spike_bins: Mapping[str, int]


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_session_dir(cfg: RealDataConfig, session_id: str, base_dir: str | Path = ".") -> Path:
    return Path(base_dir) / cfg.dataset.data_dir / session_id


def fetch_session(
    cfg: RealDataConfig,
    session_id: str,
    *,
    base_dir: str | Path = ".",
    force: bool = False,
    verify_checksum: bool = True,
    allow_part_b: bool = False,
) -> dict[str, Path]:
    """Download one allowed recording session into the configured git-ignored data directory."""
    cfg.assert_session_allowed(session_id, allow_part_b=allow_part_b)
    spec = cfg.dataset.sessions[session_id]
    session_dir = _resolve_session_dir(cfg, session_id, base_dir=base_dir)
    session_dir.mkdir(parents=True, exist_ok=True)

    base_url = cfg.dataset.base_url.rstrip("/")
    files = {"odml": spec.odml_file, "nev": spec.nev_file}
    paths: dict[str, Path] = {}
    manifest_files: dict[str, dict[str, Any]] = {}

    for key, filename in files.items():
        url = f"{base_url}/{filename}"
        dest = session_dir / filename
        if force or not dest.exists() or dest.stat().st_size == 0:
            tmp = session_dir / f"{filename}.part"
            try:
                with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
                tmp.replace(dest)
            except Exception:
                if tmp.exists():
                    tmp.unlink()
                raise

        size_bytes = dest.stat().st_size
        if size_bytes <= 0:
            raise OSError(f"Downloaded file {dest} is empty")

        digest = _sha256_file(dest)
        expected = KNOWN_SHA256.get(filename)
        if verify_checksum and expected is not None and digest != expected:
            raise ValueError(
                f"SHA-256 mismatch for {dest}: got {digest}, expected {expected}"
            )
        paths[key] = dest
        manifest_files[key] = {
            "filename": filename,
            "url": url,
            "size_bytes": size_bytes,
            "sha256": digest,
        }

    manifest = {
        "dataset": cfg.dataset.primary,
        "repo": cfg.dataset.repo,
        "doi": cfg.dataset.doi,
        "license": cfg.dataset.license,
        "session_id": session_id,
        "subject": spec.subject,
        "fetched_utc": datetime.now(tz=UTC).isoformat(),
        "files": manifest_files,
    }
    manifest_path = session_dir / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    paths["manifest"] = manifest_path
    return paths


def _find_xml_section(parent: ET.Element, name: str) -> ET.Element | None:
    for sec in parent.findall("section"):
        if sec.findtext("name") == name:
            return sec
    return None


def _parse_int_list(values: Sequence[str | None]) -> list[int]:
    out: list[int] = []
    for raw in values:
        if not raw:
            continue
        cleaned = raw.strip().strip("[]")
        for token in cleaned.split(","):
            tok = token.strip()
            if tok:
                out.append(int(tok))
    return out


def _odml_time_to_seconds(value: float, unit_str: str | None) -> float:
    unit = (unit_str or "").strip().lower().replace(" ", "")
    if unit in {"1./30000*s", "1/30000*s"}:
        return value / 30_000.0
    if unit == "ms":
        return value / 1000.0
    if unit in {"s", "sec", ""}:
        return value
    raise ValueError(f"Unsupported odML time unit: {unit_str!r}")


def _derive_stratum(trial_type: str, stratify_by: str) -> str:
    if stratify_by == "grip_type":
        return trial_type[:2] if len(trial_type) >= 2 else trial_type
    if stratify_by == "trial_type":
        return trial_type
    raise ValueError(f"Unsupported stratify_by mode: {stratify_by!r}")


def parse_brochier_odml(
    odml_path: str | Path,
    *,
    align_event: str = "CUE-ON",
    stratify_by: str = "grip_type",
) -> tuple[dict[tuple[int, int], dict[str, Any]], tuple[TrialRecord, ...]]:
    """Parse unit sorting metadata and trial event timestamps from a Brochier odML XML file."""
    root = ET.parse(Path(odml_path)).getroot()

    unit_meta: dict[tuple[int, int], dict[str, Any]] = {}
    utah = _find_xml_section(root, "UtahArray")
    array_sec = _find_xml_section(utah, "Array") if utah is not None else None
    if array_sec is not None:
        for sec in array_sec.findall("section"):
            sec_name = sec.findtext("name") or ""
            if not sec_name.startswith("Electrode_"):
                continue
            channel_id = int(sec_name.split("_")[1])
            oss = _find_xml_section(sec, "OfflineSpikeSorting")
            if oss is None:
                continue

            props = {
                (p.findtext("name") or ""): [v.text for v in p.findall("value")]
                for p in oss.findall("property")
            }
            sua_ids = set(_parse_int_list(props.get("SUAIDs", ())))
            mua_ids = set(_parse_int_list(props.get("MUAID", ())))
            noise_ids = set(_parse_int_list(props.get("NoiseIDs", ())))

            snr_by_unit: dict[int, float] = {}
            for unit_sec in oss.findall("section"):
                uname = unit_sec.findtext("name") or ""
                if not uname.startswith("Unit_"):
                    continue
                uid = int(uname.split("_")[1])
                for prop in unit_sec.findall("property"):
                    if prop.findtext("name") == "SNR":
                        vals = [v.text for v in prop.findall("value") if v.text]
                        if vals:
                            snr_by_unit[uid] = float(vals[0])

            for uid in sua_ids | mua_ids | noise_ids:
                unit_meta[(channel_id, uid)] = {
                    "is_sua": uid in sua_ids,
                    "is_mua": uid in mua_ids,
                    "is_noise": uid in noise_ids,
                    "snr": snr_by_unit.get(uid, float("nan")),
                }

    trials: list[TrialRecord] = []
    rec_sec = _find_xml_section(root, "Recording")
    task_sec = _find_xml_section(rec_sec, "TaskSettings") if rec_sec is not None else None
    if task_sec is not None:
        for tr_sec in task_sec.findall("section"):
            tr_name = tr_sec.findtext("name") or ""
            if not tr_name.startswith("Trial_"):
                continue
            tr_props = {
                (p.findtext("name") or ""): [v.text for v in p.findall("value") if v.text]
                for p in tr_sec.findall("property")
            }
            dig_sec = _find_xml_section(tr_sec, "DigitalEvents")
            if dig_sec is None:
                continue

            align_time_s: float | None = None
            for ev_prop in dig_sec.findall("property"):
                if ev_prop.findtext("name") == align_event:
                    vals = [v.text for v in ev_prop.findall("value") if v.text]
                    if vals:
                        align_time_s = _odml_time_to_seconds(
                            float(vals[0]), ev_prop.findtext("unit")
                        )
                    break
            if align_time_s is None:
                continue

            trial_id = int(tr_props["TrialID"][0])
            perf_code = int(tr_props["PerformanceCode"][0])
            trial_type = str(tr_props["TrialType"][0])
            stratum = _derive_stratum(trial_type, stratify_by)
            trials.append(
                TrialRecord(
                    trial_id=trial_id,
                    performance_code=perf_code,
                    trial_type=trial_type,
                    stratum=stratum,
                    align_time_s=align_time_s,
                )
            )

    trials.sort(key=lambda tr: (tr.align_time_s, tr.trial_id))
    return unit_meta, tuple(trials)


def loaded_session_from_neo_segment(
    segment: Any,
    *,
    session_id: str,
    subject: str,
    trials: Sequence[TrialRecord],
    unit_metadata: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> LoadedSession:
    """Build a ``LoadedSession`` from a ``neo.Segment``, trial list, and unit annotations."""
    import quantities as pq

    t_start_s = float(segment.t_start.rescale(pq.s).magnitude)
    t_stop_s = float(segment.t_stop.rescale(pq.s).magnitude)

    units: list[UnitRecord] = []
    for st in segment.spiketrains:
        ch_id = int(st.annotations["channel_id"])
        u_id = int(st.annotations["unit_id"])
        meta = unit_metadata.get((ch_id, u_id), {}) if unit_metadata is not None else {}

        is_sua = bool(meta.get("is_sua", st.annotations.get("sua", False)))
        is_mua = bool(meta.get("is_mua", st.annotations.get("mua", False)))
        is_noise = bool(meta.get("is_noise", st.annotations.get("noise", False)))
        snr_raw = meta.get("snr", st.annotations.get("SNR", float("nan")))
        snr = float(snr_raw) if snr_raw is not None else float("nan")

        times_s = np.sort(np.asarray(st.times.rescale(pq.s).magnitude, dtype=np.float64))
        units.append(
            UnitRecord(
                channel_id=ch_id,
                unit_id=u_id,
                is_sua=is_sua,
                is_mua=is_mua,
                is_noise=is_noise,
                spike_times_s=times_s,
                snr=snr,
            )
        )

    units.sort(key=lambda u: (u.channel_id, u.unit_id))
    sorted_trials = tuple(sorted(trials, key=lambda tr: (tr.align_time_s, tr.trial_id)))
    return LoadedSession(
        session_id=session_id,
        subject=subject,
        t_start_s=t_start_s,
        t_stop_s=t_stop_s,
        units=tuple(units),
        trials=sorted_trials,
    )


def load_brochier_session(
    cfg: RealDataConfig,
    session_id: str,
    *,
    base_dir: str | Path = ".",
    allow_part_b: bool = False,
) -> LoadedSession:
    """Load one Brochier Blackrock NEV + odML session via Neo after verifying Part B lock."""
    cfg.assert_session_allowed(session_id, allow_part_b=allow_part_b)
    spec = cfg.dataset.sessions[session_id]
    session_dir = _resolve_session_dir(cfg, session_id, base_dir=base_dir)
    nev_path = session_dir / spec.nev_file
    odml_path = session_dir / spec.odml_file
    if not nev_path.exists():
        raise FileNotFoundError(f"NEV file not found (run fetch first): {nev_path}")
    if not odml_path.exists():
        raise FileNotFoundError(f"odML file not found (run fetch first): {odml_path}")

    import neo
    import quantities as pq

    unit_meta, trials = parse_brochier_odml(
        odml_path,
        align_event=cfg.extraction.align_event,
        stratify_by=cfg.extraction.stratify_by,
    )
    reader = neo.io.BlackrockIO(filename=str(nev_path), nsx_to_load=[])
    segment = reader.read_segment(load_waveforms=False)

    # Cross-verify odML alignment timestamps against NEV digital_input_port timestamps.
    dig_events = [ev for ev in segment.events if ev.name == "digital_input_port"]
    if dig_events and trials:
        dig_times_s = np.asarray(dig_events[0].times.rescale(pq.s).magnitude, dtype=np.float64)
        if dig_times_s.size > 0:
            max_err = max(float(np.min(np.abs(dig_times_s - tr.align_time_s))) for tr in trials)
            if max_err > 1e-3:
                raise RuntimeError(
                    f"Alignment timestamp mismatch between odML and NEV digital events: "
                    f"max_err={max_err:.6f}s"
                )

    return loaded_session_from_neo_segment(
        segment,
        session_id=session_id,
        subject=spec.subject,
        trials=trials,
        unit_metadata=unit_meta,
    )


def _filter_valid_trials(session: LoadedSession, cfg: RealDataConfig) -> tuple[TrialRecord, ...]:
    ext = cfg.extraction
    allowed_strata = set(ext.strata)
    valid: list[TrialRecord] = []
    for tr in session.trials:
        if ext.correct_trials_only and tr.performance_code != ext.performance_code:
            continue
        if tr.stratum not in allowed_strata:
            continue
        win_start = tr.align_time_s + ext.window_start_s
        win_end = tr.align_time_s + ext.window_end_s
        if win_start < session.t_start_s - 1e-9 or win_end > session.t_stop_s + 1e-9:
            continue
        valid.append(tr)
    valid.sort(key=lambda tr: (tr.align_time_s, tr.trial_id))
    return tuple(valid)


def _trial_spike_counts(
    spike_times_s: np.ndarray,
    trial_starts_s: np.ndarray,
    trial_ends_s: np.ndarray,
) -> np.ndarray:
    left = np.searchsorted(spike_times_s, trial_starts_s, side="left")
    right = np.searchsorted(spike_times_s, trial_ends_s, side="left")
    return (right - left).astype(np.int64)


def _compute_drift_and_presence(
    counts: np.ndarray,
    duration_s: float,
    block_trials: int,
) -> tuple[float, float, float]:
    rates = counts.astype(np.float64) / duration_s
    mean_rate = float(rates.mean()) if rates.size > 0 else 0.0
    if mean_rate <= 0.0 or rates.size < 2:
        rel_drift = float("inf") if rates.size >= 2 else 0.0
    else:
        half = rates.size // 2
        rel_drift = abs(float(rates[half:].mean()) - float(rates[:half].mean())) / mean_rate

    if counts.size == 0:
        presence = 0.0
    elif counts.size < block_trials:
        presence = float(np.mean(counts > 0))
    else:
        block_active = [
            bool(counts[start : start + block_trials].sum() > 0)
            for start in range(0, counts.size, block_trials)
        ]
        presence = float(np.mean(block_active))
    return mean_rate, rel_drift, presence


def select_units_and_pairs(
    session: LoadedSession,
    cfg: RealDataConfig,
    *,
    allow_part_b: bool = False,
) -> tuple[tuple[UnitRecord, ...], np.ndarray, tuple[TrialRecord, ...], ExclusionLog]:
    """Apply quality, rate, drift/presence, and same-electrode exclusions with full audit log."""
    cfg.assert_session_allowed(session.session_id, allow_part_b=allow_part_b)
    sel = cfg.selection
    ext = cfg.extraction

    valid_trials = _filter_valid_trials(session, cfg)
    if not valid_trials:
        raise ValueError(f"No valid trials found in session {session.session_id!r}")

    trial_starts = np.array([tr.align_time_s + ext.window_start_s for tr in valid_trials])
    trial_ends = np.array([tr.align_time_s + ext.window_end_s for tr in valid_trials])
    duration_s = ext.duration_s

    n_total = len(session.units)
    n_excluded_non_sua = 0
    n_sua = 0
    n_excluded_isi = 0
    n_excluded_low_rate = 0
    n_excluded_drift = 0
    n_excluded_presence = 0

    selected_units: list[UnitRecord] = []
    unit_metrics: list[UnitSelectionMetrics] = []

    for unit in session.units:
        times = unit.spike_times_s
        isi_viol = (
            float(np.mean(np.diff(times) < sel.isi_refractory_s)) if times.size >= 2 else 1.0
        )

        counts = _trial_spike_counts(times, trial_starts, trial_ends)
        mean_rate, rel_drift, presence = _compute_drift_and_presence(
            counts, duration_s, sel.drift_criterion.presence_block_trials
        )

        if unit.is_sua:
            n_sua += 1
        if sel.require_sua and not unit.is_sua:
            n_excluded_non_sua += 1
            reason = "non_sua"
        else:
            if isi_viol > sel.max_isi_violation_frac:
                n_excluded_isi += 1
                reason = "isi_violation"
            elif mean_rate < sel.min_firing_rate_hz:
                n_excluded_low_rate += 1
                reason = "low_rate"
            elif rel_drift > sel.drift_criterion.max_half_session_rel_drift:
                n_excluded_drift += 1
                reason = "high_drift"
            elif presence < sel.drift_criterion.min_block_presence_frac:
                n_excluded_presence += 1
                reason = "low_presence"
            else:
                reason = "selected"
                selected_units.append(unit)

        unit_metrics.append(
            UnitSelectionMetrics(
                channel_id=unit.channel_id,
                unit_id=unit.unit_id,
                is_sua=unit.is_sua,
                isi_violation_frac=isi_viol,
                mean_rate_hz=mean_rate,
                half_session_rel_drift=rel_drift,
                block_presence_frac=presence,
                snr=unit.snr,
                selected=(reason == "selected"),
                exclusion_reason=reason,
            )
        )

    n_sel = len(selected_units)
    n_total_pairs = n_sel * (n_sel - 1) // 2
    valid_pairs_list: list[tuple[int, int]] = []
    n_excluded_same_el = 0
    for i in range(n_sel):
        ch_i = selected_units[i].channel_id
        for j in range(i + 1, n_sel):
            if sel.exclude_same_electrode_pairs and ch_i == selected_units[j].channel_id:
                n_excluded_same_el += 1
                continue
            valid_pairs_list.append((i, j))

    valid_pairs = (
        np.asarray(valid_pairs_list, dtype=np.int64)
        if valid_pairs_list
        else np.zeros((0, 2), dtype=np.int64)
    )

    trials_per_stratum = {
        stratum: sum(1 for tr in valid_trials if tr.stratum == stratum)
        for stratum in ext.strata
    }

    log = ExclusionLog(
        session_id=session.session_id,
        n_total_units=n_total,
        n_excluded_non_sua=n_excluded_non_sua,
        n_sua_units=n_sua,
        n_excluded_isi=n_excluded_isi,
        n_excluded_low_rate=n_excluded_low_rate,
        n_excluded_drift=n_excluded_drift,
        n_excluded_presence=n_excluded_presence,
        n_selected_units=n_sel,
        n_total_pairs=n_total_pairs,
        n_excluded_same_electrode=n_excluded_same_el,
        n_valid_pairs=int(valid_pairs.shape[0]),
        n_total_trials=len(session.trials),
        n_valid_trials=len(valid_trials),
        trials_per_stratum=MappingProxyType(trials_per_stratum),
        unit_metrics=tuple(unit_metrics),
    )
    return tuple(selected_units), valid_pairs, valid_trials, log


def extract_session_trials(
    session: LoadedSession,
    cfg: RealDataConfig,
    *,
    allow_part_b: bool = False,
) -> ExtractedSession:
    """Select units/pairs and extract dense boolean ``SpikeBatch`` tensors per stratum."""
    selected_units, valid_pairs, valid_trials, exclusion_log = select_units_and_pairs(
        session, cfg, allow_part_b=allow_part_b
    )
    ext = cfg.extraction
    dt = ext.dt_s
    n_steps = ext.n_steps
    n_units = len(selected_units)

    batches: dict[str, SpikeBatch] = {}
    clipped_counts: dict[str, int] = {}

    for stratum in ext.strata:
        st_trials = [tr for tr in valid_trials if tr.stratum == stratum]
        n_tr = len(st_trials)
        arr = np.zeros((n_tr, n_units, n_steps), dtype=np.bool_)
        n_clipped = 0

        for r, tr in enumerate(st_trials):
            t0_abs = tr.align_time_s + ext.window_start_s
            t1_abs = tr.align_time_s + ext.window_end_s
            for u_idx, unit in enumerate(selected_units):
                times = unit.spike_times_s
                i0 = int(np.searchsorted(times, t0_abs, side="left"))
                i1 = int(np.searchsorted(times, t1_abs, side="left"))
                if i1 <= i0:
                    continue
                rel = times[i0:i1] - t0_abs
                bins = np.floor(rel / dt).astype(np.int64)
                bins = bins[(bins >= 0) & (bins < n_steps)]
                if bins.size == 0:
                    continue
                uniq = np.unique(bins)
                n_clipped += int(bins.size - uniq.size)
                arr[r, u_idx, uniq] = True

        batches[stratum] = SpikeBatch(x=torch.from_numpy(arr), dt=dt, t0=ext.window_start_s)
        clipped_counts[stratum] = n_clipped

    return ExtractedSession(
        session_id=session.session_id,
        subject=session.subject,
        selected_units=selected_units,
        valid_pairs=valid_pairs,
        exclusion_log=exclusion_log,
        batches_by_stratum=MappingProxyType(batches),
        clipped_multi_spike_bins=MappingProxyType(clipped_counts),
    )


def save_extracted_session(
    extracted: ExtractedSession,
    cfg: RealDataConfig,
    output_path: str | Path,
    *,
    phase: str = "realdata_part_a",
) -> Path:
    """Persist extracted Part A SpikeBatches, unit/pair tables, and exclusion log to Zarr."""
    n_units = len(extracted.selected_units)
    n_pairs = int(extracted.valid_pairs.shape[0])
    n_steps = cfg.extraction.n_steps
    time_s = cfg.extraction.window_start_s + (np.arange(n_steps, dtype=np.float64) + 0.5) * (
        cfg.extraction.dt_s
    )

    data_vars: dict[str, Any] = {
        "unit_channel_id": (
            ("unit",),
            np.array([u.channel_id for u in extracted.selected_units], dtype=np.int64),
        ),
        "unit_id": (
            ("unit",),
            np.array([u.unit_id for u in extracted.selected_units], dtype=np.int64),
        ),
        "unit_is_sua": (
            ("unit",),
            np.array([u.is_sua for u in extracted.selected_units], dtype=np.bool_),
        ),
        "unit_snr": (
            ("unit",),
            np.array([u.snr for u in extracted.selected_units], dtype=np.float64),
        ),
        "valid_pairs": (("pair", "pair_member"), extracted.valid_pairs.astype(np.int64)),
    }
    coords: dict[str, Any] = {
        "unit": np.arange(n_units, dtype=np.int64),
        "pair": np.arange(n_pairs, dtype=np.int64),
        "pair_member": np.array([0, 1], dtype=np.int64),
        "time_s": time_s,
    }

    for stratum, batch in extracted.batches_by_stratum.items():
        trial_dim = f"trial_{stratum}"
        coords[trial_dim] = np.arange(batch.n_trials, dtype=np.int64)
        data_vars[f"spikes_{stratum}"] = (
            (trial_dim, "unit", "time_s"),
            batch.x.detach().cpu().numpy().astype(np.bool_),
        )

    um = extracted.exclusion_log.unit_metrics
    coords["all_unit"] = np.arange(len(um), dtype=np.int64)
    data_vars["audit_channel_id"] = (
        ("all_unit",),
        np.array([m.channel_id for m in um], dtype=np.int64),
    )
    data_vars["audit_unit_id"] = (
        ("all_unit",),
        np.array([m.unit_id for m in um], dtype=np.int64),
    )
    data_vars["audit_is_sua"] = (
        ("all_unit",),
        np.array([m.is_sua for m in um], dtype=np.bool_),
    )
    data_vars["audit_isi_violation_frac"] = (
        ("all_unit",),
        np.array([m.isi_violation_frac for m in um], dtype=np.float64),
    )
    data_vars["audit_mean_rate_hz"] = (
        ("all_unit",),
        np.array([m.mean_rate_hz for m in um], dtype=np.float64),
    )
    data_vars["audit_half_session_rel_drift"] = (
        ("all_unit",),
        np.array([m.half_session_rel_drift for m in um], dtype=np.float64),
    )
    data_vars["audit_block_presence_frac"] = (
        ("all_unit",),
        np.array([m.block_presence_frac for m in um], dtype=np.float64),
    )
    data_vars["audit_snr"] = (
        ("all_unit",),
        np.array([m.snr for m in um], dtype=np.float64),
    )
    data_vars["audit_selected"] = (
        ("all_unit",),
        np.array([m.selected for m in um], dtype=np.bool_),
    )
    data_vars["audit_exclusion_reason"] = (
        ("all_unit",),
        np.array([m.exclusion_reason for m in um], dtype=str),
    )

    ds = xr.Dataset(data_vars=data_vars, coords=coords)
    extra_attrs = {
        "session_id": extracted.session_id,
        "subject": extracted.subject,
        "dt_s": cfg.extraction.dt_s,
        "t0_s": cfg.extraction.window_start_s,
        "strata": list(extracted.batches_by_stratum.keys()),
        "exclusion_summary": extracted.exclusion_log.to_summary_dict(),
        "clipped_multi_spike_bins": dict(extracted.clipped_multi_spike_bins),
    }
    return save_results_zarr(
        ds,
        output_path,
        phase=phase,
        config_hash=cfg.config_hash(),
        extra_attrs=extra_attrs,
    )


def load_extracted_session(path: str | Path) -> ExtractedSession:
    """Reload an ``ExtractedSession`` from a provenance-checked Zarr store."""
    ds = load_results_zarr(path, load_into_memory=True, validate_provenance=True)
    dt_s = float(ds.attrs["dt_s"])
    t0_s = float(ds.attrs["t0_s"])
    strata = [str(s) for s in ds.attrs["strata"]]

    unit_is_sua = (
        ds["unit_is_sua"].values
        if "unit_is_sua" in ds
        else np.ones(int(ds.sizes["unit"]), dtype=np.bool_)
    )
    selected_units = tuple(
        UnitRecord(
            channel_id=int(ch),
            unit_id=int(uid),
            is_sua=bool(is_sua),
            is_mua=not bool(is_sua),
            is_noise=False,
            spike_times_s=np.empty(0, dtype=np.float64),
            snr=float(snr),
        )
        for ch, uid, is_sua, snr in zip(
            ds["unit_channel_id"].values,
            ds["unit_id"].values,
            unit_is_sua,
            ds["unit_snr"].values,
            strict=True,
        )
    )
    valid_pairs = np.asarray(ds["valid_pairs"].values, dtype=np.int64)

    unit_metrics = tuple(
        UnitSelectionMetrics(
            channel_id=int(ds["audit_channel_id"].values[k]),
            unit_id=int(ds["audit_unit_id"].values[k]),
            is_sua=bool(ds["audit_is_sua"].values[k]),
            isi_violation_frac=float(ds["audit_isi_violation_frac"].values[k]),
            mean_rate_hz=float(ds["audit_mean_rate_hz"].values[k]),
            half_session_rel_drift=float(ds["audit_half_session_rel_drift"].values[k]),
            block_presence_frac=float(ds["audit_block_presence_frac"].values[k]),
            snr=float(ds["audit_snr"].values[k]),
            selected=bool(ds["audit_selected"].values[k]),
            exclusion_reason=str(ds["audit_exclusion_reason"].values[k]),
        )
        for k in range(int(ds.sizes["all_unit"]))
    )

    ex = ds.attrs["exclusion_summary"]
    exclusion_log = ExclusionLog(
        session_id=str(ex["session_id"]),
        n_total_units=int(ex["n_total_units"]),
        n_excluded_non_sua=int(ex["n_excluded_non_sua"]),
        n_sua_units=int(ex["n_sua_units"]),
        n_excluded_isi=int(ex["n_excluded_isi"]),
        n_excluded_low_rate=int(ex["n_excluded_low_rate"]),
        n_excluded_drift=int(ex["n_excluded_drift"]),
        n_excluded_presence=int(ex["n_excluded_presence"]),
        n_selected_units=int(ex["n_selected_units"]),
        n_total_pairs=int(ex["n_total_pairs"]),
        n_excluded_same_electrode=int(ex["n_excluded_same_electrode"]),
        n_valid_pairs=int(ex["n_valid_pairs"]),
        n_total_trials=int(ex["n_total_trials"]),
        n_valid_trials=int(ex["n_valid_trials"]),
        trials_per_stratum=MappingProxyType(
            {str(k): int(v) for k, v in ex["trials_per_stratum"].items()}
        ),
        unit_metrics=unit_metrics,
    )

    batches = {
        stratum: SpikeBatch(
            x=torch.from_numpy(np.asarray(ds[f"spikes_{stratum}"].values, dtype=np.bool_)),
            dt=dt_s,
            t0=t0_s,
        )
        for stratum in strata
    }
    clipped = {str(k): int(v) for k, v in ds.attrs["clipped_multi_spike_bins"].items()}

    return ExtractedSession(
        session_id=str(ds.attrs["session_id"]),
        subject=str(ds.attrs["subject"]),
        selected_units=selected_units,
        valid_pairs=valid_pairs,
        exclusion_log=exclusion_log,
        batches_by_stratum=MappingProxyType(batches),
        clipped_multi_spike_bins=MappingProxyType(clipped),
    )


def _reflect_indices(indices: np.ndarray, n_steps: int) -> np.ndarray:
    if n_steps <= 1:
        return np.zeros_like(indices)
    out = indices.copy()
    # Reflection avoids artificial boundary pile-up at bins 0 and T-1.
    neg = out < 0
    out[neg] = -out[neg]
    over = out >= n_steps
    out[over] = 2 * (n_steps - 1) - out[over]
    return np.clip(out, 0, n_steps - 1)


def dither_spike_batch(
    batch: SpikeBatch,
    half_width_s: float,
    *,
    rng: np.random.Generator,
    preserve_counts: bool = True,
) -> SpikeBatch:
    """Apply independent uniform spike dithering within ``[-half_width_s, +half_width_s]``.

    Spikes are displaced independently per trial, neuron, and spike with boundary reflection.
    When ``preserve_counts=True``, rare within-neuron bin collisions are resolved uniformly among
    unoccupied bins inside the spike's dither window so per-trial, per-neuron spike counts are
    conserved without coupling across neurons.
    """
    if half_width_s < 0.0:
        raise ValueError(f"half_width_s must be >= 0, got {half_width_s}")
    half_w = round(half_width_s / batch.dt)
    if half_w == 0:
        return SpikeBatch(x=batch.x.clone(), dt=batch.dt, t0=batch.t0)

    x_np = batch.x.detach().cpu().numpy()
    n_trials, n_neurons, n_steps = x_np.shape
    out = np.zeros_like(x_np, dtype=np.bool_)

    r_idx, n_idx, t_idx = np.nonzero(x_np)
    if t_idx.size == 0:
        return SpikeBatch(
            x=torch.from_numpy(out).to(device=batch.x.device), dt=batch.dt, t0=batch.t0
        )

    deltas = rng.integers(-half_w, half_w + 1, size=t_idx.size)
    targets = _reflect_indices(t_idx + deltas, n_steps)

    if not preserve_counts:
        out[r_idx, n_idx, targets] = True
        return SpikeBatch(
            x=torch.from_numpy(out).to(device=batch.x.device), dt=batch.dt, t0=batch.t0
        )

    flat_keys = (r_idx * n_neurons + n_idx) * n_steps + targets
    row_ids = r_idx * n_neurons + n_idx
    if np.unique(flat_keys).size == flat_keys.size:
        out[r_idx, n_idx, targets] = True
    else:
        # Resolve collisions only on (trial, neuron) rows with duplicate target bins.
        uniq_rows, row_starts, row_counts = np.unique(
            row_ids, return_index=True, return_counts=True
        )
        for row_id, start, count in zip(uniq_rows, row_starts, row_counts, strict=True):
            r = int(row_id // n_neurons)
            n = int(row_id % n_neurons)
            sl = slice(int(start), int(start + count))
            row_targets = targets[sl]
            if np.unique(row_targets).size == row_targets.size:
                out[r, n, row_targets] = True
                continue
            row_spikes = t_idx[sl]
            row = out[r, n]
            order = rng.permutation(row_spikes.size)
            for idx in order:
                tgt = int(row_targets[idx])
                if not row[tgt]:
                    row[tgt] = True
                    continue
                t0 = max(0, int(row_spikes[idx]) - half_w)
                t1 = min(n_steps, int(row_spikes[idx]) + half_w + 1)
                free = np.flatnonzero(~row[t0:t1])
                if free.size > 0:
                    choice = int(free[int(rng.integers(0, free.size))])
                    row[t0 + choice] = True
                else:
                    # Expand to nearest unoccupied bin in the trial so counts remain exact.
                    all_free = np.flatnonzero(~row)
                    if all_free.size > 0:
                        origin = int(row_spikes[idx])
                        nearest = int(all_free[int(np.argmin(np.abs(all_free - origin)))])
                        row[nearest] = True

    return SpikeBatch(
        x=torch.from_numpy(out).to(device=batch.x.device),
        dt=batch.dt,
        t0=batch.t0,
    )


def generate_dither_surrogates(
    batch: SpikeBatch,
    *,
    half_width_s: float,
    n_surrogates: int,
    rng: np.random.Generator,
    preserve_counts: bool = True,
) -> list[SpikeBatch]:
    """Generate ``n_surrogates`` independent spike-dithered copies of ``batch``."""
    if n_surrogates < 1:
        raise ValueError(f"n_surrogates must be >= 1, got {n_surrogates}")
    return [
        dither_spike_batch(batch, half_width_s, rng=rng, preserve_counts=preserve_counts)
        for _ in range(n_surrogates)
    ]


def simulate_from_hmm_params(
    params: HMMParams,
    *,
    n_trials: int,
    n_steps: int,
    rng: np.random.Generator,
    t0: float = 0.0,
) -> SpikeBatch:
    """Simulate dense boolean spike trains directly from a fitted ``HMMParams`` instance."""
    p_bg = params.p_bg.detach().cpu().numpy()  # [K, N]
    pi_z = params.pi_z.detach().cpu().numpy()  # [K]
    P_z = params.P_z.detach().cpu().numpy()  # [K, K]
    pi_s = params.pi_s.detach().cpu().numpy()  # [2]
    a_t_arr = params.a_t.detach().cpu().numpy()
    b_val = float(params.b.detach().cpu().item())
    q_val = float(params.q.detach().cpu().item())
    phi_val = float(params.phi.detach().cpu().item())

    n_gain, n_neurons = p_bg.shape
    if n_gain != 2:
        raise ValueError(
            f"simulate_from_hmm_params currently supports K=2 gain states, got {n_gain}"
        )

    a_seq = (
        np.full(n_steps, float(a_t_arr), dtype=np.float64)
        if a_t_arr.ndim == 0
        else np.asarray(a_t_arr, dtype=np.float64)
    )
    if a_seq.shape[0] != n_steps:
        raise ValueError(f"a_t length {a_seq.shape[0]} does not match n_steps {n_steps}")

    p01 = float(P_z[0, 1])
    p10 = float(P_z[1, 0])

    # Simulate gain chain Z_t in {0, 1} across trials.
    z = np.zeros((n_trials, n_steps), dtype=np.int8)
    z[:, 0] = (rng.random(n_trials) < float(pi_z[1])).astype(np.int8)
    u_z = rng.random((n_trials, n_steps - 1))
    for t in range(1, n_steps):
        prev = z[:, t - 1]
        p_stay1 = np.where(prev == 0, p01, 1.0 - p10)
        z[:, t] = (u_z[:, t - 1] < p_stay1).astype(np.int8)

    # Simulate synchrony chain S_t in {0, 1} across trials.
    s = np.zeros((n_trials, n_steps), dtype=np.bool_)
    if q_val > 0.0 and (float(pi_s[1]) > 0.0 or float(a_seq.max()) > 0.0):
        s[:, 0] = rng.random(n_trials) < float(pi_s[1])
        u_s = rng.random((n_trials, n_steps - 1))
        for t in range(1, n_steps):
            prev_s = s[:, t - 1]
            p_next1 = np.where(prev_s, 1.0 - b_val, a_seq[t])
            s[:, t] = u_s[:, t - 1] < p_next1

    # Gather background probabilities [R, N, T].
    p_base = np.transpose(p_bg[z], (0, 2, 1))
    if params.rate_compensation and q_val > 0.0:
        qf = q_val * phi_val
        p_comp = np.clip((p_base - qf) / max(1e-12, 1.0 - qf), 0.0, 1.0)
        p_eff = np.where(s[:, None, :], p_comp, p_base)
    else:
        p_eff = p_base

    bg = rng.random((n_trials, n_neurons, n_steps)) < p_eff
    if q_val > 0.0:
        events = s & (rng.random((n_trials, n_steps)) < q_val)
        if phi_val >= 1.0 - 1e-12:
            spikes = bg | events[:, None, :]
        else:
            part = events[:, None, :] & (rng.random((n_trials, n_neurons, n_steps)) < phi_val)
            spikes = bg | part
    else:
        spikes = bg

    return SpikeBatch(x=torch.from_numpy(spikes), dt=params.dt, t0=t0)


def extract_hmm_summary(result: FittedHMMResult) -> dict[str, float]:
    """Extract interpretable physical parameters from a fitted pair ``FittedHMMResult``."""
    base = result.summary_dict()
    lam = np.asarray(base["lambda_bar_hz"], dtype=np.float64)
    if lam.size != 2:
        raise ValueError(f"extract_hmm_summary requires a 2-neuron fit, got N={lam.size}")
    gains = np.asarray(base["gains"], dtype=np.float64)
    pi_z = result.params.pi_z.detach().cpu().numpy()

    cv_g = float(base["cv_g"])  # type: ignore[arg-type]
    tau_g_ms = float(base["tau_g_s"]) * 1000.0  # type: ignore[arg-type]
    phi_val = float(base["phi"])  # type: ignore[arg-type]

    if result.include_synchrony:
        nu_hz = float(base["nu_hz"])  # type: ignore[arg-type]
        tau_s_ms = float(base["tau_s_s"]) * 1000.0  # type: ignore[arg-type]
        a_arr = result.params.a_t.detach().cpu().numpy()
        a_val = float(a_arr.mean()) if a_arr.ndim > 0 else float(a_arr)
        b_val = float(result.params.b.detach().cpu().item())
        onset_hz = a_val / result.params.dt
        p_s_stat = a_val / max(a_val + b_val, 1e-12)
        episode_excess_hz = nu_hz * (phi_val**2)
        time_avg_excess_hz = p_s_stat * episode_excess_hz
    else:
        nu_hz = 0.0
        tau_s_ms = float("nan")
        onset_hz = 0.0
        p_s_stat = 0.0
        episode_excess_hz = 0.0
        time_avg_excess_hz = 0.0

    return {
        "lambda_0_hz": float(lam[0]),
        "lambda_1_hz": float(lam[1]),
        "lambda_mean_hz": float(lam.mean()),
        "cv_g": cv_g,
        "tau_g_ms": tau_g_ms,
        "pi_high": float(pi_z[1]),
        "g_low": float(gains[0]),
        "g_high": float(gains[1]),
        "nu_hz": nu_hz,
        "phi": phi_val,
        "tau_s_ms": tau_s_ms,
        "onset_hz": onset_hz,
        "p_s_stationary": p_s_stat,
        "episode_excess_hz": episode_excess_hz,
        "time_avg_excess_hz": time_avg_excess_hz,
        "log_likelihood": float(result.log_likelihood),
    }


def compute_pair_ppc_summary(
    batch: SpikeBatch,
    *,
    ccg_max_lag_s: float = 0.050,
    window_s: float = 0.100,
    isi_bin_edges_ms: np.ndarray = ISI_PPC_EDGES_MS,
) -> dict[str, Any]:
    """Compute ISI, cross-correlogram, window-coincidence, and Fano-factor summaries for a pair."""
    if batch.n_neurons != 2:
        raise ValueError(f"Expected pair SpikeBatch with N=2, got N={batch.n_neurons}")

    x = batch.x.detach().cpu().numpy()  # [R, 2, T]
    n_trials, _, n_steps = x.shape
    dt = batch.dt
    dt_ms = dt * 1000.0

    # 1. ISI distribution pooled across both neurons and all trials.
    isi_chunks: list[np.ndarray] = []
    for r in range(n_trials):
        for n in range(2):
            idx = np.flatnonzero(x[r, n])
            if idx.size >= 2:
                isi_chunks.append(np.diff(idx).astype(np.float64) * dt_ms)
    isis_ms = np.concatenate(isi_chunks) if isi_chunks else np.empty(0, dtype=np.float64)
    if isis_ms.size > 0:
        hist_counts, _ = np.histogram(isis_ms, bins=isi_bin_edges_ms)
        # Normalize by total ISI count (including tails > max edge) for unbiased density mass.
        isi_hist = hist_counts.astype(np.float64) / float(isis_ms.size)
        isi_mean = float(isis_ms.mean())
        isi_cv = float(isis_ms.std(ddof=0) / isi_mean) if isi_mean > 0.0 else float("nan")
        isi_short_3ms = float(np.mean(isis_ms < 3.0))
    else:
        isi_hist = np.zeros(len(isi_bin_edges_ms) - 1, dtype=np.float64)
        isi_mean = float("nan")
        isi_cv = float("nan")
        isi_short_3ms = float("nan")

    # 2. Cross-correlogram (coincidence rate in Hz at lags -L..+L) via exact FFT cross-correlation.
    max_lag = min(n_steps - 1, round(ccg_max_lag_s / dt))
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    x0 = x[:, 0, :]
    x1 = x[:, 1, :]
    n_fft = 1 << max(1, (2 * n_steps - 1).bit_length())
    f0 = np.fft.rfft(x0.astype(np.float64), n=n_fft, axis=1)
    f1 = np.fft.rfft(x1.astype(np.float64), n=n_fft, axis=1)
    xcorr_full = np.fft.irfft(np.conj(f0) * f1, n=n_fft, axis=1).sum(axis=0)
    lag_indices = np.where(lags >= 0, lags, n_fft + lags)
    coinc_counts = np.maximum(0.0, np.rint(xcorr_full[lag_indices]))
    denoms = float(n_trials) * (n_steps - np.abs(lags)).astype(np.float64) * dt
    ccg_hz = coinc_counts / np.maximum(denoms, 1e-12)

    lags_ms = lags.astype(np.float64) * dt_ms
    zero_idx = int(max_lag)
    flank_mask = (np.abs(lags_ms) >= 1.0) & (np.abs(lags_ms) <= 5.0)
    far_mask = np.abs(lags_ms) >= 20.0
    if not np.any(far_mask):
        far_mask = np.abs(lags_ms) > 5.0
    if not np.any(far_mask):
        far_mask = lags != 0
    ccg_zero = float(ccg_hz[zero_idx])
    ccg_flank = float(ccg_hz[flank_mask].mean()) if np.any(flank_mask) else float("nan")
    ccg_far = float(ccg_hz[far_mask].mean()) if np.any(far_mask) else float("nan")

    # 3. Non-overlapping window coincidence counts.
    win_bins = max(1, round(window_s / dt))
    n_win = n_steps // win_bins
    coinc = (x0 & x1)[:, : n_win * win_bins].reshape(n_trials, n_win, win_bins)
    win_coinc_counts = coinc.sum(axis=2, dtype=np.int64).reshape(-1)
    pmf = np.zeros(6, dtype=np.float64)
    if win_coinc_counts.size > 0:
        clipped = np.minimum(win_coinc_counts, 5)
        pmf = np.bincount(clipped, minlength=6).astype(np.float64) / float(win_coinc_counts.size)
        wc_mean = float(win_coinc_counts.mean())
        wc_var = float(win_coinc_counts.var(ddof=0))
        wc_ge1 = float(np.mean(win_coinc_counts >= 1))
        wc_ge2 = float(np.mean(win_coinc_counts >= 2))
    else:
        wc_mean = wc_var = wc_ge1 = wc_ge2 = float("nan")

    # 4. Across-trial spike-count Fano factors (windowed and full-trial).
    x_win = x[:, :, : n_win * win_bins].reshape(n_trials, 2, n_win, win_bins).sum(axis=3)
    win_means = x_win.mean(axis=0, dtype=np.float64)  # [2, n_win]
    win_vars = x_win.var(axis=0, ddof=1 if n_trials > 1 else 0, dtype=np.float64)
    pos_win = win_means > 0.0
    fano_win = float(np.mean(win_vars[pos_win] / win_means[pos_win])) if np.any(pos_win) else float(
        "nan"
    )

    trial_counts = x.sum(axis=2, dtype=np.float64)  # [R, 2]
    tr_means = trial_counts.mean(axis=0)
    tr_vars = trial_counts.var(axis=0, ddof=1 if n_trials > 1 else 0)
    pos_tr = tr_means > 0.0
    fano_trial = float(np.mean(tr_vars[pos_tr] / tr_means[pos_tr])) if np.any(pos_tr) else float(
        "nan"
    )

    return {
        "isis_ms": isis_ms,
        "isi_hist": isi_hist,
        "isi_mean_ms": isi_mean,
        "isi_cv": isi_cv,
        "isi_short_3ms": isi_short_3ms,
        "ccg_lags_ms": lags_ms,
        "ccg_hz": ccg_hz,
        "ccg_zero_hz": ccg_zero,
        "ccg_flank_hz": ccg_flank,
        "ccg_far_hz": ccg_far,
        "ccg_zero_excess_hz": ccg_zero - ccg_far,
        "ccg_flank_excess_hz": ccg_flank - ccg_far,
        "win_coinc_counts": win_coinc_counts,
        "win_coinc_pmf": pmf,
        "win_coinc_mean": wc_mean,
        "win_coinc_var": wc_var,
        "win_coinc_frac_ge1": wc_ge1,
        "win_coinc_frac_ge2": wc_ge2,
        "fano_window": fano_win,
        "fano_trial": fano_trial,
    }


def _aggregate_sim_ppc(
    real_summary: Mapping[str, Any],
    sim_summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    isi_hist = np.mean([s["isi_hist"] for s in sim_summaries], axis=0)
    ccg_hz = np.mean([s["ccg_hz"] for s in sim_summaries], axis=0)
    win_pmf = np.mean([s["win_coinc_pmf"] for s in sim_summaries], axis=0)

    non_empty_isis = [s["isis_ms"] for s in sim_summaries if s["isis_ms"].size > 0]
    sim_isis = np.concatenate(non_empty_isis) if non_empty_isis else np.empty(0, dtype=np.float64)
    real_isis = real_summary["isis_ms"]
    if real_isis.size > 0 and sim_isis.size > 0:
        isi_ks = float(ks_2samp(real_isis, sim_isis).statistic)
    else:
        isi_ks = float("nan")

    sim_wc = np.concatenate([s["win_coinc_counts"] for s in sim_summaries])
    real_wc = real_summary["win_coinc_counts"]
    wc_w1 = (
        float(wasserstein_distance(real_wc, sim_wc))
        if real_wc.size > 0 and sim_wc.size > 0
        else float("nan")
    )

    ccg_rmse = float(np.sqrt(np.mean((real_summary["ccg_hz"] - ccg_hz) ** 2)))
    return {
        "isi_hist": isi_hist,
        "isi_cv": float(np.nanmean([s["isi_cv"] for s in sim_summaries])),
        "isi_short_3ms": float(np.nanmean([s["isi_short_3ms"] for s in sim_summaries])),
        "isi_ks": isi_ks,
        "ccg_hz": ccg_hz,
        "ccg_zero_hz": float(np.mean([s["ccg_zero_hz"] for s in sim_summaries])),
        "ccg_flank_hz": float(np.mean([s["ccg_flank_hz"] for s in sim_summaries])),
        "ccg_far_hz": float(np.mean([s["ccg_far_hz"] for s in sim_summaries])),
        "ccg_zero_excess_hz": float(np.mean([s["ccg_zero_excess_hz"] for s in sim_summaries])),
        "ccg_flank_excess_hz": float(np.mean([s["ccg_flank_excess_hz"] for s in sim_summaries])),
        "ccg_rmse": ccg_rmse,
        "win_coinc_pmf": win_pmf,
        "win_coinc_mean": float(np.mean([s["win_coinc_mean"] for s in sim_summaries])),
        "win_coinc_var": float(np.mean([s["win_coinc_var"] for s in sim_summaries])),
        "win_coinc_frac_ge1": float(np.mean([s["win_coinc_frac_ge1"] for s in sim_summaries])),
        "win_coinc_frac_ge2": float(np.mean([s["win_coinc_frac_ge2"] for s in sim_summaries])),
        "win_coinc_w1": wc_w1,
        "fano_window": float(np.nanmean([s["fano_window"] for s in sim_summaries])),
        "fano_trial": float(np.nanmean([s["fano_trial"] for s in sim_summaries])),
    }


def evaluate_pair_ppc(
    real_batch: SpikeBatch,
    null_params: HMMParams,
    full_params: HMMParams,
    *,
    n_simulations: int,
    ccg_max_lag_s: float,
    window_s: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compare empirical pair statistics against null-HMM and full-HMM simulations."""
    real_s = compute_pair_ppc_summary(
        real_batch, ccg_max_lag_s=ccg_max_lag_s, window_s=window_s
    )
    null_sims = [
        compute_pair_ppc_summary(
            simulate_from_hmm_params(
                null_params,
                n_trials=real_batch.n_trials,
                n_steps=real_batch.n_steps,
                rng=rng,
                t0=real_batch.t0,
            ),
            ccg_max_lag_s=ccg_max_lag_s,
            window_s=window_s,
        )
        for _ in range(n_simulations)
    ]
    full_sims = [
        compute_pair_ppc_summary(
            simulate_from_hmm_params(
                full_params,
                n_trials=real_batch.n_trials,
                n_steps=real_batch.n_steps,
                rng=rng,
                t0=real_batch.t0,
            ),
            ccg_max_lag_s=ccg_max_lag_s,
            window_s=window_s,
        )
        for _ in range(n_simulations)
    ]
    return {
        "real": real_s,
        "null": _aggregate_sim_ppc(real_s, null_sims),
        "full": _aggregate_sim_ppc(real_s, full_sims),
    }


def run_all_valid_pairs_uea(
    extracted: ExtractedSession,
    *,
    methods: Sequence[UEAMethod],
    bin_widths_s: Sequence[float],
    window_s: float,
    step_s: float,
    alpha: float,
) -> dict[str, np.ndarray]:
    """Run exact per-pair UEA across all valid cross-electrode pairs, strata, methods, and bins."""
    strata = list(extracted.batches_by_stratum.keys())
    n_strata = len(strata)
    n_pairs = int(extracted.valid_pairs.shape[0])
    n_methods = len(methods)
    n_bins = len(bin_widths_s)
    shape = (n_strata, n_pairs, n_methods, n_bins)

    any_sig = np.zeros(shape, dtype=np.bool_)
    n_sig_win = np.zeros(shape, dtype=np.int64)
    min_p = np.ones(shape, dtype=np.float64)
    max_js = np.full(shape, -np.inf, dtype=np.float64)
    n_ues = np.zeros(shape, dtype=np.int64)
    peak_emp_hz = np.zeros(shape, dtype=np.float64)
    peak_exp_hz = np.zeros(shape, dtype=np.float64)
    peak_excess_hz = np.zeros(shape, dtype=np.float64)
    mean_sig_excess_hz = np.full(shape, np.nan, dtype=np.float64)
    total_emp = np.zeros(shape, dtype=np.float64)
    total_exp = np.zeros(shape, dtype=np.float64)

    for s_idx, stratum in enumerate(strata):
        full_batch = extracted.batches_by_stratum[stratum]
        if full_batch.n_trials == 0 or n_pairs == 0:
            continue
        denom_hz = float(full_batch.n_trials) * window_s
        ii = extracted.valid_pairs[:, 0]
        jj = extracted.valid_pairs[:, 1]
        for b_idx, bw in enumerate(bin_widths_s):
            binned = _bin_spike_batch(full_batch, bw)
            n_tr, _, n_bins = binned.shape
            win_starts, win_bins = _compute_window_grid(n_bins, bw, window_s, step_s)
            mm_dtype = np.float32 if n_tr < (1 << 20) else np.float64
            x_bur = np.ascontiguousarray(binned.transpose(2, 1, 0), dtype=mm_dtype)
            coinc_bp = np.rint(np.matmul(x_bur, x_bur.swapaxes(1, 2))[:, ii, jj]).astype(np.int64)
            for m_idx, method in enumerate(methods):
                res = run_pairs_uea(
                    full_batch,
                    extracted.valid_pairs,
                    method=method,
                    bin_width_s=bw,
                    window_s=window_s,
                    step_s=step_s,
                    alpha=alpha,
                )
                sig = res.significant_windows  # [P, W]
                has_sig = np.any(sig, axis=1)
                any_sig[s_idx, :, m_idx, b_idx] = has_sig
                n_sig_win[s_idx, :, m_idx, b_idx] = sig.sum(axis=1, dtype=np.int64)
                min_p[s_idx, :, m_idx, b_idx] = res.p_values.min(axis=1)
                max_js[s_idx, :, m_idx, b_idx] = res.joint_surprise.max(axis=1)
                total_emp[s_idx, :, m_idx, b_idx] = res.n_emp.sum(axis=1)
                total_exp[s_idx, :, m_idx, b_idx] = res.n_exp.sum(axis=1)

                best_w = np.argmin(res.p_values, axis=1)
                p_arange = np.arange(n_pairs)
                emp_rate = res.n_emp[p_arange, best_w] / denom_hz
                exp_rate = res.n_exp[p_arange, best_w] / denom_hz
                peak_emp_hz[s_idx, :, m_idx, b_idx] = emp_rate
                peak_exp_hz[s_idx, :, m_idx, b_idx] = exp_rate
                peak_excess_hz[s_idx, :, m_idx, b_idx] = emp_rate - exp_rate

                for p_idx in np.flatnonzero(has_sig):
                    sig_w = sig[p_idx]
                    mean_sig_excess_hz[s_idx, p_idx, m_idx, b_idx] = float(
                        ((res.n_emp[p_idx, sig_w] - res.n_exp[p_idx, sig_w]) / denom_hz).mean()
                    )
                    bin_mask = np.zeros(n_bins, dtype=np.bool_)
                    for ws in win_starts[sig_w]:
                        bin_mask[int(ws) : int(ws + win_bins)] = True
                    n_ues[s_idx, p_idx, m_idx, b_idx] = int(coinc_bp[bin_mask, p_idx].sum())

    return {
        "uea_any_significant": any_sig,
        "uea_n_significant_windows": n_sig_win,
        "uea_min_p_value": min_p,
        "uea_max_joint_surprise": max_js,
        "uea_n_unitary_events": n_ues,
        "uea_peak_emp_hz": peak_emp_hz,
        "uea_peak_exp_hz": peak_exp_hz,
        "uea_peak_excess_hz": peak_excess_hz,
        "uea_mean_sig_excess_hz": mean_sig_excess_hz,
        "uea_total_emp": total_emp,
        "uea_total_exp": total_exp,
    }


def _fit_and_ppc_pair_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    (
        fit_idx,
        stratum,
        pair_idx,
        u0,
        u1,
        in_random,
        in_uea_top,
        x_np,
        dt_s,
        t0_s,
        n_restarts,
        max_iter,
        ppc_n_sims,
        ccg_max_lag_s,
        ppc_window_s,
        seed_phase,
        config_hash,
        seed,
        single_thread,
    ) = task

    if single_thread:
        torch.set_num_threads(1)

    batch = SpikeBatch(x=torch.from_numpy(x_np), dt=dt_s, t0=t0_s)
    fit_rng = make_rngs(
        seed_phase, config_hash, seed, stream=f"hmm_fit:{stratum}:{pair_idx}"
    ).numpy_rng
    ppc_rng = make_rngs(
        seed_phase, config_hash, seed, stream=f"hmm_ppc:{stratum}:{pair_idx}"
    ).numpy_rng

    null_res = fit_hmm_ml(
        batch,
        n_restarts=n_restarts,
        max_iter=max_iter,
        rate_compensation=True,
        include_synchrony=False,
        rng=fit_rng,
    )
    full_res = fit_hmm_ml(
        batch,
        n_restarts=n_restarts,
        max_iter=max_iter,
        rate_compensation=True,
        include_synchrony=True,
        fix_phi=1.0,
        init_gain_params=null_res.params,
        rng=fit_rng,
    )

    null_sum = extract_hmm_summary(null_res)
    full_sum = extract_hmm_summary(full_res)
    ppc = evaluate_pair_ppc(
        batch,
        null_res.params,
        full_res.params,
        n_simulations=ppc_n_sims,
        ccg_max_lag_s=ccg_max_lag_s,
        window_s=ppc_window_s,
        rng=ppc_rng,
    )

    n_obs = float(batch.n_trials * batch.n_steps)
    delta_ll = full_sum["log_likelihood"] - null_sum["log_likelihood"]
    # Full pair HMM (phi=1 fixed) adds 3 free parameters (a, b, q) over the gain-only null HMM.
    delta_bic = 2.0 * delta_ll - 3.0 * math.log(max(n_obs, 2.0))

    return {
        "fit_idx": fit_idx,
        "stratum": stratum,
        "pair_idx": pair_idx,
        "u0": u0,
        "u1": u1,
        "in_random": in_random,
        "in_uea_top": in_uea_top,
        "null": null_sum,
        "full": full_sum,
        "delta_ll": delta_ll,
        "delta_bic": delta_bic,
        "ppc": ppc,
    }


def run_part_a_calibration(
    extracted: ExtractedSession,
    cfg: RealDataConfig,
    *,
    output_path: str | Path | None = None,
) -> xr.Dataset:
    """Run full Part A UEA sweep, pair HMM null/full fits, and PPCs, saving to Zarr if requested."""
    cfg.assert_session_allowed(extracted.session_id, allow_part_b=False)
    if extracted.session_id not in cfg.splits.part_a_sessions:
        raise ValueError(
            f"run_part_a_calibration requires a Part A session; got {extracted.session_id!r}"
        )
    an = cfg.analysis
    strata = list(extracted.batches_by_stratum.keys())
    n_pairs = int(extracted.valid_pairs.shape[0])

    # 1. Exact UEA across all valid cross-electrode pairs.
    uea_methods: tuple[UEAMethod, ...] = tuple(an.uea_methods)  # type: ignore[assignment]
    uea_arrays = run_all_valid_pairs_uea(
        extracted,
        methods=uea_methods,
        bin_widths_s=an.uea_bin_widths_s,
        window_s=an.uea_window_s,
        step_s=an.uea_step_s,
        alpha=an.uea_alpha,
    )

    # 2. Build deterministic HMM fit set: unbiased random pairs (+ optional top UEA pairs).
    sample_rng = make_rngs(
        an.seed_phase, cfg.config_hash(), an.seed, stream="part_a_pair_sample"
    ).numpy_rng
    if an.hmm_n_random_pairs is None or an.hmm_n_random_pairs >= n_pairs:
        random_pair_ids = list(range(n_pairs))
    else:
        random_pair_ids = sorted(
            int(v)
            for v in sample_rng.choice(n_pairs, size=an.hmm_n_random_pairs, replace=False)
        )
    random_set = {(stratum, p_idx) for stratum in strata for p_idx in random_pair_ids}

    # Rank pair-strata by trial-by-trial finest-bin joint surprise to capture UEA-significant pairs.
    uea_top_set: set[tuple[str, int]] = set()
    if an.hmm_n_top_uea_pairs > 0 and n_pairs > 0:
        tbt_idx = (
            an.uea_methods.index("analytic_trial_by_trial")
            if "analytic_trial_by_trial" in an.uea_methods
            else 0
        )
        bw1_idx = int(np.argmin(np.abs(np.asarray(an.uea_bin_widths_s) - 0.001)))
        scored: list[tuple[float, str, int]] = []
        for s_idx, stratum in enumerate(strata):
            for p_idx in range(n_pairs):
                if bool(uea_arrays["uea_any_significant"][s_idx, p_idx, tbt_idx, bw1_idx]):
                    js_val = float(
                        uea_arrays["uea_max_joint_surprise"][s_idx, p_idx, tbt_idx, bw1_idx]
                    )
                    scored.append((js_val, stratum, p_idx))
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, stratum, p_idx in scored[: an.hmm_n_top_uea_pairs]:
            uea_top_set.add((stratum, p_idx))

    fit_keys = sorted(random_set | uea_top_set)
    tasks: list[tuple[Any, ...]] = []
    single_thread = an.n_workers > 1
    for fit_idx, (stratum, pair_idx) in enumerate(fit_keys):
        u0 = int(extracted.valid_pairs[pair_idx, 0])
        u1 = int(extracted.valid_pairs[pair_idx, 1])
        batch = extracted.batches_by_stratum[stratum]
        x_pair = batch.x[:, [u0, u1], :].detach().cpu().numpy().copy()
        tasks.append(
            (
                fit_idx,
                stratum,
                pair_idx,
                u0,
                u1,
                (stratum, pair_idx) in random_set,
                (stratum, pair_idx) in uea_top_set,
                x_pair,
                batch.dt,
                batch.t0,
                an.hmm_n_restarts,
                an.hmm_max_iter,
                an.ppc_n_simulations,
                an.ppc_ccg_max_lag_s,
                an.ppc_window_s,
                an.seed_phase,
                cfg.config_hash(),
                an.seed,
                single_thread,
            )
        )

    if an.n_workers > 1 and len(tasks) > 1:
        max_w = min(an.n_workers, os.cpu_count() or 1, len(tasks))
        results = []
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            futs = [pool.submit(_fit_and_ppc_pair_worker, t) for t in tasks]
            for done_count, fut in enumerate(as_completed(futs), start=1):
                results.append(fut.result())
                if done_count % 25 == 0 or done_count == len(tasks):
                    print(
                        f"Part A HMM+PPC progress: {done_count}/{len(tasks)} pair-strata",
                        file=sys.stderr,
                        flush=True,
                    )
    else:
        results = [_fit_and_ppc_pair_worker(t) for t in tasks]
    results.sort(key=lambda r: int(r["fit_idx"]))

    # 3. Assemble structured xarray.Dataset with UEA, HMM fits, and PPCs.
    n_fit = len(results)
    isi_centers_ms = 0.5 * (ISI_PPC_EDGES_MS[:-1] + ISI_PPC_EDGES_MS[1:])
    ccg_lags_ms = (
        results[0]["ppc"]["real"]["ccg_lags_ms"]
        if n_fit > 0
        else np.array([0.0], dtype=np.float64)
    )

    data_vars: dict[str, Any] = {
        "valid_pairs": (("pair", "pair_member"), extracted.valid_pairs.astype(np.int64)),
        "unit_channel_id": (
            ("unit",),
            np.array([u.channel_id for u in extracted.selected_units], dtype=np.int64),
        ),
        "unit_id": (
            ("unit",),
            np.array([u.unit_id for u in extracted.selected_units], dtype=np.int64),
        ),
        "unit_mean_rate_hz": (
            ("unit",),
            np.array(
                [m.mean_rate_hz for m in extracted.exclusion_log.unit_metrics if m.selected],
                dtype=np.float64,
            ),
        ),
        "unit_half_session_rel_drift": (
            ("unit",),
            np.array(
                [
                    m.half_session_rel_drift
                    for m in extracted.exclusion_log.unit_metrics
                    if m.selected
                ],
                dtype=np.float64,
            ),
        ),
        "unit_snr": (
            ("unit",),
            np.array([u.snr for u in extracted.selected_units], dtype=np.float64),
        ),
    }

    for k, arr in uea_arrays.items():
        data_vars[k] = (("stratum", "pair", "uea_method", "bin_width_ms"), arr)

    data_vars["fit_stratum"] = (("fit_pair",), np.array([r["stratum"] for r in results], dtype=str))
    data_vars["fit_pair_idx"] = (
        ("fit_pair",),
        np.array([r["pair_idx"] for r in results], dtype=np.int64),
    )
    data_vars["fit_u0"] = (("fit_pair",), np.array([r["u0"] for r in results], dtype=np.int64))
    data_vars["fit_u1"] = (("fit_pair",), np.array([r["u1"] for r in results], dtype=np.int64))
    data_vars["fit_in_random_sample"] = (
        ("fit_pair",),
        np.array([r["in_random"] for r in results], dtype=np.bool_),
    )
    data_vars["fit_in_uea_top_subset"] = (
        ("fit_pair",),
        np.array([r["in_uea_top"] for r in results], dtype=np.bool_),
    )
    data_vars["hmm_delta_ll"] = (
        ("fit_pair",),
        np.array([r["delta_ll"] for r in results], dtype=np.float64),
    )
    data_vars["hmm_delta_bic"] = (
        ("fit_pair",),
        np.array([r["delta_bic"] for r in results], dtype=np.float64),
    )

    null_fields = (
        "lambda_0_hz",
        "lambda_1_hz",
        "lambda_mean_hz",
        "cv_g",
        "tau_g_ms",
        "pi_high",
        "g_low",
        "g_high",
        "log_likelihood",
    )
    for field_name in null_fields:
        data_vars[f"hmm_null_{field_name}"] = (
            ("fit_pair",),
            np.array([r["null"][field_name] for r in results], dtype=np.float64),
        )

    full_fields = (
        *null_fields,
        "nu_hz",
        "tau_s_ms",
        "onset_hz",
        "p_s_stationary",
        "episode_excess_hz",
        "time_avg_excess_hz",
    )
    for field_name in full_fields:
        data_vars[f"hmm_full_{field_name}"] = (
            ("fit_pair",),
            np.array([r["full"][field_name] for r in results], dtype=np.float64),
        )

    # PPC arrays and scalar summaries across real, null-HMM, and full-HMM.
    for tag in ("real", "null", "full"):
        data_vars[f"ppc_{tag}_isi_hist"] = (
            ("fit_pair", "isi_bin_ms"),
            np.stack([r["ppc"][tag]["isi_hist"] for r in results], axis=0)
            if n_fit > 0
            else np.zeros((0, isi_centers_ms.size), dtype=np.float64),
        )
        data_vars[f"ppc_{tag}_ccg_hz"] = (
            ("fit_pair", "ccg_lag_ms"),
            np.stack([r["ppc"][tag]["ccg_hz"] for r in results], axis=0)
            if n_fit > 0
            else np.zeros((0, ccg_lags_ms.size), dtype=np.float64),
        )
        data_vars[f"ppc_{tag}_win_coinc_pmf"] = (
            ("fit_pair", "coinc_bin"),
            np.stack([r["ppc"][tag]["win_coinc_pmf"] for r in results], axis=0)
            if n_fit > 0
            else np.zeros((0, 6), dtype=np.float64),
        )
        for metric in (
            "isi_cv",
            "isi_short_3ms",
            "ccg_zero_hz",
            "ccg_flank_hz",
            "ccg_far_hz",
            "ccg_zero_excess_hz",
            "ccg_flank_excess_hz",
            "win_coinc_mean",
            "win_coinc_var",
            "win_coinc_frac_ge1",
            "win_coinc_frac_ge2",
            "fano_window",
            "fano_trial",
        ):
            data_vars[f"ppc_{tag}_{metric}"] = (
                ("fit_pair",),
                np.array([r["ppc"][tag][metric] for r in results], dtype=np.float64),
            )

    for tag in ("null", "full"):
        for err_metric in ("isi_ks", "ccg_rmse", "win_coinc_w1"):
            data_vars[f"ppc_{tag}_{err_metric}"] = (
                ("fit_pair",),
                np.array([r["ppc"][tag][err_metric] for r in results], dtype=np.float64),
            )

    coords = {
        "stratum": np.array(strata, dtype=str),
        "unit": np.arange(len(extracted.selected_units), dtype=np.int64),
        "pair": np.arange(n_pairs, dtype=np.int64),
        "pair_member": np.array([0, 1], dtype=np.int64),
        "uea_method": np.array(list(an.uea_methods), dtype=str),
        "bin_width_ms": np.array([bw * 1000.0 for bw in an.uea_bin_widths_s], dtype=np.float64),
        "fit_pair": np.arange(n_fit, dtype=np.int64),
        "isi_bin_ms": isi_centers_ms,
        "ccg_lag_ms": ccg_lags_ms,
        "coinc_bin": np.arange(6, dtype=np.int64),
    }

    ds = xr.Dataset(data_vars=data_vars, coords=coords)
    extra_attrs = {
        "session_id": extracted.session_id,
        "subject": extracted.subject,
        "dataset": cfg.dataset.primary,
        "doi": cfg.dataset.doi,
        "license": cfg.dataset.license,
        "exclusion_summary": extracted.exclusion_log.to_summary_dict(),
        "clipped_multi_spike_bins": dict(extracted.clipped_multi_spike_bins),
        "n_fit_pairs_total": n_fit,
        "n_fit_pairs_random": int(sum(1 for r in results if r["in_random"])),
        "n_fit_pairs_uea_top": int(sum(1 for r in results if r["in_uea_top"])),
    }

    if output_path is not None:
        save_results_zarr(
            ds,
            output_path,
            phase="realdata_part_a",
            config_hash=cfg.config_hash(),
            extra_attrs=extra_attrs,
        )
        return load_results_zarr(output_path)

    ds.attrs.update(extra_attrs)
    return ds


def _quantiles(values: np.ndarray) -> dict[str, float]:
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {"n": 0, "p10": float("nan"), "p25": float("nan"), "p50": float("nan"),
                "p75": float("nan"), "p90": float("nan"), "mean": float("nan")}
    q = np.quantile(clean, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "n": int(clean.size),
        "p10": float(q[0]),
        "p25": float(q[1]),
        "p50": float(q[2]),
        "p75": float(q[3]),
        "p90": float(q[4]),
        "mean": float(clean.mean()),
    }


def summarize_part_a_results(ds: xr.Dataset) -> dict[str, Any]:
    """Compute realistic-region quantiles, UEA prevalence/strength, and PPC misfit summaries."""
    rand_mask = np.asarray(ds["fit_in_random_sample"].values, dtype=np.bool_)
    uea_mask = np.asarray(ds["fit_in_uea_top_subset"].values, dtype=np.bool_)

    cv_null = np.asarray(ds["hmm_null_cv_g"].values, dtype=np.float64)
    tau_null = np.asarray(ds["hmm_null_tau_g_ms"].values, dtype=np.float64)
    cv_full = np.asarray(ds["hmm_full_cv_g"].values, dtype=np.float64)
    tau_full = np.asarray(ds["hmm_full_tau_g_ms"].values, dtype=np.float64)
    delta_ll = np.asarray(ds["hmm_delta_ll"].values, dtype=np.float64)
    delta_bic = np.asarray(ds["hmm_delta_bic"].values, dtype=np.float64)
    time_ex = np.asarray(ds["hmm_full_time_avg_excess_hz"].values, dtype=np.float64)
    ep_ex = np.asarray(ds["hmm_full_episode_excess_hz"].values, dtype=np.float64)
    tau_s = np.asarray(ds["hmm_full_tau_s_ms"].values, dtype=np.float64)
    p_s = np.asarray(ds["hmm_full_p_s_stationary"].values, dtype=np.float64)

    # Restrict tau_g summary to pairs with non-negligible gain modulation where tau_g is identified.
    ident_null = rand_mask & (cv_null >= 0.10)
    ident_full = rand_mask & (cv_full >= 0.10)
    delta_aic = 2.0 * delta_ll - 6.0
    sync_ident_rand = rand_mask & (delta_aic > 0.0)
    sync_ident_uea = uea_mask & (delta_aic > 0.0)

    uea_summary: dict[str, Any] = {}
    methods = [str(m) for m in ds.coords["uea_method"].values]
    bws = [float(b) for b in ds.coords["bin_width_ms"].values]
    for m_idx, method in enumerate(methods):
        for b_idx, bw in enumerate(bws):
            key = f"{method}_bw{bw:g}ms"
            sig = np.asarray(ds["uea_any_significant"].values[:, :, m_idx, b_idx], dtype=np.bool_)
            peak_ex = np.asarray(
                ds["uea_peak_excess_hz"].values[:, :, m_idx, b_idx], dtype=np.float64
            )
            mean_sig_ex = np.asarray(
                ds["uea_mean_sig_excess_hz"].values[:, :, m_idx, b_idx], dtype=np.float64
            )
            n_ues = np.asarray(
                ds["uea_n_unitary_events"].values[:, :, m_idx, b_idx], dtype=np.int64
            )
            tot_emp = float(ds["uea_total_emp"].values[:, :, m_idx, b_idx].sum())
            tot_exp = float(ds["uea_total_exp"].values[:, :, m_idx, b_idx].sum())
            uea_summary[key] = {
                "n_pair_strata": int(sig.size),
                "n_significant_pair_strata": int(sig.sum()),
                "frac_significant": float(sig.mean()) if sig.size > 0 else 0.0,
                "total_unitary_events": int(n_ues.sum()),
                "pooled_emp_to_exp_ratio": tot_emp / tot_exp if tot_exp > 0 else float("nan"),
                "peak_excess_hz_sig": _quantiles(peak_ex[sig]),
                "mean_sig_excess_hz": _quantiles(mean_sig_ex[sig]),
            }

    ppc_summary: dict[str, Any] = {}
    for subset_name, mask in (("random", rand_mask), ("uea_top", uea_mask)):
        ppc_summary[subset_name] = {
            "isi_cv_real": _quantiles(ds["ppc_real_isi_cv"].values[mask]),
            "isi_cv_null": _quantiles(ds["ppc_null_isi_cv"].values[mask]),
            "isi_cv_full": _quantiles(ds["ppc_full_isi_cv"].values[mask]),
            "isi_short_3ms_real": _quantiles(ds["ppc_real_isi_short_3ms"].values[mask]),
            "isi_short_3ms_null": _quantiles(ds["ppc_null_isi_short_3ms"].values[mask]),
            "isi_short_3ms_full": _quantiles(ds["ppc_full_isi_short_3ms"].values[mask]),
            "isi_ks_null": _quantiles(ds["ppc_null_isi_ks"].values[mask]),
            "isi_ks_full": _quantiles(ds["ppc_full_isi_ks"].values[mask]),
            "ccg_zero_excess_real": _quantiles(ds["ppc_real_ccg_zero_excess_hz"].values[mask]),
            "ccg_zero_excess_null": _quantiles(ds["ppc_null_ccg_zero_excess_hz"].values[mask]),
            "ccg_zero_excess_full": _quantiles(ds["ppc_full_ccg_zero_excess_hz"].values[mask]),
            "ccg_flank_excess_real": _quantiles(ds["ppc_real_ccg_flank_excess_hz"].values[mask]),
            "ccg_flank_excess_null": _quantiles(ds["ppc_null_ccg_flank_excess_hz"].values[mask]),
            "ccg_flank_excess_full": _quantiles(ds["ppc_full_ccg_flank_excess_hz"].values[mask]),
            "ccg_rmse_null": _quantiles(ds["ppc_null_ccg_rmse"].values[mask]),
            "ccg_rmse_full": _quantiles(ds["ppc_full_ccg_rmse"].values[mask]),
            "win_coinc_w1_null": _quantiles(ds["ppc_null_win_coinc_w1"].values[mask]),
            "win_coinc_w1_full": _quantiles(ds["ppc_full_win_coinc_w1"].values[mask]),
            "fano_window_real": _quantiles(ds["ppc_real_fano_window"].values[mask]),
            "fano_window_null": _quantiles(ds["ppc_null_fano_window"].values[mask]),
            "fano_window_full": _quantiles(ds["ppc_full_fano_window"].values[mask]),
            "fano_trial_real": _quantiles(ds["ppc_real_fano_trial"].values[mask]),
            "fano_trial_null": _quantiles(ds["ppc_null_fano_trial"].values[mask]),
            "fano_trial_full": _quantiles(ds["ppc_full_fano_trial"].values[mask]),
        }

    return {
        "exclusion_summary": ds.attrs.get("exclusion_summary", {}),
        "unit_rates_hz": _quantiles(np.asarray(ds["unit_mean_rate_hz"].values, dtype=np.float64)),
        "hmm_random": {
            "cv_g_null": _quantiles(cv_null[rand_mask]),
            "cv_g_null_ge_0p1": _quantiles(cv_null[ident_null]),
            "tau_g_ms_null_all": _quantiles(tau_null[rand_mask]),
            "tau_g_ms_null_cv_ge_0p1": _quantiles(tau_null[ident_null]),
            "cv_g_full": _quantiles(cv_full[rand_mask]),
            "tau_g_ms_full_cv_ge_0p1": _quantiles(tau_full[ident_full]),
            "delta_ll": _quantiles(delta_ll[rand_mask]),
            "delta_aic": _quantiles(delta_aic[rand_mask]),
            "delta_bic": _quantiles(delta_bic[rand_mask]),
            "frac_delta_aic_pos": float(np.mean(delta_aic[rand_mask] > 0.0))
            if np.any(rand_mask)
            else 0.0,
            "frac_delta_bic_pos": float(np.mean(delta_bic[rand_mask] > 0.0))
            if np.any(rand_mask)
            else 0.0,
            "time_avg_excess_hz_all": _quantiles(time_ex[rand_mask]),
            "episode_excess_hz_aic_pos": _quantiles(ep_ex[sync_ident_rand]),
            "tau_s_ms_aic_pos": _quantiles(tau_s[sync_ident_rand]),
            "p_s_aic_pos": _quantiles(p_s[sync_ident_rand]),
        },
        "hmm_uea_top": {
            "cv_g_null": _quantiles(cv_null[uea_mask]),
            "cv_g_full": _quantiles(cv_full[uea_mask]),
            "delta_ll": _quantiles(delta_ll[uea_mask]),
            "delta_aic": _quantiles(delta_aic[uea_mask]),
            "delta_bic": _quantiles(delta_bic[uea_mask]),
            "frac_delta_aic_pos": float(np.mean(delta_aic[uea_mask] > 0.0))
            if np.any(uea_mask)
            else 0.0,
            "frac_delta_bic_pos": float(np.mean(delta_bic[uea_mask] > 0.0))
            if np.any(uea_mask)
            else 0.0,
            "time_avg_excess_hz_all": _quantiles(time_ex[uea_mask]),
            "episode_excess_hz_aic_pos": _quantiles(ep_ex[sync_ident_uea]),
            "tau_s_ms_aic_pos": _quantiles(tau_s[sync_ident_uea]),
            "p_s_aic_pos": _quantiles(p_s[sync_ident_uea]),
        },
        "uea": uea_summary,
        "ppc": ppc_summary,
    }


def compute_ue_readable_fraction(
    alarms: torch.Tensor | np.ndarray,
    ue_mask: np.ndarray,
    *,
    dt: float,
    bin_width_s: float,
    latency_budget_s: float,
    pre_window_s: float = 0.0,
) -> tuple[int, int, float]:
    """Count UEs followed by an alarm inside ``[-pre_window_s, latency_budget_s]``.

    Defaults to strictly causal matching (``pre_window_s = 0.0``) so alarms before
    a Unitary Event cannot receive credit.
    """
    if pre_window_s < 0.0 or latency_budget_s < 0.0:
        raise ValueError(
            f"pre_window_s ({pre_window_s}) and latency_budget_s ({latency_budget_s}) must be >= 0"
        )
    al_arr = (
        alarms.detach().cpu().numpy() if isinstance(alarms, torch.Tensor) else np.asarray(alarms)
    )
    al_bool = np.asarray(al_arr, dtype=np.bool_)
    ue_bool = np.asarray(ue_mask, dtype=np.bool_)
    if al_bool.ndim != 2 or ue_bool.ndim != 2:
        raise ValueError(
            f"Expected 2D alarms and ue_mask, got {al_bool.shape} and {ue_bool.shape}"
        )
    if al_bool.shape[0] != ue_bool.shape[0]:
        raise ValueError(
            f"Trial count mismatch: alarms ({al_bool.shape[0]}) != ue_mask ({ue_bool.shape[0]})"
        )

    pre_steps = round(pre_window_s / dt)
    lat_steps = round(latency_budget_s / dt)
    bin_factor = max(1, round(bin_width_s / dt))
    n_steps = al_bool.shape[1]

    n_ues = 0
    n_hits = 0
    for r in range(al_bool.shape[0]):
        ue_bins = np.flatnonzero(ue_bool[r])
        if ue_bins.size == 0:
            continue
        ue_steps = np.minimum(n_steps - 1, ue_bins * bin_factor + (bin_factor // 2))
        n_ues += int(ue_steps.size)
        al_steps = np.flatnonzero(al_bool[r])
        if al_steps.size == 0:
            continue
        for t_ue in ue_steps:
            lo = t_ue - pre_steps
            hi = t_ue + lat_steps
            pos = int(np.searchsorted(al_steps, lo, side="left"))
            if pos < al_steps.size and al_steps[pos] <= hi:
                n_hits += 1
    frac = float(n_hits / n_ues) if n_ues > 0 else float("nan")
    return n_ues, n_hits, frac


def _max_feasible_nu_for_gain(
    lam_min: float,
    cv_g: float,
    phi: float,
    gain_state_probs: tuple[float, float],
    *,
    safety: float = 0.85,
) -> float:
    p1, p2 = gain_state_probs
    g1 = 1.0 - cv_g * math.sqrt(p2 / p1)
    if g1 <= 0.0 or lam_min <= 0.0:
        return 0.0
    return safety * g1 * lam_min / max(0.05, phi)


def estimate_minimal_readable_assembly_size(
    base_params: GenParams,
    eval_cfg: EvaluationConfig,
    *,
    phase: Phase = "confirmatory",
    n_values: Sequence[int] = (2, 3, 5, 10, 20, 30, 50),
    n_seeds: int = 8,
    duration_s: float = 30.0,
    onset_rate_hz: float = 0.5,
    target_pd: float | None = None,
    seed_offset: int = 100101,
) -> dict[str, Any]:
    """Exploratory simulation estimating minimal N reaching ``P_D >= target_pd``."""
    eff_target_pd = (
        float(target_pd)
        if target_pd is not None
        else float(
            eval_cfg.unreadable_pd_threshold
            if eval_cfg.unreadable_pd_threshold is not None
            else 0.5
        )
    )
    lam_ref = float(np.mean(base_params.lambda_bar_tuple))
    dt = base_params.dt
    nu_cap = _max_feasible_nu_for_gain(
        lam_ref, base_params.cv_g, base_params.phi, base_params.gain_state_probs
    )
    nu_use = min(base_params.nu, nu_cap) if nu_cap > 0.0 else 0.0
    cv_use = base_params.cv_g if nu_cap > 0.0 else 0.0

    rows: list[dict[str, Any]] = []
    n_min_readable: int | None = None
    for n_val in n_values:
        p_n = GenParams(
            n_neurons=int(n_val),
            phi=base_params.phi,
            nu=nu_use,
            lambda_bar=lam_ref,
            cv_g=cv_use,
            tau_g=base_params.tau_g,
            tau_s=base_params.tau_s,
            dt=dt,
            rate_compensation=True,
            gain_state_probs=base_params.gain_state_probs,
        )
        cond = Condition(
            name=f"e7_extrap_N{n_val}_phi{base_params.phi:g}",
            regime="ongoing",
            gen_params=p_n,
            duration_s=duration_s,
            n_trials=1,
            onset_rate_hz=onset_rate_hz,
        )
        obs = O2Observer.from_condition(cond)
        cal_batches: list[torch.Tensor] = []
        cal_truths = []
        ev_batches: list[torch.Tensor] = []
        ev_truths = []
        for si in range(n_seeds):
            cb, ct = generate_batch(
                cond, make_rngs(phase, cond.condition_hash(), seed_offset + si, stream="cal")
            )
            eb, et = generate_batch(
                cond, make_rngs(phase, cond.condition_hash(), seed_offset + 100 + si, stream="eval")
            )
            cal_batches.append(cb.x)
            cal_truths.append(ct)
            ev_batches.append(eb.x)
            ev_truths.append(et)

        sc_cal = obs.score(SpikeBatch(x=torch.cat(cal_batches, dim=0), dt=dt))
        cal_s = torch.cat([tr.S for tr in cal_truths], dim=0)
        cal = calibrate_threshold(
            sc_cal,
            cal_s,
            dt=dt,
            target_far_hz=eval_cfg.target_far_hz,
            refractory_s=eval_cfg.refractory_s,
            latency_budget_s=eval_cfg.latency_budget_s,
            pre_window_s=eval_cfg.pre_window_s,
            alarm_mode=eval_cfg.alarm_mode,
            include_initial_episode=False,
        )
        sc_ev = obs.score(SpikeBatch(x=torch.cat(ev_batches, dim=0), dt=dt))
        seed_pds: list[float] = []
        for si in range(n_seeds):
            m_ev = evaluate_scores(
                sc_ev[si : si + 1],
                ev_truths[si],
                cal.threshold,
                dt=dt,
                refractory_s=eval_cfg.refractory_s,
                latency_budget_s=eval_cfg.latency_budget_s,
                pre_window_s=eval_cfg.pre_window_s,
                alarm_mode=eval_cfg.alarm_mode,
                include_initial_episode=False,
            )
            if math.isfinite(m_ev.p_d):
                seed_pds.append(m_ev.p_d)

        mean_pd = float(np.mean(seed_pds)) if seed_pds else float("nan")
        if len(seed_pds) >= 2 and float(np.std(seed_pds)) > 0.0:
            boot_rng = make_rngs(
                phase, cond.condition_hash(), seed_offset + int(n_val), stream="extrap_boot"
            ).numpy_rng
            ci = bootstrap_ci(
                np.asarray(seed_pds, dtype=np.float64),
                confidence=0.95,
                n_resamples=2000,
                rng=boot_rng,
            )
            ci_lo, ci_hi = float(ci.ci_low), float(ci.ci_high)
        else:
            ci_lo, ci_hi = mean_pd, mean_pd

        rows.append(
            {
                "n_neurons": int(n_val),
                "o2_pd_mean": mean_pd,
                "o2_pd_ci95_low": ci_lo,
                "o2_pd_ci95_high": ci_hi,
            }
        )
        if n_min_readable is None and math.isfinite(mean_pd) and mean_pd >= eff_target_pd:
            n_min_readable = int(n_val)

    return {
        "exploratory": True,
        "target_pd": eff_target_pd,
        "n_min_readable": n_min_readable,
        "curve": rows,
        "anchor_params": {
            "lambda_hz": lam_ref,
            "cv_g": float(cv_use),
            "tau_g_ms": float(base_params.tau_g * 1000.0),
            "tau_s_ms": float(base_params.tau_s * 1000.0),
            "nu_hz": float(nu_use),
            "phi": float(base_params.phi),
        },
    }


def _bootstrap_ci_dict(
    values: np.ndarray, *, rng: np.random.Generator
) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"n": 0, "mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    if finite.size == 1 or float(np.std(finite)) == 0.0:
        v = float(finite[0])
        return {"n": int(finite.size), "mean": v, "ci95_low": v, "ci95_high": v}
    ci = bootstrap_ci(finite, confidence=0.95, n_resamples=2000, rng=rng)
    return {
        "n": int(finite.size),
        "mean": float(ci.estimate),
        "ci95_low": float(ci.ci_low),
        "ci95_high": float(ci.ci_high),
    }


def _ue_weighted_cluster_bootstrap(
    hits: np.ndarray,
    n_ues: np.ndarray,
    *,
    rng: np.random.Generator,
    n_resamples: int = 2000,
) -> dict[str, float]:
    """Pair-cluster bootstrap CI for UE-weighted pooled readable fraction."""
    mask = (n_ues > 0) & np.isfinite(hits)
    h = np.asarray(hits[mask], dtype=np.float64)
    n = np.asarray(n_ues[mask], dtype=np.float64)
    tot_n = float(np.sum(n))
    if h.size == 0 or tot_n <= 0.0:
        return {
            "n_pairs": 0,
            "n_ues": 0,
            "pooled_fraction": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    est = float(np.sum(h) / tot_n)
    if h.size == 1:
        return {
            "n_pairs": 1,
            "n_ues": int(tot_n),
            "pooled_fraction": est,
            "ci95_low": est,
            "ci95_high": est,
        }
    idx = rng.integers(0, h.size, size=(n_resamples, h.size))
    boot = np.sum(h[idx], axis=1) / np.maximum(1.0, np.sum(n[idx], axis=1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n_pairs": int(h.size),
        "n_ues": int(tot_n),
        "pooled_fraction": est,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def run_part_b_validation(
    extracted: ExtractedSession,
    cfg: RealDataConfig,
    *,
    observers_cfg: ObserversConfig,
    eval_cfg: EvaluationConfig,
    output_path: str | Path | None = None,
    allow_part_b: bool = False,
    max_eval_pairs: int | None = None,
    extrap_n_values: Sequence[int] = (2, 3, 5, 10, 20, 30, 50),
    extrap_n_seeds: int = 8,
    extrap_duration_s: float = 30.0,
) -> xr.Dataset:
    """Run lock-guarded Part B E7 readable-fraction validation and assembly extrapolation.

    Enforces:
    - ``extracted.session_id in cfg.splits.part_b_sessions`` and unlocked Part B guard;
    - interleaved even/odd trial split (zero drift confound, disjoint train/test trials);
    - leak-free pair selection using training-half UEA only (uniform random sample among
      training-significant pairs when capped);
    - strictly disjoint dither-surrogate calibration and held-out chance pools using
      all configured ``cfg.surrogates.n_surrogates``;
    - strictly causal UE hit matching (``pre_window_s = 0.0``) and ``eval_cfg.alarm_mode``;
    - confirmatory-phase seeding (``cfg.analysis.part_b_seed_phase``).
    """
    if extracted.session_id not in cfg.splits.part_b_sessions:
        raise ValueError(
            f"run_part_b_validation requires a Part B session in {cfg.splits.part_b_sessions}, "
            f"got {extracted.session_id!r}"
        )
    cfg.assert_session_allowed(extracted.session_id, allow_part_b=allow_part_b)

    an = cfg.analysis
    b_phase: Phase = an.part_b_seed_phase
    b_seed = int(an.part_b_seed)
    strata = list(extracted.batches_by_stratum.keys())
    n_pairs = int(extracted.valid_pairs.shape[0])
    if n_pairs == 0 or not strata:
        raise ValueError("ExtractedSession must contain at least one stratum and valid pair")

    # 1. Exact UEA on all valid cross-electrode pairs across strata (full trials, for reporting).
    uea_methods: tuple[UEAMethod, ...] = tuple(an.uea_methods)  # type: ignore[assignment]
    primary_method: UEAMethod = (
        "analytic_trial_by_trial"
        if "analytic_trial_by_trial" in uea_methods
        else uea_methods[0]
    )
    bw_eval = (
        0.001
        if any(math.isclose(w, 0.001, abs_tol=1e-6) for w in an.uea_bin_widths_s)
        else float(an.uea_bin_widths_s[0])
    )
    uea_arrays = run_all_valid_pairs_uea(
        extracted,
        methods=uea_methods,
        bin_widths_s=an.uea_bin_widths_s,
        window_s=an.uea_window_s,
        step_s=an.uea_step_s,
        alpha=an.uea_alpha,
    )

    # 2. Leak-free pair selection strictly from interleaved training-half trials (0::2).
    tr_sig_candidates: list[tuple[int, int]] = []
    tr_fallback_ranked: list[tuple[float, int, int]] = []
    for s_idx, stratum in enumerate(strata):
        full_batch = extracted.batches_by_stratum[stratum]
        if full_batch.n_trials < 4:
            continue
        tr_all = SpikeBatch(x=full_batch.x[0::2], dt=full_batch.dt, t0=full_batch.t0)
        res_tr = run_pairs_uea(
            tr_all,
            extracted.valid_pairs,
            method=primary_method,
            bin_width_s=bw_eval,
            window_s=an.uea_window_s,
            step_s=an.uea_step_s,
            alpha=an.uea_alpha,
        )
        max_js_arr = np.max(res_tr.joint_surprise, axis=1)
        any_sig_arr = np.any(res_tr.significant_windows, axis=1)
        for p_idx in range(n_pairs):
            js = float(max_js_arr[p_idx])
            tr_fallback_ranked.append((js, s_idx, p_idx))
            if bool(any_sig_arr[p_idx]):
                tr_sig_candidates.append((s_idx, p_idx))

    if not tr_fallback_ranked:
        raise ValueError("No stratum has at least 4 trials for interleaved train/test split")

    cap = an.hmm_n_top_uea_pairs if max_eval_pairs is None else int(max_eval_pairs)
    cap = max(1, cap)
    sel_rng = make_rngs(b_phase, cfg.config_hash(), b_seed, stream="partb_pair_select").numpy_rng
    if tr_sig_candidates:
        if len(tr_sig_candidates) <= cap:
            eval_list = list(tr_sig_candidates)
        else:
            pick = sel_rng.choice(len(tr_sig_candidates), size=cap, replace=False)
            eval_list = [tr_sig_candidates[int(i)] for i in sorted(pick)]
    else:
        tr_fallback_ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
        eval_list = [(s_i, p_i) for _, s_i, p_i in tr_fallback_ranked[:cap]]

    n_eval_pairs = len(eval_list)
    pair_stratum = np.empty(n_eval_pairs, dtype=object)
    pair_u0 = np.empty(n_eval_pairs, dtype=np.int64)
    pair_u1 = np.empty(n_eval_pairs, dtype=np.int64)
    o2_real_frac = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    o2_dither_frac = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    o2_real_hits = np.zeros(n_eval_pairs, dtype=np.int64)
    o2_dither_hits_mean = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    o2_far_chance = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    cs_real_frac = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    cs_dither_frac = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    cs_real_hits = np.zeros(n_eval_pairs, dtype=np.int64)
    cs_dither_hits_mean = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    cs_far_chance = np.full(n_eval_pairs, np.nan, dtype=np.float64)
    n_ues_held = np.zeros(n_eval_pairs, dtype=np.int64)
    fit_cv_g = np.empty(n_eval_pairs, dtype=np.float64)
    fit_tau_g_ms = np.empty(n_eval_pairs, dtype=np.float64)
    fit_tau_s_ms = np.empty(n_eval_pairs, dtype=np.float64)
    fit_nu_hz = np.empty(n_eval_pairs, dtype=np.float64)
    fit_lam_hz = np.empty(n_eval_pairs, dtype=np.float64)
    fit_delta_ll = np.empty(n_eval_pairs, dtype=np.float64)

    # Split full configured surrogates into strictly disjoint calibration and chance pools.
    n_surr_total = max(2, int(cfg.surrogates.n_surrogates))
    n_surr_cal = max(1, n_surr_total // 2)
    n_surr_chance = max(1, n_surr_total - n_surr_cal)
    hmm_restarts = max(1, min(an.hmm_n_restarts, observers_cfg.fitted_n_restarts))

    for k, (s_idx, p_idx) in enumerate(eval_list):
        stratum = strata[s_idx]
        full_batch = extracted.batches_by_stratum[stratum]
        u0 = int(extracted.valid_pairs[p_idx, 0])
        u1 = int(extracted.valid_pairs[p_idx, 1])
        pair_stratum[k] = stratum
        pair_u0[k] = u0
        pair_u1[k] = u1

        pair_x = full_batch.x[:, [u0, u1], :]
        # Interleaved even/odd split eliminates chronological drift between train and test.
        tr_b = SpikeBatch(x=pair_x[0::2], dt=full_batch.dt, t0=full_batch.t0)
        te_b = SpikeBatch(x=pair_x[1::2], dt=full_batch.dt, t0=full_batch.t0)

        ue_te = run_uea(
            te_b,
            method=primary_method,
            bin_width_s=bw_eval,
            window_s=an.uea_window_s,
            step_s=an.uea_step_s,
            alpha=an.uea_alpha,
        )

        # Fit O2f strictly on training trials with null-HMM warm start.
        fit_rng_null = make_rngs(
            b_phase, cfg.config_hash(), b_seed, stream=f"partb_fit_null:{k}"
        ).numpy_rng
        null_fit = fit_hmm_ml(
            tr_b,
            n_restarts=hmm_restarts,
            max_iter=an.hmm_max_iter,
            rate_compensation=True,
            include_synchrony=False,
            rng=fit_rng_null,
        )
        fit_rng_full = make_rngs(
            b_phase, cfg.config_hash(), b_seed, stream=f"partb_fit_full:{k}"
        ).numpy_rng
        full_fit = fit_hmm_ml(
            tr_b,
            n_restarts=hmm_restarts,
            max_iter=an.hmm_max_iter,
            rate_compensation=True,
            include_synchrony=True,
            fix_phi=1.0,
            init_gain_params=null_fit.params,
            rng=fit_rng_full,
        )
        fsum = extract_hmm_summary(full_fit)
        fit_cv_g[k] = fsum["cv_g"]
        fit_tau_g_ms[k] = fsum["tau_g_ms"]
        fit_tau_s_ms[k] = fsum["tau_s_ms"]
        fit_nu_hz[k] = fsum["nu_hz"]
        fit_lam_hz[k] = fsum["lambda_mean_hz"]
        fit_delta_ll[k] = float(full_fit.log_likelihood - null_fit.log_likelihood)

        o2_obs = O2Observer(full_fit.params)

        # C-S uses frozen observers.yaml hyperparameters and g1-feasible training mean rates.
        tr_rates = (tr_b.x.to(dtype=torch.float64).mean(dim=(0, 2)) / tr_b.dt).cpu().numpy()
        r0 = max(0.5, float(tr_rates[0]))
        r1 = max(0.5, float(tr_rates[1]))
        cs_cv_g = 0.22
        nu_cs_cap = _max_feasible_nu_for_gain(min(r0, r1), cs_cv_g, 1.0, (0.8, 0.2))
        nu_cs = min(3.0, nu_cs_cap)
        p_cs = GenParams(
            n_neurons=2,
            phi=1.0,
            nu=nu_cs,
            lambda_bar=(r0, r1),
            cv_g=cs_cv_g,
            tau_g=0.400,
            tau_s=0.100,
            dt=tr_b.dt,
            rate_compensation=True,
            gain_state_probs=(0.8, 0.2),
        )
        cs_obs = CSCircuit(
            p_cs,
            mode="rate",
            parameterization="derived",
            tau_eps_s=observers_cfg.circuits.cs_tau_eps_s,
            delay_step_s=observers_cfg.circuits.cs_delay_step_s,
            n_null_copies=observers_cfg.circuits.cs_n_null_copies,
            stagger_groups=observers_cfg.circuits.cs_stagger_groups,  # type: ignore[arg-type]
            target_far_hz=eval_cfg.target_far_hz,
            refractory_s=eval_cfg.refractory_s,
        )

        # Strictly disjoint dither-surrogate calibration and held-out chance pools.
        cal_surr_rng = make_rngs(
            b_phase, cfg.config_hash(), b_seed, stream=f"partb_dither_cal:{k}"
        ).numpy_rng
        cal_surrs = generate_dither_surrogates(
            te_b,
            half_width_s=cfg.surrogates.dither_half_width_s,
            n_surrogates=n_surr_cal,
            rng=cal_surr_rng,
        )
        cal_stack = SpikeBatch(
            x=torch.cat([sb.x for sb in cal_surrs], dim=0), dt=te_b.dt, t0=te_b.t0
        )

        chance_surr_rng = make_rngs(
            b_phase, cfg.config_hash(), b_seed, stream=f"partb_dither_chance:{k}"
        ).numpy_rng
        chance_surrs = generate_dither_surrogates(
            te_b,
            half_width_s=cfg.surrogates.dither_half_width_s,
            n_surrogates=n_surr_chance,
            rng=chance_surr_rng,
        )
        chance_stack = SpikeBatch(
            x=torch.cat([sb.x for sb in chance_surrs], dim=0), dt=te_b.dt, t0=te_b.t0
        )
        chance_dur_s = float(chance_stack.n_trials * chance_stack.n_steps * te_b.dt)

        for obs_obj, real_arr, dit_arr, hits_arr, dit_hits_arr, far_arr in (
            (
                o2_obs,
                o2_real_frac,
                o2_dither_frac,
                o2_real_hits,
                o2_dither_hits_mean,
                o2_far_chance,
            ),
            (
                cs_obs,
                cs_real_frac,
                cs_dither_frac,
                cs_real_hits,
                cs_dither_hits_mean,
                cs_far_chance,
            ),
        ):
            sc_cal = obs_obj.score(cal_stack)
            cal = calibrate_threshold(
                sc_cal,
                None,
                dt=te_b.dt,
                target_far_hz=eval_cfg.target_far_hz,
                refractory_s=eval_cfg.refractory_s,
                latency_budget_s=eval_cfg.latency_budget_s,
                pre_window_s=0.0,
                alarm_mode=eval_cfg.alarm_mode,
            )
            al_real = extract_alarms(
                obs_obj.score(te_b),
                cal.threshold,
                dt=te_b.dt,
                refractory_s=eval_cfg.refractory_s,
                alarm_mode=eval_cfg.alarm_mode,
            )
            n_ue, n_h_real, frac_r = compute_ue_readable_fraction(
                al_real,
                ue_te.ue_mask,
                dt=te_b.dt,
                bin_width_s=bw_eval,
                latency_budget_s=eval_cfg.latency_budget_s,
                pre_window_s=0.0,
            )
            n_ues_held[k] = n_ue
            hits_arr[k] = n_h_real
            real_arr[k] = frac_r

            # Independent held-out chance evaluation across all n_surr_chance surrogates.
            al_chance = extract_alarms(
                obs_obj.score(chance_stack),
                cal.threshold,
                dt=te_b.dt,
                refractory_s=eval_cfg.refractory_s,
                alarm_mode=eval_cfg.alarm_mode,
            )
            far_arr[k] = float(al_chance.sum().item()) / max(1e-9, chance_dur_s)

            surr_fracs: list[float] = []
            surr_hits: list[float] = []
            n_te_tr = te_b.n_trials
            for si in range(n_surr_chance):
                sl = al_chance[si * n_te_tr : (si + 1) * n_te_tr]
                _, nh_s, fr_s = compute_ue_readable_fraction(
                    sl,
                    ue_te.ue_mask,
                    dt=te_b.dt,
                    bin_width_s=bw_eval,
                    latency_budget_s=eval_cfg.latency_budget_s,
                    pre_window_s=0.0,
                )
                surr_hits.append(float(nh_s))
                if math.isfinite(fr_s):
                    surr_fracs.append(fr_s)
            dit_hits_arr[k] = float(np.mean(surr_hits)) if surr_hits else 0.0
            dit_arr[k] = float(np.mean(surr_fracs)) if surr_fracs else float("nan")

    # 3. Exploratory assembly-size extrapolation (SIP phi=1.0 and matched-excess MIP phi=0.6).
    dt_s = float(extracted.batches_by_stratum[strata[0]].dt)
    delta_aic = 2.0 * fit_delta_ll - 6.0
    sync_ident = delta_aic > 0.0
    gain_ident = fit_cv_g >= 0.10

    med_lam = float(np.nanmedian(fit_lam_hz)) if np.isfinite(fit_lam_hz).any() else 13.7
    med_lam = max(5.0, med_lam)
    med_cv = (
        float(np.clip(np.nanmedian(fit_cv_g), 0.0, 0.5)) if np.isfinite(fit_cv_g).any() else 0.22
    )
    tg_pool = fit_tau_g_ms[gain_ident] if np.any(gain_ident) else fit_tau_g_ms
    med_tg_s = (
        float(np.clip(np.nanmedian(tg_pool), 20.0, 1000.0)) / 1000.0
        if np.isfinite(tg_pool).any()
        else 0.400
    )
    ts_pool = fit_tau_s_ms[sync_ident] if np.any(sync_ident) else fit_tau_s_ms
    med_ts_s = (
        float(np.clip(np.nanmedian(ts_pool), 10.0, 500.0)) / 1000.0
        if np.isfinite(ts_pool).any()
        else 0.050
    )
    nu_pool = fit_nu_hz[sync_ident] if np.any(sync_ident) else fit_nu_hz
    raw_med_nu = max(0.5, float(np.nanmedian(nu_pool)) if np.isfinite(nu_pool).any() else 3.0)
    nu_sip_cap = _max_feasible_nu_for_gain(med_lam, med_cv, 1.0, (0.8, 0.2))
    med_nu_sip = min(raw_med_nu, nu_sip_cap) if nu_sip_cap > 0.0 else 0.5

    anchor_sip = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=med_nu_sip,
        lambda_bar=med_lam,
        cv_g=med_cv,
        tau_g=med_tg_s,
        tau_s=med_ts_s,
        dt=dt_s,
        rate_compensation=True,
    )
    extrap_sip = estimate_minimal_readable_assembly_size(
        anchor_sip,
        eval_cfg,
        phase=b_phase,
        n_values=extrap_n_values,
        n_seeds=extrap_n_seeds,
        duration_s=extrap_duration_s,
        seed_offset=b_seed,
    )

    # MIP phi=0.6 with matched pairwise excess rate (nu_MIP * phi^2 = nu_SIP), clamped to g1.
    mip_phi = 0.6
    nu_mip_raw = med_nu_sip / (mip_phi**2)
    nu_mip_cap = _max_feasible_nu_for_gain(med_lam, med_cv, mip_phi, (0.8, 0.2))
    med_nu_mip = min(nu_mip_raw, nu_mip_cap) if nu_mip_cap > 0.0 else 0.5
    anchor_mip = GenParams(
        n_neurons=2,
        phi=mip_phi,
        nu=med_nu_mip,
        lambda_bar=med_lam,
        cv_g=med_cv,
        tau_g=med_tg_s,
        tau_s=med_ts_s,
        dt=dt_s,
        rate_compensation=True,
    )
    extrap_mip = estimate_minimal_readable_assembly_size(
        anchor_mip,
        eval_cfg,
        phase=b_phase,
        n_values=extrap_n_values,
        n_seeds=extrap_n_seeds,
        duration_s=extrap_duration_s,
        seed_offset=b_seed + 500,
    )

    extrap_bundle = {
        "exploratory": True,
        "target_pd": extrap_sip["target_pd"],
        "n_min_readable": extrap_sip["n_min_readable"],
        "n_min_readable_sip": extrap_sip["n_min_readable"],
        "n_min_readable_mip": extrap_mip["n_min_readable"],
        "curve": extrap_sip["curve"],
        "curve_mip": extrap_mip["curve"],
        "anchor_params": extrap_sip["anchor_params"],
        "anchor_params_mip": extrap_mip["anchor_params"],
    }

    extrap_n = np.array([row["n_neurons"] for row in extrap_sip["curve"]], dtype=np.int64)
    extrap_pd = np.array([row["o2_pd_mean"] for row in extrap_sip["curve"]], dtype=np.float64)
    extrap_lo = np.array([row["o2_pd_ci95_low"] for row in extrap_sip["curve"]], dtype=np.float64)
    extrap_hi = np.array([row["o2_pd_ci95_high"] for row in extrap_sip["curve"]], dtype=np.float64)
    extrap_mip_pd = np.array([row["o2_pd_mean"] for row in extrap_mip["curve"]], dtype=np.float64)
    extrap_mip_lo = np.array(
        [row["o2_pd_ci95_low"] for row in extrap_mip["curve"]], dtype=np.float64
    )
    extrap_mip_hi = np.array(
        [row["o2_pd_ci95_high"] for row in extrap_mip["curve"]], dtype=np.float64
    )

    ds = xr.Dataset(
        data_vars={
            **{
                k: (("stratum", "pair", "uea_method", "bin_width_ms"), v)
                for k, v in uea_arrays.items()
            },
            "eval_pair_stratum": (("eval_pair",), pair_stratum),
            "eval_pair_u0": (("eval_pair",), pair_u0),
            "eval_pair_u1": (("eval_pair",), pair_u1),
            "o2f_readable_fraction": (("eval_pair",), o2_real_frac),
            "o2f_dither_chance_fraction": (("eval_pair",), o2_dither_frac),
            "o2f_real_hits": (("eval_pair",), o2_real_hits),
            "o2f_dither_hits_mean": (("eval_pair",), o2_dither_hits_mean),
            "o2f_far_chance_hz": (("eval_pair",), o2_far_chance),
            "cs_readable_fraction": (("eval_pair",), cs_real_frac),
            "cs_dither_chance_fraction": (("eval_pair",), cs_dither_frac),
            "cs_real_hits": (("eval_pair",), cs_real_hits),
            "cs_dither_hits_mean": (("eval_pair",), cs_dither_hits_mean),
            "cs_far_chance_hz": (("eval_pair",), cs_far_chance),
            "n_ues_heldout": (("eval_pair",), n_ues_held),
            "hmm_fit_cv_g": (("eval_pair",), fit_cv_g),
            "hmm_fit_tau_g_ms": (("eval_pair",), fit_tau_g_ms),
            "hmm_fit_tau_s_ms": (("eval_pair",), fit_tau_s_ms),
            "hmm_fit_nu_hz": (("eval_pair",), fit_nu_hz),
            "hmm_fit_lambda_hz": (("eval_pair",), fit_lam_hz),
            "hmm_fit_delta_ll": (("eval_pair",), fit_delta_ll),
            "extrap_o2_pd_mean": (("extrap_n",), extrap_pd),
            "extrap_o2_pd_ci95_low": (("extrap_n",), extrap_lo),
            "extrap_o2_pd_ci95_high": (("extrap_n",), extrap_hi),
            "extrap_mip_o2_pd_mean": (("extrap_n",), extrap_mip_pd),
            "extrap_mip_o2_pd_ci95_low": (("extrap_n",), extrap_mip_lo),
            "extrap_mip_o2_pd_ci95_high": (("extrap_n",), extrap_mip_hi),
        },
        coords={
            "stratum": np.array(strata, dtype=object),
            "pair": np.arange(n_pairs, dtype=np.int64),
            "uea_method": np.array(list(uea_methods), dtype=object),
            "bin_width_ms": np.array(
                [w * 1000.0 for w in an.uea_bin_widths_s], dtype=np.float64
            ),
            "eval_pair": np.arange(n_eval_pairs, dtype=np.int64),
            "extrap_n": extrap_n,
        },
        attrs={
            "experiment": "realdata_partB_E7",
            "session_id": extracted.session_id,
            "part_b_locked_config": bool(cfg.splits.part_b_locked),
            "seed_phase": b_phase,
            "seed": b_seed,
            "alarm_mode": eval_cfg.alarm_mode,
            "n_surrogates_cal": n_surr_cal,
            "n_surrogates_chance": n_surr_chance,
            "unreadable_pd_threshold": float(extrap_sip["target_pd"]),
            "exploratory_extrapolation": json.dumps(extrap_bundle, sort_keys=True),
            "n_min_readable_exploratory": (
                -1
                if extrap_sip["n_min_readable"] is None
                else int(extrap_sip["n_min_readable"])
            ),
            "n_min_readable_mip_exploratory": (
                -1
                if extrap_mip["n_min_readable"] is None
                else int(extrap_mip["n_min_readable"])
            ),
        },
    )
    if output_path is not None:
        out_p = save_results_zarr(
            ds,
            output_path,
            phase="realdata_part_b",
            config_hash=cfg.config_hash(),
        )
        return load_results_zarr(out_p)
    return ds


def summarize_part_b_results(ds: xr.Dataset) -> dict[str, Any]:
    """Summarize Part B readable fraction vs dither chance, paired CIs, and extrapolation."""
    extrap = json.loads(str(ds.attrs.get("exploratory_extrapolation", "{}")))
    seed_phase: Phase = ds.attrs.get("seed_phase", "confirmatory")
    seed_val = int(ds.attrs.get("seed", 100101))
    sid = str(ds.attrs.get("session_id", "partb"))

    def _rng(tag: str) -> np.random.Generator:
        return make_rngs(seed_phase, f"partb_summary_{sid}", seed_val, stream=tag).numpy_rng

    o2_r = np.asarray(ds["o2f_readable_fraction"].values, dtype=np.float64)
    o2_d = np.asarray(ds["o2f_dither_chance_fraction"].values, dtype=np.float64)
    cs_r = np.asarray(ds["cs_readable_fraction"].values, dtype=np.float64)
    cs_d = np.asarray(ds["cs_dither_chance_fraction"].values, dtype=np.float64)
    n_ues = np.asarray(ds["n_ues_heldout"].values, dtype=np.int64)

    out: dict[str, Any] = {
        "session_id": sid,
        "n_pairs_evaluated": int(ds.sizes["eval_pair"]),
        "n_pairs_with_ues": int(np.sum(n_ues > 0)),
        "n_ues_heldout_total": int(np.sum(n_ues)),
        "n_surrogates_cal": int(ds.attrs.get("n_surrogates_cal", 0)),
        "n_surrogates_chance": int(ds.attrs.get("n_surrogates_chance", 0)),
        "readable_fraction": {
            "O2f_real": _bootstrap_ci_dict(o2_r, rng=_rng("o2_r")),
            "O2f_dither_chance": _bootstrap_ci_dict(o2_d, rng=_rng("o2_d")),
            "O2f_paired_diff": _bootstrap_ci_dict(o2_r - o2_d, rng=_rng("o2_diff")),
            "CS_fixed_real": _bootstrap_ci_dict(cs_r, rng=_rng("cs_r")),
            "CS_fixed_dither_chance": _bootstrap_ci_dict(cs_d, rng=_rng("cs_d")),
            "CS_fixed_paired_diff": _bootstrap_ci_dict(cs_r - cs_d, rng=_rng("cs_diff")),
        },
        "fitted_pair_params": {
            "cv_g": _quantiles(np.asarray(ds["hmm_fit_cv_g"].values, dtype=np.float64)),
            "tau_g_ms": _quantiles(np.asarray(ds["hmm_fit_tau_g_ms"].values, dtype=np.float64)),
            "nu_hz": _quantiles(np.asarray(ds["hmm_fit_nu_hz"].values, dtype=np.float64)),
            "lambda_hz": _quantiles(np.asarray(ds["hmm_fit_lambda_hz"].values, dtype=np.float64)),
        },
        "exploratory_extrapolation": extrap,
    }
    if "o2f_real_hits" in ds and "cs_real_hits" in ds:
        out["readable_fraction_ue_weighted"] = {
            "O2f_real": _ue_weighted_cluster_bootstrap(
                ds["o2f_real_hits"].values, n_ues, rng=_rng("o2_w_r")
            ),
            "O2f_dither_chance": _ue_weighted_cluster_bootstrap(
                ds["o2f_dither_hits_mean"].values, n_ues, rng=_rng("o2_w_d")
            ),
            "CS_fixed_real": _ue_weighted_cluster_bootstrap(
                ds["cs_real_hits"].values, n_ues, rng=_rng("cs_w_r")
            ),
            "CS_fixed_dither_chance": _ue_weighted_cluster_bootstrap(
                ds["cs_dither_hits_mean"].values, n_ues, rng=_rng("cs_w_d")
            ),
        }
    if "o2f_far_chance_hz" in ds and "cs_far_chance_hz" in ds:
        out["heldout_dither_far_hz"] = {
            "O2f": _quantiles(np.asarray(ds["o2f_far_chance_hz"].values, dtype=np.float64)),
            "CS_fixed": _quantiles(np.asarray(ds["cs_far_chance_hz"].values, dtype=np.float64)),
        }
    return out


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Real-data pipeline CLI for readsync.")
    sub = parser.add_subparsers(dest="stage", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch real-data session files into git-ignored data/.")
    p_fetch.add_argument("--config", type=Path, default=Path("config/realdata.yaml"))
    p_fetch.add_argument("--session", type=str, default=None)
    p_fetch.add_argument("--force", action="store_true")
    p_fetch.add_argument("--allow-part-b", action="store_true")

    p_ext = sub.add_parser("extract", help="Extract selected units and trial SpikeBatches to Zarr.")
    p_ext.add_argument("--config", type=Path, default=Path("config/realdata.yaml"))
    p_ext.add_argument("--session", type=str, default=None)
    p_ext.add_argument(
        "--output", type=Path, default=Path("results/realdata/partA_extracted.zarr")
    )
    p_ext.add_argument("--allow-part-b", action="store_true")

    p_fit = sub.add_parser("parta-fit", help="Run Part A UEA, HMM calibration, and PPCs.")
    p_fit.add_argument("--config", type=Path, default=Path("config/realdata.yaml"))
    p_fit.add_argument(
        "--extracted", type=Path, default=Path("results/realdata/partA_extracted.zarr")
    )
    p_fit.add_argument("--output", type=Path, default=Path("results/realdata/partA_fit.zarr"))
    p_fit.add_argument("--summary-json", type=Path, default=None)

    p_b = sub.add_parser(
        "partb-eval", help="Run confirmatory Part B E7 readable fraction and extrapolation."
    )
    p_b.add_argument("--config", type=Path, default=Path("config/realdata.yaml"))
    p_b.add_argument("--grid-config", type=Path, default=Path("config/grids/confirmatory.yaml"))
    p_b.add_argument("--observers-config", type=Path, default=Path("config/observers.yaml"))
    p_b.add_argument(
        "--extracted", type=Path, default=Path("results/realdata/partB_extracted.zarr")
    )
    p_b.add_argument("--output", type=Path, default=Path("results/realdata/partB_eval.zarr"))
    p_b.add_argument("--summary-json", type=Path, default=None)
    p_b.add_argument("--allow-part-b", action="store_true")

    args = parser.parse_args(argv)
    cfg = load_realdata_config(args.config)

    if args.stage == "fetch":
        sessions = [args.session] if args.session else list(cfg.splits.part_a_sessions)
        for sid in sessions:
            paths = fetch_session(cfg, sid, force=args.force, allow_part_b=args.allow_part_b)
            print(f"Fetched {sid}: { {k: str(v) for k, v in paths.items()} }")
    elif args.stage == "extract":
        sid = args.session or cfg.splits.part_a_sessions[0]
        session = load_brochier_session(cfg, sid, allow_part_b=args.allow_part_b)
        extracted = extract_session_trials(session, cfg, allow_part_b=args.allow_part_b)
        phase = "realdata_part_b" if sid in cfg.splits.part_b_sessions else "realdata_part_a"
        out = save_extracted_session(extracted, cfg, args.output, phase=phase)
        print(f"Extracted {sid} -> {out}: {json.dumps(extracted.exclusion_log.to_summary_dict())}")
    elif args.stage == "parta-fit":
        extracted = load_extracted_session(args.extracted)
        ds = run_part_a_calibration(extracted, cfg, output_path=args.output)
        summary = summarize_part_a_results(ds)
        if args.summary_json is not None:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(summary, indent=2, sort_keys=True))
    elif args.stage == "partb-eval":
        grid_cfg = load_grid_config(args.grid_config)
        obs_cfg = load_observers_config(args.observers_config)
        extracted = load_extracted_session(args.extracted)
        ds = run_part_b_validation(
            extracted,
            cfg,
            observers_cfg=obs_cfg,
            eval_cfg=grid_cfg.evaluation,
            output_path=args.output,
            allow_part_b=args.allow_part_b,
        )
        summary = summarize_part_b_results(ds)
        if args.summary_json is not None:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(summary, indent=2, sort_keys=True))


__all__ = [
    "ExclusionLog",
    "ExtractedSession",
    "ISI_PPC_EDGES_MS",
    "KNOWN_SHA256",
    "LoadedSession",
    "TrialRecord",
    "UnitRecord",
    "UnitSelectionMetrics",
    "compute_pair_ppc_summary",
    "compute_ue_readable_fraction",
    "dither_spike_batch",
    "estimate_minimal_readable_assembly_size",
    "evaluate_pair_ppc",
    "extract_hmm_summary",
    "extract_session_trials",
    "fetch_session",
    "generate_dither_surrogates",
    "load_brochier_session",
    "load_extracted_session",
    "loaded_session_from_neo_segment",
    "parse_brochier_odml",
    "run_all_valid_pairs_uea",
    "run_part_a_calibration",
    "run_part_b_validation",
    "save_extracted_session",
    "select_units_and_pairs",
    "simulate_from_hmm_params",
    "summarize_part_a_results",
    "summarize_part_b_results",
]

if __name__ == "__main__":
    _main()
