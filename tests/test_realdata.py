"""Unit and integration tests for real-data config, Part B lock, extraction, surrogates, and PPC."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import neo
import numpy as np
import pytest
import quantities as pq
import torch

from readsync.generate import generate_batch
from readsync.io import load_results_zarr
from readsync.plots import plot_f7_realdata
from readsync.realdata import (
    ExclusionLog,
    ExtractedSession,
    LoadedSession,
    TrialRecord,
    UnitRecord,
    UnitSelectionMetrics,
    compute_pair_ppc_summary,
    compute_ue_readable_fraction,
    dither_spike_batch,
    extract_session_trials,
    fetch_session,
    generate_dither_surrogates,
    load_brochier_session,
    load_extracted_session,
    loaded_session_from_neo_segment,
    parse_brochier_odml,
    run_part_a_calibration,
    run_part_b_validation,
    save_extracted_session,
    select_units_and_pairs,
    simulate_from_hmm_params,
    summarize_part_a_results,
    summarize_part_b_results,
)
from readsync.seeds import make_rngs
from readsync.types import (
    Condition,
    DriftCriterionConfig,
    GenParams,
    PartBLockedError,
    RealDataAnalysisConfig,
    RealDataConfig,
    RealDataDatasetConfig,
    RealDataExtractionConfig,
    RealDataSelectionConfig,
    RealDataSplitsConfig,
    RealDataSurrogateConfig,
    SessionFileSpec,
    SpikeBatch,
    load_grid_config,
    load_observers_config,
    load_realdata_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_config(
    *,
    part_b_locked: bool = True,
    duration_s: float = 0.6,
    n_random_pairs: int | None = None,
    n_top_uea: int = 2,
) -> RealDataConfig:
    return RealDataConfig(
        status="provisional",
        dataset=RealDataDatasetConfig(
            primary="brochier_2018_macaque_m1",
            source="gnode_gin",
            repo="INT/multielectrode_grasp",
            doi="10.12751/g-node.f83565",
            license="CC-BY-4.0",
            format="blackrock_nev_odml",
            base_url="https://example.invalid/datasets_blackrock",
            data_dir="data/synth",
            sessions={
                "synth-a": SessionFileSpec(
                    session_id="synth-a",
                    subject="monkey_A",
                    nev_file="synth-a.nev",
                    odml_file="synth-a.odml",
                ),
                "synth-b": SessionFileSpec(
                    session_id="synth-b",
                    subject="monkey_B",
                    nev_file="synth-b.nev",
                    odml_file="synth-b.odml",
                ),
            },
        ),
        selection=RealDataSelectionConfig(
            require_sua=True,
            min_firing_rate_hz=5.0,
            isi_refractory_s=0.0015,
            max_isi_violation_frac=0.01,
            exclude_same_electrode_pairs=True,
            drift_criterion=DriftCriterionConfig(
                max_half_session_rel_drift=0.50,
                min_block_presence_frac=0.80,
                presence_block_trials=5,
            ),
        ),
        extraction=RealDataExtractionConfig(
            align_event="CUE-ON",
            window_start_s=-0.1,
            window_end_s=-0.1 + duration_s,
            dt_s=0.001,
            correct_trials_only=True,
            performance_code=255,
            stratify_by="grip_type",
            strata=("PG", "SG"),
        ),
        surrogates=RealDataSurrogateConfig(dither_half_width_s=0.005, n_surrogates=10),
        splits=RealDataSplitsConfig(
            part_a_sessions=("synth-a",),
            part_b_sessions=("synth-b",),
            part_b_locked=part_b_locked,
        ),
        analysis=RealDataAnalysisConfig(
            seed_phase="dev",
            seed=7,
            hmm_n_restarts=2,
            hmm_max_iter=20,
            hmm_n_random_pairs=n_random_pairs,
            hmm_n_top_uea_pairs=n_top_uea,
            n_workers=1,
            uea_methods=("analytic_trial_by_trial", "analytic_trial_average"),
            uea_bin_widths_s=(0.001, 0.005),
            uea_window_s=0.100,
            uea_step_s=0.025,
            uea_alpha=0.05,
            ppc_n_simulations=2,
            ppc_ccg_max_lag_s=0.020,
            ppc_window_s=0.100,
        ),
    )


def test_realdata_yaml_config_loads_and_validates() -> None:
    cfg = load_realdata_config(REPO_ROOT / "config" / "realdata.yaml")
    assert cfg.status == "frozen"
    assert cfg.dataset.primary == "brochier_2018_macaque_m1"
    assert cfg.dataset.license == "CC-BY-4.0"
    assert cfg.splits.part_a_sessions == ("l101210-001",)
    assert cfg.splits.part_b_sessions == ("i140703-001",)
    assert cfg.splits.part_b_locked is True
    assert math.isclose(cfg.extraction.window_start_s, -0.3)
    assert math.isclose(cfg.extraction.window_end_s, 1.3)
    assert cfg.extraction.n_steps == 1600
    assert math.isclose(cfg.selection.min_firing_rate_hz, 5.0)
    assert cfg.selection.exclude_same_electrode_pairs is True
    assert len(cfg.config_hash()) == 64


def test_part_b_lock_is_enforced_everywhere(tmp_path: Path) -> None:
    cfg = load_realdata_config(REPO_ROOT / "config" / "realdata.yaml")
    part_b_id = cfg.splits.part_b_sessions[0]

    # Locked Part B cannot be bypassed even when allow_part_b=True.
    with pytest.raises(PartBLockedError):
        cfg.assert_session_allowed(part_b_id)
    with pytest.raises(PartBLockedError):
        cfg.assert_session_allowed(part_b_id, allow_part_b=True)
    with pytest.raises(PartBLockedError):
        fetch_session(cfg, part_b_id, base_dir=tmp_path, allow_part_b=True)
    with pytest.raises(PartBLockedError):
        load_brochier_session(cfg, part_b_id, base_dir=tmp_path, allow_part_b=True)

    dummy_b = LoadedSession(
        session_id=part_b_id,
        subject="monkey_N",
        t_start_s=0.0,
        t_stop_s=10.0,
        units=(),
        trials=(),
    )
    with pytest.raises(PartBLockedError):
        select_units_and_pairs(dummy_b, cfg, allow_part_b=True)
    with pytest.raises(PartBLockedError):
        extract_session_trials(dummy_b, cfg, allow_part_b=True)

    # Even when unlocked in a test config, Part B still requires explicit allow_part_b=True.
    unlocked_cfg = _make_synthetic_config(part_b_locked=False)
    with pytest.raises(PartBLockedError):
        unlocked_cfg.assert_session_allowed("synth-b", allow_part_b=False)
    unlocked_cfg.assert_session_allowed("synth-b", allow_part_b=True)


def test_splits_validation_rejects_overlap_and_shared_subject() -> None:
    with pytest.raises(ValueError, match="overlap"):
        RealDataSplitsConfig(
            part_a_sessions=("s1",),
            part_b_sessions=("s1",),
            part_b_locked=True,
        )

    base = _make_synthetic_config()
    shared_subject_sessions = {
        "synth-a": SessionFileSpec("synth-a", "same_monkey", "a.nev", "a.odml"),
        "synth-b": SessionFileSpec("synth-b", "same_monkey", "b.nev", "b.odml"),
    }
    with pytest.raises(ValueError, match="share subjects"):
        RealDataConfig(
            status=base.status,
            dataset=RealDataDatasetConfig(
                primary=base.dataset.primary,
                source=base.dataset.source,
                repo=base.dataset.repo,
                doi=base.dataset.doi,
                license=base.dataset.license,
                format=base.dataset.format,
                base_url=base.dataset.base_url,
                data_dir=base.dataset.data_dir,
                sessions=shared_subject_sessions,
            ),
            selection=base.selection,
            extraction=base.extraction,
            surrogates=base.surrogates,
            splits=base.splits,
            analysis=base.analysis,
        )


def test_odml_xml_parser_and_neo_segment_loader(tmp_path: Path) -> None:
    odml_xml = """<?xml version="1.0" encoding="ISO-8859-1"?>
<odML version="1.1">
  <section>
    <name>UtahArray</name>
    <section>
      <name>Array</name>
      <section>
        <name>Electrode_005</name>
        <section>
          <name>OfflineSpikeSorting</name>
          <property><name>SUAIDs</name><value>[1,2]</value></property>
          <property><name>MUAID</name><value>3</value></property>
          <property><name>NoiseIDs</name><value>[0,255]</value></property>
          <section>
            <name>Unit_01</name>
            <property><name>SNR</name><value>4.5</value></property>
          </section>
          <section>
            <name>Unit_02</name>
            <property><name>SNR</name><value>3.2</value></property>
          </section>
        </section>
      </section>
    </section>
  </section>
  <section>
    <name>Recording</name>
    <section>
      <name>TaskSettings</name>
      <section>
        <name>Trial_001</name>
        <property><name>TrialID</name><value>1</value></property>
        <property><name>PerformanceCode</name><value>191</value></property>
        <property><name>TrialType</name><value>PGHF</value></property>
        <section>
          <name>DigitalEvents</name>
          <property><name>CUE-ON</name><unit>1./30000*s</unit><value>30000</value></property>
        </section>
      </section>
      <section>
        <name>Trial_002</name>
        <property><name>TrialID</name><value>2</value></property>
        <property><name>PerformanceCode</name><value>255</value></property>
        <property><name>TrialType</name><value>SGLF</value></property>
        <section>
          <name>DigitalEvents</name>
          <property><name>CUE-ON</name><unit>1./30000*s</unit><value>90000</value></property>
        </section>
      </section>
    </section>
  </section>
</odML>
"""
    odml_path = tmp_path / "mini.odml"
    odml_path.write_text(odml_xml, encoding="utf-8")

    unit_meta, trials = parse_brochier_odml(odml_path, align_event="CUE-ON")
    assert unit_meta[(5, 1)]["is_sua"] is True
    assert math.isclose(unit_meta[(5, 1)]["snr"], 4.5)
    assert unit_meta[(5, 2)]["is_sua"] is True
    assert unit_meta[(5, 3)]["is_mua"] is True
    assert unit_meta[(5, 0)]["is_noise"] is True
    assert len(trials) == 2
    assert (trials[0].trial_id, trials[0].performance_code, trials[0].stratum) == (1, 191, "PG")
    assert math.isclose(trials[0].align_time_s, 1.0)
    assert (trials[1].trial_id, trials[1].performance_code, trials[1].stratum) == (2, 255, "SG")
    assert math.isclose(trials[1].align_time_s, 3.0)

    seg = neo.Segment()
    st1 = neo.SpikeTrain([0.5, 1.2, 2.8] * pq.s, t_start=0.0 * pq.s, t_stop=5.0 * pq.s)
    st1.annotate(channel_id=5, unit_id=1)
    st3 = neo.SpikeTrain([0.9, 1.5] * pq.s, t_start=0.0 * pq.s, t_stop=5.0 * pq.s)
    st3.annotate(channel_id=5, unit_id=3)
    seg.spiketrains.extend([st1, st3])

    loaded = loaded_session_from_neo_segment(
        seg, session_id="synth-a", subject="monkey_A", trials=trials, unit_metadata=unit_meta
    )
    assert len(loaded.units) == 2
    assert loaded.units[0].is_sua is True
    assert loaded.units[1].is_sua is False and loaded.units[1].is_mua is True


def test_selection_funnel_and_same_electrode_exclusion(tmp_path: Path) -> None:
    cfg = _make_synthetic_config(duration_s=0.5)
    # 20 valid correct trials (10 PG + 10 SG), spaced 1.0 s apart, plus 2 error trials.
    trials: list[TrialRecord] = []
    for k in range(20):
        t_align = 1.0 + k * 1.0
        tt = "PGHF" if k % 2 == 0 else "SGLF"
        trials.append(TrialRecord(k + 1, 255, tt, tt[:2], t_align))
    trials.append(TrialRecord(21, 191, "PGHF", "PG", 22.0))
    trials.append(TrialRecord(22, 175, "SGHF", "SG", 23.0))

    def regular_spikes(rate_hz: float, active_trials: list[int]) -> np.ndarray:
        step = 1.0 / rate_hz
        pts = []
        for idx in active_trials:
            t0 = 1.0 + idx * 1.0 - 0.1
            pts.append(np.arange(t0 + 0.01, t0 + 0.49, step))
        return np.sort(np.concatenate(pts)) if pts else np.empty(0, dtype=np.float64)

    all_idx = list(range(20))
    # 1) Non-SUA unit (MUA)
    u_mua = UnitRecord(1, 0, False, True, False, regular_spikes(20.0, all_idx), snr=2.0)
    # 2) SUA with refractory-period violations (>1% ISI < 1.5 ms)
    base_sp = regular_spikes(20.0, all_idx)
    dup_sp = np.sort(np.concatenate([base_sp, base_sp[:15] + 0.0005]))
    u_isi = UnitRecord(2, 1, True, False, False, dup_sp, snr=3.0)
    # 3) SUA with low firing rate (<5 Hz)
    u_low = UnitRecord(3, 1, True, False, False, regular_spikes(2.5, all_idx), snr=3.5)
    # 4) SUA with severe drift (>50% half-session drift: 25 Hz first half, 5 Hz second half)
    sp_drift = np.sort(
        np.concatenate(
            [regular_spikes(25.0, list(range(10))), regular_spikes(5.0, list(range(10, 20)))]
        )
    )
    u_drift = UnitRecord(4, 1, True, False, False, sp_drift, snr=4.0)
    # 5) SUA with low block presence (silent in middle blocks, balanced across halves)
    sp_drop = np.sort(
        np.concatenate(
            [regular_spikes(20.0, list(range(0, 5))), regular_spikes(20.0, list(range(15, 20)))]
        )
    )
    u_pres = UnitRecord(5, 1, True, False, False, sp_drop, snr=4.1)
    # 6-7) Two clean SUAs on the SAME electrode (channel 10)
    u_ch10_a = UnitRecord(10, 1, True, False, False, regular_spikes(15.0, all_idx), snr=5.0)
    u_ch10_b = UnitRecord(10, 2, True, False, False, regular_spikes(18.0, all_idx) + 0.004, snr=5.1)
    # 8-9) Two clean SUAs on distinct electrodes (channels 11 and 12)
    u_ch11 = UnitRecord(11, 1, True, False, False, regular_spikes(12.0, all_idx) + 0.002, snr=4.8)
    u_ch12 = UnitRecord(12, 1, True, False, False, regular_spikes(16.0, all_idx) + 0.006, snr=4.9)

    session = LoadedSession(
        session_id="synth-a",
        subject="monkey_A",
        t_start_s=0.0,
        t_stop_s=25.0,
        units=(u_mua, u_isi, u_low, u_drift, u_pres, u_ch10_a, u_ch10_b, u_ch11, u_ch12),
        trials=tuple(trials),
    )

    extracted = extract_session_trials(session, cfg)
    log = extracted.exclusion_log
    assert log.n_total_units == 9
    assert log.n_excluded_non_sua == 1
    assert log.n_sua_units == 8
    assert log.n_excluded_isi == 1
    assert log.n_excluded_low_rate == 1
    assert log.n_excluded_drift == 1
    assert log.n_excluded_presence == 1
    assert log.n_selected_units == 4
    assert log.n_total_pairs == 6
    assert log.n_excluded_same_electrode == 1
    assert log.n_valid_pairs == 5
    assert log.n_total_trials == 22
    assert log.n_valid_trials == 20
    assert dict(log.trials_per_stratum) == {"PG": 10, "SG": 10}

    # Verify strictly no valid pair shares an electrode.
    for i, j in extracted.valid_pairs:
        assert extracted.selected_units[int(i)].channel_id != (
            extracted.selected_units[int(j)].channel_id
        )

    assert extracted.batches_by_stratum["PG"].x.shape == (10, 4, 500)
    assert extracted.batches_by_stratum["SG"].x.shape == (10, 4, 500)
    assert extracted.batches_by_stratum["PG"].x.dtype == torch.bool
    assert math.isclose(extracted.batches_by_stratum["PG"].dt, 0.001)

    # Verify extracted Zarr round-trip preserves tensors, pairs, and audit counts.
    zarr_path = tmp_path / "extracted.zarr"
    save_extracted_session(extracted, cfg, zarr_path)
    reloaded = load_extracted_session(zarr_path)
    assert reloaded.exclusion_log.to_summary_dict() == log.to_summary_dict()
    np.testing.assert_array_equal(reloaded.valid_pairs, extracted.valid_pairs)
    for stratum in ("PG", "SG"):
        assert torch.equal(
            reloaded.batches_by_stratum[stratum].x, extracted.batches_by_stratum[stratum].x
        )


def test_dither_surrogates_preserve_marginals_and_destroy_synchrony() -> None:
    params = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=15.0,
        lambda_bar=25.0,
        cv_g=0.5,
        tau_g=0.10,
        tau_s=0.30,
        dt=0.001,
    )
    cond = Condition(
        name="dither_check",
        regime="ongoing",
        gen_params=params,
        duration_s=1.0,
        n_trials=40,
        onset_rate_hz=2.0,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 11))

    rng1 = make_rngs("dev", cond.condition_hash(), 12, stream="dither").numpy_rng
    rng2 = make_rngs("dev", cond.condition_hash(), 12, stream="dither").numpy_rng
    s1 = dither_spike_batch(batch, 0.005, rng=rng1, preserve_counts=True)
    s2 = dither_spike_batch(batch, 0.005, rng=rng2, preserve_counts=True)
    assert torch.equal(s1.x, s2.x)

    surrogates = generate_dither_surrogates(
        batch,
        half_width_s=0.005,
        n_surrogates=20,
        rng=make_rngs("dev", cond.condition_hash(), 13, stream="dither").numpy_rng,
    )
    orig_counts = batch.x.sum(dim=2)
    orig_coinc = int((batch.x[:, 0, :] & batch.x[:, 1, :]).sum().item())
    orig_coarse = batch.x.reshape(40, 2, 10, 100).sum(dim=3).float().mean(dim=0)

    surr_coincs = []
    surr_coarses = []
    for surr in surrogates:
        # Exact per-trial, per-neuron spike count preservation.
        assert torch.equal(surr.x.sum(dim=2), orig_counts)
        surr_coincs.append(int((surr.x[:, 0, :] & surr.x[:, 1, :]).sum().item()))
        surr_coarses.append(surr.x.reshape(40, 2, 10, 100).sum(dim=3).float().mean(dim=0))

    # Zero-lag synchrony is destroyed in surrogates.
    assert np.mean(surr_coincs) < 0.4 * orig_coinc
    # Slow 100 ms rate profile is preserved closely across surrogates.
    mean_surr_coarse = torch.stack(surr_coarses, dim=0).mean(dim=0)
    max_rel_err = float(
        ((mean_surr_coarse - orig_coarse).abs() / orig_coarse.clamp(min=0.5)).max().item()
    )
    assert max_rel_err < 0.12


def test_part_a_calibration_and_ppc_integration(tmp_path: Path) -> None:
    cfg = _make_synthetic_config(duration_s=0.5, n_random_pairs=2, n_top_uea=2)
    # Build 3 synthetic units on 3 channels with synchrony between units 0 and 1.
    p_sync = GenParams(
        n_neurons=2, phi=1.0, nu=12.0, lambda_bar=22.0, cv_g=0.4, tau_g=0.08, tau_s=0.20, dt=0.001
    )
    c_sync = Condition(
        name="parta_sync",
        regime="trial_structured",
        gen_params=p_sync,
        duration_s=0.5,
        n_trials=20,
        lock_window_s=(0.15, 0.25),
        p_lock=0.9,
    )
    p_ind = GenParams(
        n_neurons=2, phi=1.0, nu=0.0, lambda_bar=18.0, cv_g=0.3, tau_g=0.10, tau_s=0.20, dt=0.001
    )
    c_ind = Condition(
        name="parta_ind", regime="ongoing", gen_params=p_ind, duration_s=0.5, n_trials=20
    )

    batches = {}
    for s_idx, stratum in enumerate(("PG", "SG")):
        b_sync, _ = generate_batch(c_sync, make_rngs("dev", c_sync.condition_hash(), 20 + s_idx))
        b_ind, _ = generate_batch(c_ind, make_rngs("dev", c_ind.condition_hash(), 30 + s_idx))
        x_cat = torch.cat([b_sync.x, b_ind.x[:, :1, :]], dim=1)  # [20, 3, 500]
        batches[stratum] = SpikeBatch(x=x_cat, dt=0.001, t0=-0.1)

    units = tuple(
        UnitRecord(ch, 1, True, False, False, np.empty(0, dtype=np.float64), snr=4.0)
        for ch in (1, 2, 3)
    )
    from types import MappingProxyType

    from readsync.realdata import ExclusionLog, ExtractedSession, UnitSelectionMetrics

    um = tuple(
        UnitSelectionMetrics(ch, 1, True, 0.0, 20.0, 0.05, 1.0, 4.0, True, "selected")
        for ch in (1, 2, 3)
    )
    log = ExclusionLog(
        session_id="synth-a",
        n_total_units=3,
        n_excluded_non_sua=0,
        n_sua_units=3,
        n_excluded_isi=0,
        n_excluded_low_rate=0,
        n_excluded_drift=0,
        n_excluded_presence=0,
        n_selected_units=3,
        n_total_pairs=3,
        n_excluded_same_electrode=0,
        n_valid_pairs=3,
        n_total_trials=40,
        n_valid_trials=40,
        trials_per_stratum=MappingProxyType({"PG": 20, "SG": 20}),
        unit_metrics=um,
    )
    extracted = ExtractedSession(
        session_id="synth-a",
        subject="monkey_A",
        selected_units=units,
        valid_pairs=np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64),
        exclusion_log=log,
        batches_by_stratum=MappingProxyType(batches),
        clipped_multi_spike_bins=MappingProxyType({"PG": 0, "SG": 0}),
    )

    out_zarr = tmp_path / "partA_fit.zarr"
    ds = run_part_a_calibration(extracted, cfg, output_path=out_zarr)
    assert out_zarr.exists()
    assert ds.attrs["phase"] == "realdata_part_a"
    assert ds.attrs["config_hash"] == cfg.config_hash()
    assert int(ds.sizes["pair"]) == 3
    assert int(ds.sizes["fit_pair"]) >= 4

    # Full HMM warm-started from null gain parameters must never fall below the null model.
    assert np.all(ds["hmm_delta_ll"].values >= -1e-12)
    assert np.all(np.isfinite(ds["ppc_real_ccg_hz"].values))
    assert np.all(np.isfinite(ds["ppc_full_isi_ks"].values))

    # Synchronized pair (0, 1) shows strictly higher log-likelihood gain than independent pairs.
    fit_pids = ds["fit_pair_idx"].values
    dll = ds["hmm_delta_ll"].values
    sync_mask = fit_pids == 0
    ind_mask = fit_pids != 0
    assert np.any(sync_mask) and np.any(ind_mask)
    assert float(dll[sync_mask].mean()) > float(dll[ind_mask].mean()) + 5.0

    # Part A calibration must refuse a Part B session even when unlocked.
    unlocked = dataclasses.replace(
        cfg,
        splits=dataclasses.replace(cfg.splits, part_b_locked=False),
    )
    fake_part_b = dataclasses.replace(extracted, session_id="synth-b")
    with pytest.raises(PartBLockedError):
        run_part_a_calibration(fake_part_b, unlocked)

    summary = summarize_part_a_results(ds)
    assert "hmm_random" in summary and "uea" in summary and "ppc" in summary
    assert "delta_aic" in summary["hmm_random"]
    assert summary["uea"]["analytic_trial_by_trial_bw1ms"]["n_significant_pair_strata"] >= 1

    # Verify n_workers does not perturb config_hash and RealDataConfig is picklable.
    import pickle

    cfg_alt_workers = dataclasses.replace(
        cfg, analysis=dataclasses.replace(cfg.analysis, n_workers=8)
    )
    assert cfg_alt_workers.config_hash() == cfg.config_hash()
    assert pickle.loads(pickle.dumps(cfg)) == cfg

    # Verify saturated-window dithering preserves exact spike counts without silent drops.
    dense_x = torch.zeros((2, 1, 20), dtype=torch.bool)
    dense_x[:, 0, 2:15] = True  # 13 spikes in 13 adjacent bins (> 2*half_w+1 = 5)
    dense_b = SpikeBatch(x=dense_x, dt=0.001)
    dithered_dense = dither_spike_batch(
        dense_b, 0.002, rng=make_rngs("dev", "dense_dither", 0).numpy_rng, preserve_counts=True
    )
    assert torch.equal(dithered_dense.x.sum(dim=2), dense_b.x.sum(dim=2))

    # Verify simulate_from_hmm_params + compute_pair_ppc_summary (including time-varying a_t & CCG).
    from readsync.hmm import HMMParams

    hmm_p = HMMParams.from_gen_params(p_sync, onset_rate_hz=1.0)
    a_pulse = torch.zeros(500, dtype=torch.float64)
    a_pulse[200:210] = 0.5
    hmm_tv = HMMParams(
        p_bg=hmm_p.p_bg,
        pi_z=hmm_p.pi_z,
        P_z=hmm_p.P_z,
        pi_s=torch.tensor([1.0, 0.0], dtype=torch.float64),
        a_t=a_pulse,
        b=hmm_p.b,
        q=hmm_p.q,
        phi=hmm_p.phi,
        dt=hmm_p.dt,
        rate_compensation=True,
        lambda_bar=hmm_p.lambda_bar,
        gains=hmm_p.gains,
    )
    sim_b = simulate_from_hmm_params(
        hmm_tv, n_trials=20, n_steps=500, rng=make_rngs("dev", "sim_tv", 0).numpy_rng
    )
    ppc_s = compute_pair_ppc_summary(sim_b, ccg_max_lag_s=0.020, window_s=0.100)
    assert ppc_s["ccg_hz"].shape == (41,)
    assert math.isclose(float(ppc_s["win_coinc_pmf"].sum()), 1.0, abs_tol=1e-9)

    # Analytical CCG lag check: neuron 1 fires exactly 3 ms after neuron 0.
    lag_x = torch.zeros((4, 2, 100), dtype=torch.bool)
    lag_x[:, 0, 20::15] = True
    lag_x[:, 1, 23::15] = True
    lag_ppc = compute_pair_ppc_summary(
        SpikeBatch(x=lag_x, dt=0.001), ccg_max_lag_s=0.010, window_s=0.050
    )
    peak_lag = float(lag_ppc["ccg_lags_ms"][int(np.argmax(lag_ppc["ccg_hz"]))])
    assert peak_lag == 3.0
    assert float(lag_ppc["isi_hist"].sum()) <= 1.0 + 1e-12


def test_compute_ue_readable_fraction_strictly_causal() -> None:
    ue_mask = np.zeros((3, 250), dtype=np.bool_)
    ue_mask[0, 50] = True
    ue_mask[1, 120] = True
    ue_mask[2, 80] = True

    alarms = np.zeros((3, 250), dtype=np.bool_)
    alarms[0, 45] = True  # 5 ms BEFORE UE at 50 -> must NOT count when pre_window_s=0.0
    alarms[1, 130] = True  # 10 ms AFTER UE at 120 -> counts
    alarms[2, 190] = True  # 110 ms AFTER UE at 80 (> 100 ms budget) -> must NOT count

    n_ues, n_hits, frac = compute_ue_readable_fraction(
        alarms,
        ue_mask,
        dt=0.001,
        bin_width_s=0.001,
        latency_budget_s=0.100,
    )
    assert n_ues == 3
    assert n_hits == 1
    assert frac == pytest.approx(1.0 / 3.0)

    # Explicit non-zero pre_window_s matches the pre-UE alarm as requested.
    n_ues_pre, n_hits_pre, _ = compute_ue_readable_fraction(
        alarms,
        ue_mask,
        dt=0.001,
        bin_width_s=0.001,
        latency_budget_s=0.100,
        pre_window_s=0.010,
    )
    assert n_ues_pre == 3
    assert n_hits_pre == 2


def test_part_b_lock_validation_low_rate_and_disjoint_surrogates(tmp_path: Path) -> None:
    from types import MappingProxyType

    real_cfg = load_realdata_config(REPO_ROOT / "config" / "realdata.yaml")
    grid_cfg = load_grid_config(REPO_ROOT / "config" / "grids" / "confirmatory.yaml")
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")

    assert real_cfg.splits.part_b_locked is True
    assert real_cfg.analysis.part_b_seed_phase == "confirmatory"
    assert real_cfg.analysis.part_b_seed >= 100_000
    with pytest.raises(PartBLockedError):
        real_cfg.assert_session_allowed("i140703-001", allow_part_b=False)
    with pytest.raises(PartBLockedError):
        real_cfg.assert_session_allowed("i140703-001", allow_part_b=True)

    # Pair (0, 1): strongly synchronized in trial-locked window so held-out UEs are guaranteed.
    # Unit 2: low firing rate (~1.5 Hz < 3.371 Hz) to verify C-S does not crash on quiet strata.
    p_sync = GenParams(
        n_neurons=2, phi=1.0, nu=15.0, lambda_bar=25.0, cv_g=0.2, tau_g=0.1, tau_s=0.15, dt=0.001
    )
    cond_sync = Condition(
        "synth_b_sync",
        "trial_structured",
        p_sync,
        duration_s=0.6,
        n_trials=24,
        lock_window_s=(0.15, 0.35),
        p_lock=0.95,
    )
    b_sync, _ = generate_batch(cond_sync, make_rngs("dev", cond_sync.condition_hash(), 7))

    p_low = GenParams(
        n_neurons=2, phi=1.0, nu=0.0, lambda_bar=1.5, cv_g=0.1, tau_g=0.1, tau_s=0.1, dt=0.001
    )
    cond_low = Condition("synth_b_low", "ongoing", p_low, duration_s=0.6, n_trials=24)
    b_low, _ = generate_batch(cond_low, make_rngs("dev", cond_low.condition_hash(), 8))

    b_pg = SpikeBatch(x=torch.cat([b_sync.x, b_low.x[:, :1, :]], dim=1), dt=0.001)
    units = tuple(
        UnitRecord(ch, 1, True, False, False, np.empty(0, dtype=np.float64), snr=4.0)
        for ch in (1, 2, 3)
    )
    um = tuple(
        UnitSelectionMetrics(ch, 1, True, 0.0, 20.0 if ch < 3 else 1.5, 0.0, 1.0, 4.0, True, "ok")
        for ch in (1, 2, 3)
    )
    log = ExclusionLog(
        session_id="synth-b",
        n_total_units=3,
        n_excluded_non_sua=0,
        n_sua_units=3,
        n_excluded_isi=0,
        n_excluded_low_rate=0,
        n_excluded_drift=0,
        n_excluded_presence=0,
        n_selected_units=3,
        n_total_pairs=2,
        n_excluded_same_electrode=0,
        n_valid_pairs=2,
        n_total_trials=24,
        n_valid_trials=24,
        trials_per_stratum=MappingProxyType({"PG": 24}),
        unit_metrics=um,
    )
    extracted = ExtractedSession(
        session_id="synth-b",
        subject="monkey_B",
        selected_units=units,
        valid_pairs=np.array([[0, 1], [0, 2]], dtype=np.int64),
        exclusion_log=log,
        batches_by_stratum=MappingProxyType({"PG": b_pg}),
        clipped_multi_spike_bins=MappingProxyType({"PG": 0}),
    )

    cfg_b = dataclasses.replace(
        real_cfg,
        dataset=dataclasses.replace(
            real_cfg.dataset,
            sessions={
                **real_cfg.dataset.sessions,
                "synth-b": dataclasses.replace(
                    real_cfg.dataset.sessions["i140703-001"], session_id="synth-b"
                ),
            },
        ),
        splits=RealDataSplitsConfig(
            part_a_sessions=("l101210-001",),
            part_b_sessions=("synth-b",),
            part_b_locked=True,
        ),
        surrogates=RealDataSurrogateConfig(dither_half_width_s=0.005, n_surrogates=14),
        analysis=dataclasses.replace(
            real_cfg.analysis,
            hmm_n_restarts=1,
            hmm_max_iter=15,
            hmm_n_top_uea_pairs=2,
        ),
    )

    # Locked Part B must refuse even when allow_part_b=True.
    with pytest.raises(PartBLockedError):
        run_part_b_validation(
            extracted,
            cfg_b,
            observers_cfg=obs_cfg,
            eval_cfg=grid_cfg.evaluation,
            allow_part_b=True,
        )

    cfg_b_unlocked = dataclasses.replace(
        cfg_b,
        splits=dataclasses.replace(cfg_b.splits, part_b_locked=False),
    )
    # Unlocked Part B still refuses unless allow_part_b=True, and refuses Part A sessions.
    with pytest.raises(PartBLockedError):
        run_part_b_validation(
            extracted,
            cfg_b_unlocked,
            observers_cfg=obs_cfg,
            eval_cfg=grid_cfg.evaluation,
            allow_part_b=False,
        )
    wrong_part_a = dataclasses.replace(extracted, session_id="l101210-001")
    with pytest.raises(ValueError, match="Part B session"):
        run_part_b_validation(
            wrong_part_a,
            cfg_b_unlocked,
            observers_cfg=obs_cfg,
            eval_cfg=grid_cfg.evaluation,
            allow_part_b=True,
        )

    out_zarr = tmp_path / "partB_eval.zarr"
    ds = run_part_b_validation(
        extracted,
        cfg_b_unlocked,
        observers_cfg=obs_cfg,
        eval_cfg=grid_cfg.evaluation,
        output_path=out_zarr,
        allow_part_b=True,
        max_eval_pairs=2,
        extrap_n_values=(2, 4),
        extrap_n_seeds=3,
        extrap_duration_s=6.0,
    )
    assert out_zarr.exists()
    assert ds.attrs["phase"] == "realdata_part_b"
    assert ds.attrs["config_hash"] == cfg_b_unlocked.config_hash()
    assert ds.attrs["seed_phase"] == "confirmatory"
    assert int(ds.attrs["n_surrogates_cal"]) == 7
    assert int(ds.attrs["n_surrogates_chance"]) == 7
    assert np.all(ds["hmm_fit_delta_ll"].values >= -1e-12)
    assert np.all(np.isfinite(ds["extrap_o2_pd_mean"].values))
    assert np.all(np.isfinite(ds["extrap_mip_o2_pd_mean"].values))

    # Reloaded dataset must match and show genuine readable fraction above dither chance.
    ds_disk = load_results_zarr(out_zarr)
    assert int(np.sum(ds_disk["n_ues_heldout"].values)) > 0
    sync_rows = np.flatnonzero(
        (ds_disk["eval_pair_u0"].values == 0) & (ds_disk["eval_pair_u1"].values == 1)
    )
    assert sync_rows.size == 1
    si = int(sync_rows[0])
    assert int(ds_disk["n_ues_heldout"].values[si]) > 0
    assert float(ds_disk["o2f_readable_fraction"].values[si]) > float(
        ds_disk["o2f_dither_chance_fraction"].values[si]
    )

    summary = summarize_part_b_results(ds_disk)
    assert summary["session_id"] == "synth-b"
    assert summary["n_pairs_with_ues"] >= 1
    assert summary["n_surrogates_cal"] == 7
    assert summary["n_surrogates_chance"] == 7
    assert summary["exploratory_extrapolation"]["exploratory"] is True
    assert "curve_mip" in summary["exploratory_extrapolation"]
    assert "O2f_paired_diff" in summary["readable_fraction"]
    assert "readable_fraction_ue_weighted" in summary
    assert "heldout_dither_far_hz" in summary

    f7_pdf = tmp_path / "f7.pdf"
    f7_png = tmp_path / "f7.png"
    plot_f7_realdata(out_zarr, f7_pdf, output_png=f7_png)
    assert f7_pdf.stat().st_size > 1000
    assert f7_png.stat().st_size > 1000

    # Explicitly verify C-S does not crash on a low-stratum-rate pair (~1.5 Hz < 3.371 Hz).
    extracted_low = dataclasses.replace(
        extracted,
        valid_pairs=np.array([[0, 2]], dtype=np.int64),
    )
    ds_low = run_part_b_validation(
        extracted_low,
        cfg_b_unlocked,
        observers_cfg=obs_cfg,
        eval_cfg=grid_cfg.evaluation,
        allow_part_b=True,
        max_eval_pairs=1,
        extrap_n_values=(2,),
        extrap_n_seeds=2,
        extrap_duration_s=6.0,
    )
    assert int(ds_low.sizes["eval_pair"]) == 1
