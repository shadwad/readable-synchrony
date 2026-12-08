"""Evaluation metrics, threshold calibration, bootstrap CIs, and TOST equivalence testing."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.stats
import torch

from readsync.types import Truth

AlarmMode = Literal["crossing", "exceedance"]
BootstrapStat = Literal["mean", "median"]
TOSTMethod = Literal["bootstrap", "t"]
TOSTOutcome = Literal["negligible", "substantial", "inconclusive"]


@dataclass(frozen=True)
class DetectionMetrics:
    """Event-level detection and false-alarm summary at a fixed threshold."""

    threshold: float
    n_episodes: int
    n_hits: int
    p_d: float
    n_false_alarms: int
    non_episode_time_s: float
    far_hz: float
    latencies_s: np.ndarray  # float64, [n_hits]
    median_latency_s: float


@dataclass(frozen=True)
class CalibrationResult:
    """Result of calibrating a detection threshold to a target false-alarm rate."""

    threshold: float
    target_far_hz: float
    achieved_far_hz: float
    n_false_alarms: int
    non_episode_time_s: float


@dataclass(frozen=True)
class BootstrapCI:
    """Bootstrap point estimate, standard error, and confidence interval."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    confidence: float


@dataclass(frozen=True)
class TOSTResult:
    """Two one-sided tests (TOST) equivalence summary for a paired difference."""

    mean_diff: float
    se: float
    ci90_low: float
    ci90_high: float
    ci95_low: float
    ci95_high: float
    p_lower: float
    p_upper: float
    p_tost: float
    sesoi: float
    outcome: TOSTOutcome
    method: TOSTMethod


@dataclass(frozen=True)
class GapSummary:
    """Paired gap estimate (A - B) combining bootstrap 95% CI and TOST classification."""

    diff_values: np.ndarray
    ci95: BootstrapCI
    tost: TOSTResult


def _to_numpy_2d(tensor: torch.Tensor | np.ndarray, *, name: str) -> np.ndarray:
    arr = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [trials, T], got shape {arr.shape}")
    return arr


def _check_no_nans(arr: np.ndarray, *, name: str) -> None:
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN values")


def _apply_refractory(candidates: np.ndarray, refrac_steps: int) -> np.ndarray:
    """Enforce a minimum separation of ``refrac_steps`` bins between consecutive alarms."""
    n_trials, n_steps = candidates.shape
    if refrac_steps <= 1:
        return candidates.copy()

    alarms = np.zeros((n_trials, n_steps), dtype=np.bool_)
    for r in range(n_trials):
        idx = np.flatnonzero(candidates[r])
        if idx.size == 0:
            continue
        last = -refrac_steps - 1
        kept: list[int] = []
        for t in idx.tolist():
            if t - last >= refrac_steps:
                kept.append(t)
                last = t
        if kept:
            alarms[r, kept] = True
    return alarms


def _candidates_from_scores(
    scores_np: np.ndarray,
    threshold: float,
    *,
    alarm_mode: AlarmMode,
    include_initial: bool,
) -> np.ndarray:
    above = scores_np >= float(threshold)
    if alarm_mode == "exceedance":
        if not include_initial and scores_np.shape[1] > 0:
            out = above.copy()
            out[:, 0] = False
            return out
        return above
    if alarm_mode != "crossing":
        raise ValueError(f"Unknown alarm_mode {alarm_mode!r}; expected 'crossing' or 'exceedance'")

    candidates = np.zeros_like(above, dtype=np.bool_)
    if scores_np.shape[1] == 0:
        return candidates
    if include_initial:
        candidates[:, 0] = above[:, 0]
    if scores_np.shape[1] > 1:
        candidates[:, 1:] = above[:, 1:] & (~above[:, :-1])
    return candidates


def extract_alarms(
    scores: torch.Tensor | np.ndarray,
    threshold: float,
    *,
    dt: float,
    refractory_s: float = 0.050,
    include_initial: bool = True,
    alarm_mode: AlarmMode = "crossing",
) -> np.ndarray:
    """Extract binary alarm mask ``[trials, T]`` from score crossings or exceedances.

    In ``alarm_mode='crossing'`` (default), candidates occur at ``t = 0`` (if ``include_initial``
    and ``scores[:, 0] >= threshold``) and at upward crossings
    ``scores[:, t - 1] < threshold <= scores[:, t]``.
    In ``alarm_mode='exceedance'``, candidates occur wherever ``scores[:, t] >= threshold``.
    Subsequent alarms within ``refractory_s`` seconds of a retained alarm are suppressed.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if refractory_s < 0.0:
        raise ValueError(f"refractory_s must be >= 0, got {refractory_s}")

    scores_np = _to_numpy_2d(scores, name="scores").astype(np.float64, copy=False)
    _check_no_nans(scores_np, name="scores")
    candidates = _candidates_from_scores(
        scores_np, threshold, alarm_mode=alarm_mode, include_initial=include_initial
    )
    refrac_steps = round(refractory_s / dt)
    return _apply_refractory(candidates, refrac_steps)


def extract_spike_alarms(
    spikes: torch.Tensor | np.ndarray,
    *,
    dt: float,
    refractory_s: float = 0.050,
) -> np.ndarray:
    """Extract binary alarm mask ``[trials, T]`` from output spikes with refractory filtering."""
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if refractory_s < 0.0:
        raise ValueError(f"refractory_s must be >= 0, got {refractory_s}")
    spikes_bool = _to_numpy_2d(spikes, name="spikes").astype(np.bool_, copy=False)
    refrac_steps = round(refractory_s / dt)
    return _apply_refractory(spikes_bool, refrac_steps)


def _extract_episode_onsets_and_mask(
    truth_s: np.ndarray,
    *,
    pre_steps: int,
    lag_steps: int,
    include_initial_episode: bool = True,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return per-trial onset indices and boolean union mask of episode/hit windows."""
    n_trials, n_steps = truth_s.shape
    onsets_per_trial: list[np.ndarray] = []
    episode_window_mask = truth_s.copy()

    for r in range(n_trials):
        s_row = truth_s[r]
        onset_mask = np.zeros(n_steps, dtype=np.bool_)
        if n_steps > 0:
            if include_initial_episode:
                onset_mask[0] = bool(s_row[0])
            if n_steps > 1:
                onset_mask[1:] = s_row[1:] & (~s_row[:-1])
        onsets = np.flatnonzero(onset_mask)
        onsets_per_trial.append(onsets)
        for te in onsets.tolist():
            lo = max(0, te - pre_steps)
            hi = min(n_steps, te + lag_steps + 1)
            episode_window_mask[r, lo:hi] = True

    return onsets_per_trial, episode_window_mask


def evaluate_alarms(
    alarms: torch.Tensor | np.ndarray,
    truth_s: torch.Tensor | np.ndarray | None,
    *,
    dt: float,
    threshold: float = math.nan,
    latency_budget_s: float = 0.100,
    pre_window_s: float = 0.010,
    include_initial_episode: bool = True,
) -> DetectionMetrics:
    """Compute event-level ``P_D``, false-alarm rate, and detection latencies from alarms."""
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if latency_budget_s < 0.0:
        raise ValueError(f"latency_budget_s must be >= 0, got {latency_budget_s}")
    if pre_window_s < 0.0:
        raise ValueError(f"pre_window_s must be >= 0, got {pre_window_s}")

    alarms_np = _to_numpy_2d(alarms, name="alarms").astype(np.bool_, copy=False)
    n_trials, n_steps = alarms_np.shape

    if truth_s is None:
        s_np = np.zeros((n_trials, n_steps), dtype=np.bool_)
    else:
        s_np = _to_numpy_2d(truth_s, name="truth_s").astype(np.bool_, copy=False)
        if s_np.shape != alarms_np.shape:
            raise ValueError(
                f"truth_s shape {s_np.shape} does not match alarms shape {alarms_np.shape}"
            )

    lag_steps = round(latency_budget_s / dt)
    pre_steps = round(pre_window_s / dt)
    onsets_per_trial, ep_win_mask = _extract_episode_onsets_and_mask(
        s_np,
        pre_steps=pre_steps,
        lag_steps=lag_steps,
        include_initial_episode=include_initial_episode,
    )

    n_episodes = 0
    n_hits = 0
    latencies: list[float] = []
    for r in range(n_trials):
        onsets = onsets_per_trial[r]
        if onsets.size == 0:
            continue
        alarm_idx = np.flatnonzero(alarms_np[r])
        for te in onsets.tolist():
            n_episodes += 1
            lo = max(0, te - pre_steps)
            hi = min(n_steps - 1, te + lag_steps)
            if alarm_idx.size == 0:
                continue
            pos = int(np.searchsorted(alarm_idx, lo, side="left"))
            if pos < alarm_idx.size and int(alarm_idx[pos]) <= hi:
                n_hits += 1
                latencies.append((int(alarm_idx[pos]) - te) * dt)

    non_ep_mask = ~ep_win_mask
    n_false_alarms = int(np.sum(alarms_np & non_ep_mask))
    non_ep_time_s = float(np.sum(non_ep_mask)) * dt

    p_d = float(n_hits / n_episodes) if n_episodes > 0 else math.nan
    if non_ep_time_s > 0.0:
        far_hz = float(n_false_alarms / non_ep_time_s)
    else:
        far_hz = 0.0 if n_false_alarms == 0 else math.inf

    lat_arr = np.asarray(latencies, dtype=np.float64)
    med_lat = float(np.median(lat_arr)) if lat_arr.size > 0 else math.nan
    return DetectionMetrics(
        threshold=float(threshold),
        n_episodes=n_episodes,
        n_hits=n_hits,
        p_d=p_d,
        n_false_alarms=n_false_alarms,
        non_episode_time_s=non_ep_time_s,
        far_hz=far_hz,
        latencies_s=lat_arr,
        median_latency_s=med_lat,
    )


def evaluate_scores(
    scores: torch.Tensor | np.ndarray,
    truth: Truth | torch.Tensor | np.ndarray | None,
    threshold: float,
    *,
    dt: float,
    refractory_s: float = 0.050,
    latency_budget_s: float = 0.100,
    pre_window_s: float = 0.010,
    include_initial: bool = True,
    alarm_mode: AlarmMode = "crossing",
    include_initial_episode: bool = True,
) -> DetectionMetrics:
    """Extract alarms at ``threshold`` and evaluate ``P_D``, FAR, and latencies."""
    truth_s = truth.S if isinstance(truth, Truth) else truth
    alarms = extract_alarms(
        scores,
        threshold,
        dt=dt,
        refractory_s=refractory_s,
        include_initial=include_initial,
        alarm_mode=alarm_mode,
    )
    return evaluate_alarms(
        alarms,
        truth_s,
        dt=dt,
        threshold=threshold,
        latency_budget_s=latency_budget_s,
        pre_window_s=pre_window_s,
        include_initial_episode=include_initial_episode,
    )


def _non_episode_mask_from_truth(
    shape: tuple[int, int],
    truth_item: Truth | torch.Tensor | np.ndarray | None,
    *,
    pre_steps: int,
    lag_steps: int,
    include_initial_episode: bool,
) -> np.ndarray:
    tr_raw = truth_item.S if isinstance(truth_item, Truth) else truth_item
    if tr_raw is None:
        return np.ones(shape, dtype=np.bool_)
    s_np = _to_numpy_2d(tr_raw, name="truth_s").astype(np.bool_, copy=False)
    if s_np.shape != shape:
        raise ValueError(f"truth_s shape {s_np.shape} does not match expected shape {shape}")
    _, ep_mask = _extract_episode_onsets_and_mask(
        s_np,
        pre_steps=pre_steps,
        lag_steps=lag_steps,
        include_initial_episode=include_initial_episode,
    )
    return ~ep_mask


def _normalize_calibration_items(
    scores_or_items: (
        torch.Tensor
        | np.ndarray
        | Sequence[tuple[torch.Tensor | np.ndarray, Truth | torch.Tensor | np.ndarray | None]]
    ),
    truth_s: Truth | torch.Tensor | np.ndarray | None,
    *,
    pre_steps: int,
    lag_steps: int,
    include_initial_episode: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert single or multi-condition calibration data into ``[(scores, non_ep_mask), ...]``."""
    raw_items: list[tuple[torch.Tensor | np.ndarray, Truth | torch.Tensor | np.ndarray | None]]
    if isinstance(scores_or_items, (torch.Tensor, np.ndarray)):
        raw_items = [(scores_or_items, truth_s)]
    else:
        if truth_s is not None:
            raise ValueError("Pass truth_s=None when providing a sequence of (scores, truth) pairs")
        raw_items = list(scores_or_items)
        if not raw_items:
            raise ValueError("Calibration items sequence must be non-empty")

    normalized: list[tuple[np.ndarray, np.ndarray]] = []
    for sc_item, tr_item in raw_items:
        sc_np = _to_numpy_2d(sc_item, name="scores").astype(np.float64, copy=False)
        _check_no_nans(sc_np, name="scores")
        non_ep = _non_episode_mask_from_truth(
            sc_np.shape,
            tr_item,
            pre_steps=pre_steps,
            lag_steps=lag_steps,
            include_initial_episode=include_initial_episode,
        )
        normalized.append((sc_np, non_ep))
    return normalized


def calibrate_threshold(
    scores_or_items: (
        torch.Tensor
        | np.ndarray
        | Sequence[tuple[torch.Tensor | np.ndarray, Truth | torch.Tensor | np.ndarray | None]]
    ),
    truth_s: Truth | torch.Tensor | np.ndarray | None = None,
    *,
    dt: float,
    target_far_hz: float = 0.1,
    refractory_s: float = 0.050,
    latency_budget_s: float = 0.100,
    pre_window_s: float = 0.010,
    include_initial: bool = True,
    alarm_mode: AlarmMode = "crossing",
    include_initial_episode: bool = True,
) -> CalibrationResult:
    """Calibrate an alarm threshold ``theta`` to achieve ``target_far_hz`` on calibration data.

    Accepts either a single ``(scores, truth_s)`` pair or a sequence of ``(scores, truth)`` pairs
    (supporting both per-condition and pooled condition-agnostic calibration).
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if target_far_hz < 0.0:
        raise ValueError(f"target_far_hz must be >= 0, got {target_far_hz}")

    lag_steps = round(latency_budget_s / dt)
    pre_steps = round(pre_window_s / dt)
    items = _normalize_calibration_items(
        scores_or_items,
        truth_s,
        pre_steps=pre_steps,
        lag_steps=lag_steps,
        include_initial_episode=include_initial_episode,
    )
    non_ep_time_s = float(sum(int(np.sum(non_ep)) for _, non_ep in items)) * dt
    if non_ep_time_s <= 0.0:
        raise ValueError("Calibration data contains zero non-episode time")

    refrac_steps = round(refractory_s / dt)

    def eval_far(theta: float) -> tuple[float, int]:
        fa = 0
        for sc_np, non_ep in items:
            cand = _candidates_from_scores(
                sc_np, theta, alarm_mode=alarm_mode, include_initial=include_initial
            )
            alarms = _apply_refractory(cand, refrac_steps)
            fa += int(np.sum(alarms & non_ep))
        return float(fa / non_ep_time_s), fa

    cand_chunks: list[np.ndarray] = []
    for sc_np, non_ep in items:
        if sc_np.shape[1] == 0:
            continue
        if alarm_mode == "exceedance":
            mask = non_ep.copy()
            if not include_initial:
                mask[:, 0] = False
        else:
            mask = np.zeros_like(non_ep, dtype=np.bool_)
            if include_initial:
                mask[:, 0] = non_ep[:, 0]
            if sc_np.shape[1] > 1:
                mask[:, 1:] = non_ep[:, 1:] & (sc_np[:, 1:] > sc_np[:, :-1])
        vals = sc_np[mask]
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            cand_chunks.append(vals)

    if not cand_chunks:
        finite_vals = [sc[np.isfinite(sc)] for sc, _ in items]
        finite_vals = [v for v in finite_vals if v.size > 0]
        max_sc = max(float(np.max(v)) for v in finite_vals) if finite_vals else 0.0
        theta_zero = max_sc + 1e-12
        far_0, fa_0 = eval_far(theta_zero)
        return CalibrationResult(theta_zero, target_far_hz, far_0, fa_0, non_ep_time_s)

    unique_cand = np.unique(np.concatenate(cand_chunks))
    if target_far_hz == 0.0:
        theta_zero = float(unique_cand[-1]) + 1e-12
        far_0, fa_0 = eval_far(theta_zero)
        return CalibrationResult(theta_zero, target_far_hz, far_0, fa_0, non_ep_time_s)

    # Gallop downward from the upper tail to bracket the high-threshold root above any
    # low-threshold baseline plateau.
    hi = unique_cand.size - 1
    lo: int | None = None
    step = max(1, int(max(1.0, target_far_hz * non_ep_time_s) // 2))
    pos = hi
    prev_pos = hi
    while pos > 0:
        next_pos = max(0, pos - step)
        far_next, _ = eval_far(float(unique_cand[next_pos]))
        if far_next > target_far_hz:
            lo = next_pos
            hi = prev_pos
            break
        prev_pos = next_pos
        pos = next_pos
        step *= 2

    if lo is None:
        probes = np.unique(np.quantile(unique_cand, np.linspace(0.0, 1.0, 65)))
        best_theta = float(unique_cand[0]) - 1e-12
        best_far, best_fa = eval_far(best_theta)
        bracket_hi: float | None = None
        bracket_lo: float | None = None
        for p_val in reversed(probes.tolist()):
            f_val, fa_val = eval_far(p_val)
            if f_val > best_far:
                best_far, best_fa, best_theta = f_val, fa_val, p_val
            if f_val > target_far_hz:
                bracket_lo = p_val
                break
            bracket_hi = p_val

        if bracket_lo is None:
            return CalibrationResult(best_theta, target_far_hz, best_far, best_fa, non_ep_time_s)

        lo = int(np.searchsorted(unique_cand, bracket_lo, side="left"))
        hi = (
            unique_cand.size - 1
            if bracket_hi is None
            else int(np.searchsorted(unique_cand, bracket_hi, side="right")) - 1
        )
        hi = max(lo, min(unique_cand.size - 1, hi))

    while hi - lo > 24:
        mid = (lo + hi) // 2
        far_mid, _ = eval_far(float(unique_cand[mid]))
        if far_mid <= target_far_hz:
            hi = mid
        else:
            lo = mid

    scan_lo = max(0, lo - 4)
    scan_hi = min(unique_cand.size - 1, hi + 4)
    best_idx: int | None = None
    for idx in range(scan_hi, scan_lo - 1, -1):
        far_idx, _ = eval_far(float(unique_cand[idx]))
        if far_idx > target_far_hz:
            best_idx = idx + 1
            break
    if best_idx is None:
        best_idx = scan_lo

    if best_idx >= unique_cand.size:
        theta_star = float(unique_cand[-1]) + 1e-12
    elif best_idx == 0:
        theta_star = float(unique_cand[0]) - 1e-12
    else:
        theta_star = 0.5 * (float(unique_cand[best_idx - 1]) + float(unique_cand[best_idx]))

    achieved_far, n_fa = eval_far(theta_star)
    return CalibrationResult(
        threshold=theta_star,
        target_far_hz=target_far_hz,
        achieved_far_hz=achieved_far,
        n_false_alarms=n_fa,
        non_episode_time_s=non_ep_time_s,
    )


def calibrate_threshold_by_bisection(
    alarm_fn: Callable[[float], Sequence[torch.Tensor | np.ndarray]],
    truth_items: Sequence[Truth | torch.Tensor | np.ndarray | None],
    *,
    dt: float,
    target_far_hz: float = 0.1,
    low: float = -10.0,
    high: float = 20.0,
    n_iter: int = 32,
    refractory_s: float = 0.050,
    latency_budget_s: float = 0.100,
    pre_window_s: float = 0.010,
    include_initial_episode: bool = True,
) -> CalibrationResult:
    """Calibrate a scalar internal threshold (e.g., spiking ``theta_O``) via monotone bisection.

    ``alarm_fn(theta)`` must return a sequence of binary spike/alarm arrays aligned with
    ``truth_items`` whose false-alarm rate decreases monotonically with ``theta`` (using fixed
    common random numbers across calls).
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if target_far_hz < 0.0:
        raise ValueError(f"target_far_hz must be >= 0, got {target_far_hz}")
    if low >= high:
        raise ValueError(f"low ({low}) must be < high ({high})")
    if not truth_items:
        raise ValueError("truth_items must be non-empty")

    lag_steps = round(latency_budget_s / dt)
    pre_steps = round(pre_window_s / dt)
    refrac_steps = round(refractory_s / dt)

    # Probe high endpoint to infer shapes and non-episode masks.
    hi_alarms = [
        _to_numpy_2d(a, name="alarms").astype(np.bool_, copy=False) for a in alarm_fn(high)
    ]
    if len(hi_alarms) != len(truth_items):
        raise ValueError(
            f"alarm_fn returned {len(hi_alarms)} arrays, expected {len(truth_items)}"
        )
    non_ep_masks = [
        _non_episode_mask_from_truth(
            arr.shape,
            tr,
            pre_steps=pre_steps,
            lag_steps=lag_steps,
            include_initial_episode=include_initial_episode,
        )
        for arr, tr in zip(hi_alarms, truth_items, strict=True)
    ]
    non_ep_time_s = float(sum(int(np.sum(m)) for m in non_ep_masks)) * dt
    if non_ep_time_s <= 0.0:
        raise ValueError("Calibration data contains zero non-episode time")

    def eval_far_at(theta: float) -> tuple[float, int]:
        raw_list = alarm_fn(theta)
        fa = 0
        for raw, non_ep in zip(raw_list, non_ep_masks, strict=True):
            sp = _to_numpy_2d(raw, name="alarms").astype(np.bool_, copy=False)
            al = _apply_refractory(sp, refrac_steps)
            fa += int(np.sum(al & non_ep))
        return float(fa / non_ep_time_s), fa

    lo_val, hi_val = float(low), float(high)
    far_hi, fa_hi = eval_far_at(hi_val)
    if far_hi > target_far_hz:
        return CalibrationResult(hi_val, target_far_hz, far_hi, fa_hi, non_ep_time_s)

    far_lo, fa_lo = eval_far_at(lo_val)
    if far_lo <= target_far_hz:
        return CalibrationResult(lo_val, target_far_hz, far_lo, fa_lo, non_ep_time_s)

    for _ in range(n_iter):
        mid = 0.5 * (lo_val + hi_val)
        far_mid, _ = eval_far_at(mid)
        if far_mid <= target_far_hz:
            hi_val = mid
        else:
            lo_val = mid

    achieved_far, n_fa = eval_far_at(hi_val)
    return CalibrationResult(
        threshold=hi_val,
        target_far_hz=target_far_hz,
        achieved_far_hz=achieved_far,
        n_false_alarms=n_fa,
        non_episode_time_s=non_ep_time_s,
    )


def roc_pd_vs_far(
    scores: torch.Tensor | np.ndarray,
    truth: Truth | torch.Tensor | np.ndarray,
    *,
    dt: float,
    refractory_s: float = 0.050,
    latency_budget_s: float = 0.100,
    pre_window_s: float = 0.010,
    n_thresholds: int = 50,
    alarm_mode: AlarmMode = "crossing",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep thresholds across ``scores`` returning ``(thresholds, far_hz, p_d)``."""
    if n_thresholds < 2:
        raise ValueError(f"n_thresholds must be >= 2, got {n_thresholds}")
    sc_np = _to_numpy_2d(scores, name="scores").astype(np.float64, copy=False)
    _check_no_nans(sc_np, name="scores")
    truth_s = truth.S if isinstance(truth, Truth) else truth

    finite = sc_np[np.isfinite(sc_np)]
    if finite.size == 0:
        thresholds = np.array([-1.0, 1.0], dtype=np.float64)
    else:
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        if lo == hi:
            thresholds = np.array([lo - 1e-12, hi + 1e-12], dtype=np.float64)
        else:
            thresholds = np.quantile(finite, np.linspace(0.0, 1.0, n_thresholds))
            thresholds = np.unique(np.concatenate(([lo - 1e-12], thresholds, [hi + 1e-12])))

    fars = np.empty(thresholds.shape, dtype=np.float64)
    pds = np.empty(thresholds.shape, dtype=np.float64)
    for i, th in enumerate(thresholds.tolist()):
        m = evaluate_scores(
            sc_np,
            truth_s,
            th,
            dt=dt,
            refractory_s=refractory_s,
            latency_budget_s=latency_budget_s,
            pre_window_s=pre_window_s,
            alarm_mode=alarm_mode,
        )
        fars[i] = m.far_hz
        pds[i] = m.p_d
    return thresholds, fars, pds


def binwise_auc(
    scores: torch.Tensor | np.ndarray,
    truth: Truth | torch.Tensor | np.ndarray,
) -> float:
    """Compute exact ROC AUC of bin-wise scores against ground-truth ``S_t``."""
    sc_np = _to_numpy_2d(scores, name="scores").astype(np.float64, copy=False).ravel()
    _check_no_nans(sc_np, name="scores")
    truth_s = truth.S if isinstance(truth, Truth) else truth
    y_np = _to_numpy_2d(truth_s, name="truth_s").astype(np.bool_, copy=False).ravel()
    if sc_np.shape != y_np.shape:
        raise ValueError(f"Shape mismatch: scores {sc_np.shape} vs truth_s {y_np.shape}")

    n_pos = int(np.sum(y_np))
    n_neg = int(y_np.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return math.nan

    ranks = scipy.stats.rankdata(sc_np, method="average")
    pos_rank_sum = float(np.sum(ranks[y_np]))
    return float((pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    stat: BootstrapStat = "mean",
    rng: np.random.Generator | None = None,
) -> BootstrapCI:
    """Compute non-parametric bootstrap SE and percentile confidence interval."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")

    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    _check_no_nans(arr, name="values")

    reducer = np.mean if stat == "mean" else np.median
    est = float(reducer(arr))
    if arr.size == 1:
        return BootstrapCI(est, 0.0, est, est, confidence)

    local_rng = rng if rng is not None else np.random.default_rng(0)
    idx = local_rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot = reducer(arr[idx], axis=1)
    alpha = 1.0 - confidence
    ci_low, ci_high = np.quantile(boot, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return BootstrapCI(
        estimate=est,
        se=float(np.std(boot, ddof=1)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence=confidence,
    )


def tost_equivalence(
    diff_values: Sequence[float] | np.ndarray,
    *,
    sesoi: float = 0.05,
    n_resamples: int = 2000,
    method: TOSTMethod = "bootstrap",
    rng: np.random.Generator | None = None,
) -> TOSTResult:
    """Run two one-sided equivalence tests (TOST) on paired per-seed differences.

    Both ``method='bootstrap'`` (default) and ``method='t'`` compute CIs and one-sided p-values
    from the same sampling distribution so ``p_tost < 0.05`` is consistent with the 90% CI
    lying strictly inside ``[-sesoi, +sesoi]``.
    """
    if sesoi <= 0.0:
        raise ValueError(f"sesoi must be > 0, got {sesoi}")
    if method not in ("bootstrap", "t"):
        raise ValueError(f"method must be 'bootstrap' or 't', got {method!r}")
    arr = np.asarray(diff_values, dtype=np.float64).ravel()
    if arr.size < 2:
        raise ValueError("tost_equivalence requires at least 2 observations")
    _check_no_nans(arr, name="diff_values")

    mean_diff = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se_param = sd / math.sqrt(arr.size)
    df = arr.size - 1

    if se_param == 0.0:
        p_lower = 0.0 if mean_diff > -sesoi else 1.0
        p_upper = 0.0 if mean_diff < sesoi else 1.0
        ci90_low = ci90_high = ci95_low = ci95_high = mean_diff
        se = 0.0
    elif method == "t":
        se = se_param
        t_lower = (mean_diff + sesoi) / se
        t_upper = (sesoi - mean_diff) / se
        p_lower = float(scipy.stats.t.sf(t_lower, df=df))
        p_upper = float(scipy.stats.t.sf(t_upper, df=df))
        t90 = float(scipy.stats.t.ppf(0.95, df=df))
        t95 = float(scipy.stats.t.ppf(0.975, df=df))
        ci90_low, ci90_high = mean_diff - t90 * se, mean_diff + t90 * se
        ci95_low, ci95_high = mean_diff - t95 * se, mean_diff + t95 * se
    else:
        local_rng = rng if rng is not None else np.random.default_rng(0)
        idx = local_rng.integers(0, arr.size, size=(n_resamples, arr.size))
        boot = np.mean(arr[idx], axis=1)
        se = float(np.std(boot, ddof=1))
        ci90_low, ci90_high = (float(v) for v in np.quantile(boot, [0.05, 0.95]))
        ci95_low, ci95_high = (float(v) for v in np.quantile(boot, [0.025, 0.975]))
        # Continuity-corrected one-sided bootstrap p-values prevent exact 0 from bypassing Holm.
        p_lower = float((1.0 + np.sum(boot <= -sesoi)) / (n_resamples + 1.0))
        p_upper = float((1.0 + np.sum(boot >= sesoi)) / (n_resamples + 1.0))

    p_tost = max(p_lower, p_upper)
    if ci90_low >= -sesoi and ci90_high <= sesoi:
        outcome: TOSTOutcome = "negligible"
    elif ci95_low > sesoi or ci95_high < -sesoi:
        outcome = "substantial"
    else:
        outcome = "inconclusive"

    return TOSTResult(
        mean_diff=mean_diff,
        se=se,
        ci90_low=ci90_low,
        ci90_high=ci90_high,
        ci95_low=ci95_low,
        ci95_high=ci95_high,
        p_lower=p_lower,
        p_upper=p_upper,
        p_tost=p_tost,
        sesoi=sesoi,
        outcome=outcome,
        method=method,
    )


def compute_gap(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    sesoi: float = 0.05,
    n_resamples: int = 2000,
    method: TOSTMethod = "bootstrap",
    rng: np.random.Generator | None = None,
) -> GapSummary:
    """Compute paired gap ``A - B`` with bootstrap 95% CI and TOST equivalence outcome."""
    a_arr = np.asarray(values_a, dtype=np.float64).ravel()
    b_arr = np.asarray(values_b, dtype=np.float64).ravel()
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: {a_arr.shape} vs {b_arr.shape}")
    diffs = a_arr - b_arr
    ci95 = bootstrap_ci(diffs, confidence=0.95, n_resamples=n_resamples, rng=rng)
    tost = tost_equivalence(diffs, sesoi=sesoi, n_resamples=n_resamples, method=method, rng=rng)
    return GapSummary(diff_values=diffs, ci95=ci95, tost=tost)


def holm_correction(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down family-wise error correction to ``p_values``."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1:
        raise ValueError(f"p_values must be 1D, got shape {p_arr.shape}")
    m = p_arr.size
    if m == 0:
        return p_arr.copy()
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("All p_values must lie in [0, 1]")

    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    scaled = sorted_p * np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    adj = np.empty_like(adj_sorted)
    adj[order] = adj_sorted
    return adj


__all__ = [
    "AlarmMode",
    "BootstrapCI",
    "BootstrapStat",
    "CalibrationResult",
    "DetectionMetrics",
    "GapSummary",
    "TOSTMethod",
    "TOSTOutcome",
    "TOSTResult",
    "binwise_auc",
    "bootstrap_ci",
    "calibrate_threshold",
    "calibrate_threshold_by_bisection",
    "compute_gap",
    "evaluate_alarms",
    "evaluate_scores",
    "extract_alarms",
    "extract_spike_alarms",
    "holm_correction",
    "roc_pd_vs_far",
    "tost_equivalence",
]
