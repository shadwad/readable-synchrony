"""Vectorized Unitary Event analysis (UEA) and Elephant reference adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.special
import torch

from readsync.types import ObserverOutput, SpikeBatch, Truth

UEAMethod = Literal[
    "analytic_trial_by_trial",
    "analytic_trial_average",
    "analytic_TrialByTrial",
    "analytic_TrialAverage",
]

_METHOD_MAP: dict[str, str] = {
    "analytic_trial_by_trial": "analytic_TrialByTrial",
    "analytic_TrialByTrial": "analytic_TrialByTrial",
    "analytic_trial_average": "analytic_TrialAverage",
    "analytic_TrialAverage": "analytic_TrialAverage",
}


def _canonical_method(method: str) -> str:
    if method not in _METHOD_MAP:
        raise ValueError(
            f"Unknown UEA method {method!r}; expected one of {tuple(_METHOD_MAP)}"
        )
    return _METHOD_MAP[method]


@dataclass(frozen=True)
class UEAResult:
    """Window-level and bin-level outputs of Unitary Event analysis."""

    window_starts_s: np.ndarray  # float64, [W]
    window_centers_s: np.ndarray  # float64, [W]
    n_emp: np.ndarray  # float64, [W]
    n_exp: np.ndarray  # float64, [W]
    p_values: np.ndarray  # float64, [W]
    joint_surprise: np.ndarray  # float64, [W]
    significant_windows: np.ndarray  # bool, [W]
    ue_mask: np.ndarray  # bool, [trials, n_bins] at bin_width_s resolution
    method: str
    bin_width_s: float
    window_s: float
    step_s: float
    alpha: float
    n_trials: int
    n_neurons: int

    @property
    def n_windows(self) -> int:
        return int(self.window_starts_s.shape[0])

    @property
    def any_significant(self) -> bool:
        return bool(np.any(self.significant_windows))

    @property
    def max_surprise(self) -> float:
        if self.joint_surprise.size == 0:
            return -math.inf
        return float(np.max(self.joint_surprise))

    @property
    def min_p_value(self) -> float:
        if self.p_values.size == 0:
            return 1.0
        return float(np.min(self.p_values))

    @property
    def n_unitary_events(self) -> int:
        return int(np.sum(self.ue_mask))


@dataclass(frozen=True)
class PairwiseUEABatchResult:
    """Vectorized window-level UEA outputs across an explicit list of neuron pairs."""

    pairs: np.ndarray  # int64, [P, 2]
    window_starts_s: np.ndarray  # float64, [W]
    window_centers_s: np.ndarray  # float64, [W]
    n_emp: np.ndarray  # float64, [P, W]
    n_exp: np.ndarray  # float64, [P, W]
    p_values: np.ndarray  # float64, [P, W]
    joint_surprise: np.ndarray  # float64, [P, W]
    significant_windows: np.ndarray  # bool, [P, W]
    method: str
    bin_width_s: float
    window_s: float
    step_s: float
    alpha: float
    n_trials: int
    n_units: int

    @property
    def n_pairs(self) -> int:
        return int(self.pairs.shape[0])

    @property
    def n_windows(self) -> int:
        return int(self.window_starts_s.shape[0])


def _bin_spike_batch(batch: SpikeBatch, bin_width_s: float) -> np.ndarray:
    """Discretize ``SpikeBatch`` into binary ``[trials, N, n_bins]`` array at ``bin_width_s``."""
    if bin_width_s <= 0.0:
        raise ValueError(f"bin_width_s must be > 0, got {bin_width_s}")
    if bin_width_s < batch.dt - 1e-12:
        raise ValueError(
            f"bin_width_s ({bin_width_s}) must be >= batch.dt ({batch.dt})"
        )

    x_np = batch.x.detach().cpu().numpy()
    n_trials, n_neurons, n_steps = x_np.shape
    ratio = bin_width_s / batch.dt
    m = round(ratio)
    if m >= 1 and math.isclose(ratio, m, rel_tol=1e-9, abs_tol=1e-12):
        n_bins = n_steps // m
        if n_bins < 1:
            raise ValueError(
                f"Batch duration ({n_steps * batch.dt} s) is shorter than bin_width_s "
                f"({bin_width_s} s)"
            )
        if m == 1:
            return x_np[:, :, :n_bins].astype(np.bool_, copy=False)
        return x_np[:, :, : n_bins * m].reshape(n_trials, n_neurons, n_bins, m).any(axis=-1)

    n_bins = int(math.floor((n_steps * batch.dt) / bin_width_s + 1e-12))
    if n_bins < 1:
        raise ValueError(
            f"Batch duration ({n_steps * batch.dt} s) is shorter than bin_width_s ({bin_width_s} s)"
        )
    binned = np.zeros((n_trials, n_neurons, n_bins), dtype=np.bool_)
    trials_idx, neurons_idx, steps_idx = np.nonzero(x_np)
    bin_idx = np.floor(((steps_idx.astype(np.float64) + 0.5) * batch.dt) / bin_width_s).astype(
        np.int64
    )
    valid = (bin_idx >= 0) & (bin_idx < n_bins)
    binned[trials_idx[valid], neurons_idx[valid], bin_idx[valid]] = True
    return binned


def _compute_window_grid(
    n_bins: int,
    bin_width_s: float,
    window_s: float,
    step_s: float,
) -> tuple[np.ndarray, int]:
    """Compute left-edge bin indices and window bin count matching Elephant's ``_winpos``."""
    if window_s <= 0.0:
        raise ValueError(f"window_s must be > 0, got {window_s}")
    if step_s <= 0.0:
        raise ValueError(f"step_s must be > 0, got {step_s}")

    bin_ms = bin_width_s * 1000.0
    win_ms = window_s * 1000.0
    step_ms = step_s * 1000.0
    dur_ms = n_bins * bin_ms

    win_bins = int(math.floor(win_ms / bin_ms + 1e-12))
    if win_bins < 1 or win_bins > n_bins:
        raise ValueError(
            f"window_s ({window_s} s) yields win_bins={win_bins}, invalid for n_bins={n_bins}"
        )

    t_winpos_ms = np.arange(0.0, dur_ms - win_ms + step_ms, step_ms, dtype=np.float64)
    win_starts = np.floor(t_winpos_ms / bin_ms + 1e-12).astype(np.int64)
    win_starts = win_starts[win_starts + win_bins <= n_bins]
    if win_starts.size == 0:
        win_starts = np.array([0], dtype=np.int64)
    return win_starts, win_bins


def _poisson_upper_tail_and_surprise(
    n_emp: np.ndarray,
    n_exp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Poisson upper-tail p-values ``P(X >= n_emp | n_exp)`` and joint surprise."""
    n_emp_f = np.asarray(n_emp, dtype=np.float64)
    n_exp_f = np.asarray(n_exp, dtype=np.float64)

    p_val = np.ones_like(n_emp_f, dtype=np.float64)
    pos_emp = n_emp_f > 0.0
    pos_exp = n_exp_f > 0.0

    p_val[pos_emp & (~pos_exp)] = 0.0
    both_pos = pos_emp & pos_exp
    if np.any(both_pos):
        p_val[both_pos] = scipy.special.gammainc(n_emp_f[both_pos], n_exp_f[both_pos])

    with np.errstate(divide="ignore", invalid="ignore"):
        js = np.log10(1.0 - p_val) - np.log10(p_val)
    return p_val, js


def _build_ue_mask(
    coinc_all: np.ndarray,
    win_starts: np.ndarray,
    win_bins: int,
    significant_windows: np.ndarray,
) -> np.ndarray:
    """Mark coincidence bins falling inside any significant window across trials."""
    _, n_bins = coinc_all.shape
    sig_bin_coverage = np.zeros(n_bins + 1, dtype=np.int64)
    for ws in win_starts[significant_windows]:
        sig_bin_coverage[ws] += 1
        sig_bin_coverage[min(n_bins, ws + win_bins)] -= 1
    in_sig_window = np.cumsum(sig_bin_coverage[:-1]) > 0
    return coinc_all & in_sig_window[None, :]


def _resolve_pattern(pattern: Sequence[int] | None, n_neurons: int) -> np.ndarray:
    """Validate binary spike pattern mask of shape ``[N]`` (default: all active)."""
    if pattern is None:
        return np.ones(n_neurons, dtype=np.bool_)
    arr = np.asarray(pattern, dtype=np.int64)
    if arr.ndim != 1 or arr.shape[0] != n_neurons:
        raise ValueError(f"pattern must have length {n_neurons}, got shape {arr.shape}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("pattern entries must be binary (0 or 1)")
    return arr.astype(np.bool_)


def run_uea(
    batch: SpikeBatch,
    *,
    method: UEAMethod = "analytic_trial_by_trial",
    bin_width_s: float = 0.001,
    window_s: float = 0.100,
    step_s: float = 0.005,
    alpha: float = 0.05,
    pattern: Sequence[int] | None = None,
) -> UEAResult:
    """Run vectorized Unitary Event analysis on a multi-trial ``SpikeBatch``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    canon_method = _canonical_method(method)

    binned = _bin_spike_batch(batch, bin_width_s)  # bool, [R, N, B]
    n_trials, n_neurons, n_bins = binned.shape
    pat = _resolve_pattern(pattern, n_neurons)
    win_starts, win_bins = _compute_window_grid(n_bins, bin_width_s, window_s, step_s)
    win_ends = win_starts + win_bins

    if bool(np.all(pat)):
        coinc_all = np.all(binned, axis=1)  # bool, [R, B]
    else:
        coinc_all = np.all(binned == pat[None, :, None], axis=1)

    coinc_sum = coinc_all.sum(axis=0, dtype=np.int64)  # [B]
    coinc_csum = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(coinc_sum)))
    n_emp = (coinc_csum[win_ends] - coinc_csum[win_starts]).astype(np.float64)  # [W]

    counts_csum = np.concatenate(
        (
            np.zeros((n_trials, n_neurons, 1), dtype=np.int64),
            np.cumsum(binned.astype(np.int64), axis=2),
        ),
        axis=2,
    )
    win_counts = counts_csum[:, :, win_ends] - counts_csum[:, :, win_starts]  # [R, N, W]

    if canon_method == "analytic_TrialByTrial":
        p_hat = win_counts.astype(np.float64) / float(win_bins)  # [R, N, W]
        factors = np.where(pat[None, :, None], p_hat, 1.0 - p_hat)
        n_exp = float(win_bins) * np.prod(factors, axis=1).sum(axis=0)  # [W]
    else:
        p_hat_avg = win_counts.sum(axis=0, dtype=np.float64) / float(n_trials * win_bins)  # [N, W]
        factors = np.where(pat[:, None], p_hat_avg, 1.0 - p_hat_avg)
        n_exp = float(n_trials * win_bins) * np.prod(factors, axis=0)  # [W]

    p_values, js = _poisson_upper_tail_and_surprise(n_emp, n_exp)
    significant = p_values < alpha
    ue_mask = _build_ue_mask(coinc_all, win_starts, win_bins, significant)

    win_starts_s = batch.t0 + win_starts.astype(np.float64) * bin_width_s
    win_centers_s = win_starts_s + 0.5 * (win_bins * bin_width_s)
    return UEAResult(
        window_starts_s=win_starts_s,
        window_centers_s=win_centers_s,
        n_emp=n_emp,
        n_exp=n_exp,
        p_values=p_values,
        joint_surprise=js,
        significant_windows=significant,
        ue_mask=ue_mask,
        method=canon_method,
        bin_width_s=bin_width_s,
        window_s=window_s,
        step_s=step_s,
        alpha=alpha,
        n_trials=n_trials,
        n_neurons=n_neurons,
    )


def run_pairwise_uea(
    batch: SpikeBatch,
    *,
    method: UEAMethod = "analytic_trial_by_trial",
    bin_width_s: float = 0.001,
    window_s: float = 0.100,
    step_s: float = 0.005,
    alpha: float = 0.05,
) -> UEAResult:
    """Run pooled pairwise UEA summing ``n_emp`` and ``n_exp`` across all ``i < j`` pairs."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    canon_method = _canonical_method(method)

    binned = _bin_spike_batch(batch, bin_width_s)  # [R, N, B]
    n_trials, n_neurons, n_bins = binned.shape
    win_starts, win_bins = _compute_window_grid(n_bins, bin_width_s, window_s, step_s)
    win_ends = win_starts + win_bins

    k_bin = binned.sum(axis=1, dtype=np.int64)  # [R, B]
    pair_counts = (k_bin * (k_bin - 1)) // 2  # [R, B]
    pair_sum = pair_counts.sum(axis=0, dtype=np.int64)
    pair_csum = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(pair_sum)))
    n_emp = (pair_csum[win_ends] - pair_csum[win_starts]).astype(np.float64)

    counts_csum = np.concatenate(
        (
            np.zeros((n_trials, n_neurons, 1), dtype=np.int64),
            np.cumsum(binned.astype(np.int64), axis=2),
        ),
        axis=2,
    )
    win_counts = counts_csum[:, :, win_ends] - counts_csum[:, :, win_starts]  # [R, N, W]

    if canon_method == "analytic_TrialByTrial":
        p_hat = win_counts.astype(np.float64) / float(win_bins)  # [R, N, W]
        sum_p = p_hat.sum(axis=1)
        sum_p2 = np.sum(p_hat * p_hat, axis=1)
        n_exp = float(win_bins) * 0.5 * np.sum(sum_p * sum_p - sum_p2, axis=0)
    else:
        p_hat_avg = win_counts.sum(axis=0, dtype=np.float64) / float(n_trials * win_bins)  # [N, W]
        sum_p = p_hat_avg.sum(axis=0)
        sum_p2 = np.sum(p_hat_avg * p_hat_avg, axis=0)
        n_exp = float(n_trials * win_bins) * 0.5 * (sum_p * sum_p - sum_p2)

    p_values, js = _poisson_upper_tail_and_surprise(n_emp, n_exp)
    significant = p_values < alpha
    ue_mask = _build_ue_mask(k_bin >= 2, win_starts, win_bins, significant)

    win_starts_s = batch.t0 + win_starts.astype(np.float64) * bin_width_s
    win_centers_s = win_starts_s + 0.5 * (win_bins * bin_width_s)
    return UEAResult(
        window_starts_s=win_starts_s,
        window_centers_s=win_centers_s,
        n_emp=n_emp,
        n_exp=n_exp,
        p_values=p_values,
        joint_surprise=js,
        significant_windows=significant,
        ue_mask=ue_mask,
        method=canon_method,
        bin_width_s=bin_width_s,
        window_s=window_s,
        step_s=step_s,
        alpha=alpha,
        n_trials=n_trials,
        n_neurons=n_neurons,
    )


def run_pairs_uea(
    batch: SpikeBatch,
    pairs: Sequence[tuple[int, int]] | np.ndarray,
    *,
    method: UEAMethod = "analytic_trial_by_trial",
    bin_width_s: float = 0.001,
    window_s: float = 0.100,
    step_s: float = 0.005,
    alpha: float = 0.05,
) -> PairwiseUEABatchResult:
    """Run exact per-pair UEA across many pairs in one vectorized pass."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    canon_method = _canonical_method(method)

    pairs_arr = np.asarray(pairs, dtype=np.int64)
    if pairs_arr.size == 0:
        pairs_arr = pairs_arr.reshape(0, 2)
    elif pairs_arr.ndim != 2 or pairs_arr.shape[1] != 2:
        raise ValueError(f"pairs must have shape [P, 2], got {pairs_arr.shape}")

    binned = _bin_spike_batch(batch, bin_width_s)  # [R, U, B]
    n_trials, n_units, n_bins = binned.shape
    if pairs_arr.shape[0] > 0:
        if int(pairs_arr.min()) < 0 or int(pairs_arr.max()) >= n_units:
            raise ValueError(f"pair indices out of bounds for n_units={n_units}")
        if np.any(pairs_arr[:, 0] == pairs_arr[:, 1]):
            raise ValueError("pairs must contain distinct neuron indices")

    win_starts, win_bins = _compute_window_grid(n_bins, bin_width_s, window_s, step_s)
    win_ends = win_starts + win_bins
    n_win = int(win_starts.shape[0])
    n_pairs = int(pairs_arr.shape[0])

    win_starts_s = batch.t0 + win_starts.astype(np.float64) * bin_width_s
    win_centers_s = win_starts_s + 0.5 * (win_bins * bin_width_s)
    if n_pairs == 0:
        empty_f = np.zeros((0, n_win), dtype=np.float64)
        empty_b = np.zeros((0, n_win), dtype=bool)
        return PairwiseUEABatchResult(
            pairs=pairs_arr,
            window_starts_s=win_starts_s,
            window_centers_s=win_centers_s,
            n_emp=empty_f,
            n_exp=empty_f.copy(),
            p_values=empty_f.copy(),
            joint_surprise=empty_f.copy(),
            significant_windows=empty_b,
            method=canon_method,
            bin_width_s=bin_width_s,
            window_s=window_s,
            step_s=step_s,
            alpha=alpha,
            n_trials=n_trials,
            n_units=n_units,
        )

    ii = pairs_arr[:, 0]
    jj = pairs_arr[:, 1]

    # Exact trial-summed pairwise coincidences per bin via batched [B, U, R] @ [B, R, U].
    # Use float64 when n_trials could exceed exact float32 integer range, float32 otherwise.
    mm_dtype = np.float32 if n_trials < (1 << 20) else np.float64
    x_bur = np.ascontiguousarray(binned.transpose(2, 1, 0), dtype=mm_dtype)  # [B, U, R]
    coinc_buu = np.matmul(x_bur, x_bur.swapaxes(1, 2))  # [B, U, U]
    coinc_bp = np.rint(coinc_buu[:, ii, jj]).astype(np.int64)  # [B, P]
    coinc_csum = np.vstack((np.zeros((1, n_pairs), dtype=np.int64), np.cumsum(coinc_bp, axis=0)))
    n_emp = (coinc_csum[win_ends, :] - coinc_csum[win_starts, :]).T.astype(np.float64)  # [P, W]

    counts_csum = np.concatenate(
        (
            np.zeros((n_trials, n_units, 1), dtype=np.int64),
            np.cumsum(binned.astype(np.int64), axis=2),
        ),
        axis=2,
    )
    win_counts = counts_csum[:, :, win_ends] - counts_csum[:, :, win_starts]  # [R, U, W]

    if canon_method == "analytic_TrialByTrial":
        p_hat_wur = np.ascontiguousarray(
            win_counts.transpose(2, 1, 0), dtype=np.float64
        ) / float(win_bins)  # [W, U, R]
        prod_wuu = np.matmul(p_hat_wur, p_hat_wur.swapaxes(1, 2))  # [W, U, U]
        n_exp = float(win_bins) * prod_wuu[:, ii, jj].T  # [P, W]
    else:
        p_avg_uw = win_counts.sum(axis=0, dtype=np.float64) / float(n_trials * win_bins)  # [U, W]
        n_exp = float(n_trials * win_bins) * (p_avg_uw[ii, :] * p_avg_uw[jj, :])  # [P, W]

    p_values, js = _poisson_upper_tail_and_surprise(n_emp, n_exp)
    significant = p_values < alpha
    return PairwiseUEABatchResult(
        pairs=pairs_arr,
        window_starts_s=win_starts_s,
        window_centers_s=win_centers_s,
        n_emp=n_emp,
        n_exp=n_exp,
        p_values=p_values,
        joint_surprise=js,
        significant_windows=significant,
        method=canon_method,
        bin_width_s=bin_width_s,
        window_s=window_s,
        step_s=step_s,
        alpha=alpha,
        n_trials=n_trials,
        n_units=n_units,
    )


def run_assembly_pairwise_uea(
    batch: SpikeBatch,
    *,
    method: UEAMethod = "analytic_trial_by_trial",
    bin_width_s: float = 0.001,
    window_s: float = 0.100,
    step_s: float = 0.005,
    alpha: float = 0.05,
) -> UEAResult:
    """Run Bonferroni-corrected all-pairs UEA with exact null FWER <= alpha for any N >= 2.

    At ``N == 2`` this reduces identically to ``run_uea``; for ``N > 2`` it avoids both
    order-``N`` ``phi**N`` collapse under MIP and pooled-pair Poisson overdispersion.
    """
    n_neurons = batch.n_neurons
    if n_neurons == 2:
        return run_uea(
            batch,
            method=method,
            bin_width_s=bin_width_s,
            window_s=window_s,
            step_s=step_s,
            alpha=alpha,
        )

    i_idx, j_idx = np.triu_indices(n_neurons, k=1)
    pairs = np.stack((i_idx, j_idx), axis=1)
    n_pairs = int(pairs.shape[0])
    pair_res = run_pairs_uea(
        batch,
        pairs,
        method=method,
        bin_width_s=bin_width_s,
        window_s=window_s,
        step_s=step_s,
        alpha=alpha / float(n_pairs),
    )

    p_bonf = np.minimum(1.0, float(n_pairs) * np.min(pair_res.p_values, axis=0))
    js = np.empty_like(p_bonf)
    zero_mask = p_bonf <= 0.0
    one_mask = p_bonf >= 1.0
    mid = ~(zero_mask | one_mask)
    js[zero_mask] = math.inf
    js[one_mask] = -math.inf
    if np.any(mid):
        js[mid] = np.log10(1.0 - p_bonf[mid]) - np.log10(p_bonf[mid])

    significant = p_bonf < alpha
    binned = _bin_spike_batch(batch, bin_width_s)
    win_starts, win_bins = _compute_window_grid(binned.shape[2], bin_width_s, window_s, step_s)
    k_bin = binned.sum(axis=1, dtype=np.int64)
    ue_mask = _build_ue_mask(k_bin >= 2, win_starts, win_bins, significant)

    return UEAResult(
        window_starts_s=pair_res.window_starts_s,
        window_centers_s=pair_res.window_centers_s,
        n_emp=pair_res.n_emp.sum(axis=0),
        n_exp=pair_res.n_exp.sum(axis=0),
        p_values=p_bonf,
        joint_surprise=js,
        significant_windows=significant,
        ue_mask=ue_mask,
        method=pair_res.method,
        bin_width_s=bin_width_s,
        window_s=window_s,
        step_s=step_s,
        alpha=alpha,
        n_trials=batch.n_trials,
        n_neurons=n_neurons,
    )


def spike_batch_to_neo_spiketrains(batch: SpikeBatch) -> list[list[Any]]:
    """Convert a ``SpikeBatch`` into nested ``neo.SpikeTrain`` lists ``[trial][neuron]``.

    Spikes are placed at discrete bin centers ``t0 + (idx + 0.5) * dt`` so coarse rebinning in
    Elephant avoids boundary rounding jitter.
    """
    import neo
    import quantities as pq

    x_np = batch.x.detach().cpu().numpy()
    t_start = float(batch.t0) * pq.s
    t_stop = float(batch.t0 + batch.n_steps * batch.dt) * pq.s

    spiketrains: list[list[Any]] = []
    for r in range(batch.n_trials):
        trial_trains: list[Any] = []
        for i in range(batch.n_neurons):
            idx = np.flatnonzero(x_np[r, i])
            times_s = batch.t0 + (idx.astype(np.float64) + 0.5) * batch.dt
            trial_trains.append(neo.SpikeTrain(times_s * pq.s, t_start=t_start, t_stop=t_stop))
        spiketrains.append(trial_trains)
    return spiketrains


def run_uea_elephant(
    batch: SpikeBatch,
    *,
    method: UEAMethod = "analytic_trial_by_trial",
    bin_width_s: float = 0.001,
    window_s: float = 0.100,
    step_s: float = 0.005,
    alpha: float = 0.05,
    pattern: Sequence[int] | None = None,
) -> UEAResult:
    """Reference UEA wrapper calling Elephant's ``jointJ_window_analysis``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    canon_method = _canonical_method(method)
    pat = _resolve_pattern(pattern, batch.n_neurons)

    import elephant.unitary_event_analysis as elephant_uea
    import quantities as pq

    # Elephant indexes binned arrays relative to 0 without subtracting t_start.
    zero_batch = (
        batch
        if batch.t0 == 0.0
        else SpikeBatch(x=batch.x, dt=batch.dt, t0=0.0)
    )
    spiketrains = spike_batch_to_neo_spiketrains(zero_batch)
    # Elephant hashes binary pattern b_0..b_{N-1} as sum_i b_i * 2^(N - 1 - i).
    pat_hash = int(sum(int(pat[i]) << (batch.n_neurons - 1 - i) for i in range(batch.n_neurons)))
    raw = elephant_uea.jointJ_window_analysis(
        spiketrains,
        bin_size=(bin_width_s * 1000.0) * pq.ms,
        win_size=(window_s * 1000.0) * pq.ms,
        win_step=(step_s * 1000.0) * pq.ms,
        pattern_hash=[pat_hash],
        method=canon_method,
        binary=True,
    )

    n_emp = np.asarray(raw["n_emp"][:, 0], dtype=np.float64)
    n_exp = np.asarray(raw["n_exp"][:, 0], dtype=np.float64)
    js_elephant = np.asarray(raw["Js"][:, 0], dtype=np.float64)

    binned = _bin_spike_batch(batch, bin_width_s)
    n_bins = binned.shape[2]
    win_starts, win_bins = _compute_window_grid(n_bins, bin_width_s, window_s, step_s)
    if win_starts.shape[0] != n_emp.shape[0]:
        raise RuntimeError(
            f"Window count mismatch between grid ({win_starts.shape[0]}) and Elephant "
            f"({n_emp.shape[0]})"
        )

    p_values, _ = _poisson_upper_tail_and_surprise(n_emp, n_exp)
    significant = p_values < alpha
    coinc_all = (
        np.all(binned, axis=1)
        if bool(np.all(pat))
        else np.all(binned == pat[None, :, None], axis=1)
    )
    ue_mask = _build_ue_mask(coinc_all, win_starts, win_bins, significant)

    win_starts_s = batch.t0 + win_starts.astype(np.float64) * bin_width_s
    win_centers_s = win_starts_s + 0.5 * (win_bins * bin_width_s)
    return UEAResult(
        window_starts_s=win_starts_s,
        window_centers_s=win_centers_s,
        n_emp=n_emp,
        n_exp=n_exp,
        p_values=p_values,
        joint_surprise=js_elephant,
        significant_windows=significant,
        ue_mask=ue_mask,
        method=canon_method,
        bin_width_s=bin_width_s,
        window_s=window_s,
        step_s=step_s,
        alpha=alpha,
        n_trials=batch.n_trials,
        n_neurons=batch.n_neurons,
    )


class UEAObserver:
    """UEA observer supporting multi-trial analysis and vectorized single-trial scoring."""

    causal = False

    def __init__(
        self,
        *,
        method: UEAMethod = "analytic_trial_by_trial",
        bin_width_s: float = 0.001,
        window_s: float = 0.100,
        step_s: float = 0.005,
        alpha: float = 0.05,
        name: str | None = None,
    ) -> None:
        self.method: UEAMethod = method
        self.canon_method = _canonical_method(method)
        self.bin_width_s = float(bin_width_s)
        self.window_s = float(window_s)
        self.step_s = float(step_s)
        self.alpha = float(alpha)
        if name is not None:
            self.name = name
        else:
            short = "tbt" if self.canon_method == "analytic_TrialByTrial" else "tavg"
            self.name = f"UEA({short},{self.bin_width_s * 1000.0:g}ms)"

    def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None:
        return None

    def analyze(self, batch: SpikeBatch) -> UEAResult:
        """Run multi-trial pooled UEA on ``batch``."""
        return run_uea(
            batch,
            method=self.method,
            bin_width_s=self.bin_width_s,
            window_s=self.window_s,
            step_s=self.step_s,
            alpha=self.alpha,
        )

    def score(self, batch: SpikeBatch) -> torch.Tensor:
        """Return per-trial windowed surprise scores of shape ``[trials, T]`` (``float64``)."""
        binned = _bin_spike_batch(batch, self.bin_width_s)  # [R, N, B]
        n_trials, n_neurons, n_bins = binned.shape
        win_starts, win_bins = _compute_window_grid(
            n_bins, self.bin_width_s, self.window_s, self.step_s
        )
        win_ends = win_starts + win_bins

        coinc_all = np.all(binned, axis=1)  # [R, B]
        coinc_csum = np.concatenate(
            (
                np.zeros((n_trials, 1), dtype=np.int64),
                np.cumsum(coinc_all.astype(np.int64), axis=1),
            ),
            axis=1,
        )
        n_emp = (coinc_csum[:, win_ends] - coinc_csum[:, win_starts]).astype(np.float64)  # [R, W]

        counts_csum = np.concatenate(
            (
                np.zeros((n_trials, n_neurons, 1), dtype=np.int64),
                np.cumsum(binned.astype(np.int64), axis=2),
            ),
            axis=2,
        )
        win_counts = counts_csum[:, :, win_ends] - counts_csum[:, :, win_starts]  # [R, N, W]
        p_hat = win_counts.astype(np.float64) / float(win_bins)
        n_exp = float(win_bins) * np.prod(p_hat, axis=1)  # [R, W]

        p_values, _ = _poisson_upper_tail_and_surprise(n_emp, n_exp)
        p_clipped = np.clip(p_values, 1e-300, 1.0 - 1e-15)
        js_finite = np.log10(1.0 - p_clipped) - np.log10(p_clipped)  # [R, W]

        bin_scores = np.full((n_trials, n_bins), -math.inf, dtype=np.float64)
        for w_idx, ws in enumerate(win_starts.tolist()):
            we = ws + win_bins
            bin_scores[:, ws:we] = np.maximum(bin_scores[:, ws:we], js_finite[:, w_idx : w_idx + 1])
        bin_scores = np.where(np.isfinite(bin_scores), bin_scores, -15.0)

        step_times = batch.t0 + (np.arange(batch.n_steps, dtype=np.float64) + 0.5) * batch.dt
        step_bins = np.clip(
            np.floor((step_times - batch.t0) / self.bin_width_s).astype(np.int64),
            0,
            n_bins - 1,
        )
        scores = bin_scores[:, step_bins]
        return torch.from_numpy(np.ascontiguousarray(scores)).to(
            device=batch.x.device, dtype=torch.float64
        )

    def score_output(self, batch: SpikeBatch) -> ObserverOutput:
        return ObserverOutput(
            scores=self.score(batch),
            observer_name=self.name,
            causal=self.causal,
            lag_s=0.0,
        )


__all__ = [
    "PairwiseUEABatchResult",
    "UEAMethod",
    "UEAObserver",
    "UEAResult",
    "run_assembly_pairwise_uea",
    "run_pairs_uea",
    "run_pairwise_uea",
    "run_uea",
    "run_uea_elephant",
    "spike_batch_to_neo_spiketrains",
]
