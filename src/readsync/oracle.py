"""Exact event-based coincidence counting from spike times.

Spike-time lists are derived from dense boolean `SpikeBatch` tensors only at the `oracle.py`
and Elephant boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from readsync.types import SpikeBatch

_BOUNDARY_TOL_S = 1e-12


def spike_batch_to_spike_times(batch: SpikeBatch) -> list[list[np.ndarray]]:
    """Convert a `SpikeBatch` (`[trials, N, T]`) into per-trial, per-neuron spike-time arrays.

    Returns nested lists `spike_times[trial][neuron]` of sorted `float64` NumPy arrays in
    seconds (`t0 + bin_index * dt`).
    """
    x_np = batch.x.detach().cpu().numpy()
    out: list[list[np.ndarray]] = []
    for r in range(batch.n_trials):
        trial_trains: list[np.ndarray] = []
        for i in range(batch.n_neurons):
            idx = np.flatnonzero(x_np[r, i])
            times = batch.t0 + idx.astype(np.float64) * batch.dt
            trial_trains.append(times)
        out.append(trial_trains)
    return out


def count_pairwise_coincidences(
    spikes_a: np.ndarray,
    spikes_b: np.ndarray,
    window_s: float,
    *,
    delay_b_s: float = 0.0,
) -> int:
    """Count exact spike pairs `(t_a, t_b)` with `|t_a - (t_b + delay_b_s)| <= window_s / 2`."""
    if window_s < 0.0:
        raise ValueError(f"window_s must be >= 0, got {window_s}")
    if spikes_a.size == 0 or spikes_b.size == 0:
        return 0

    a_sorted = np.sort(np.asarray(spikes_a, dtype=np.float64))
    b_shifted = np.sort(np.asarray(spikes_b, dtype=np.float64) + float(delay_b_s))
    half_w = 0.5 * window_s + _BOUNDARY_TOL_S

    lo = np.searchsorted(b_shifted, a_sorted - half_w, side="left")
    hi = np.searchsorted(b_shifted, a_sorted + half_w, side="right")
    return int(np.sum(hi - lo))


def count_all_pairwise_coincidences(
    trial_spikes: Sequence[np.ndarray],
    window_s: float,
    *,
    delays_s: Sequence[float] | None = None,
) -> int:
    """Count exact pairwise coincidences across all `i < j` neuron pairs in one trial."""
    n_neurons = len(trial_spikes)
    if delays_s is not None and len(delays_s) != n_neurons:
        raise ValueError(
            f"delays_s length ({len(delays_s)}) must match number of neurons ({n_neurons})"
        )
    total = 0
    for i in range(n_neurons):
        d_i = 0.0 if delays_s is None else float(delays_s[i])
        for j in range(i + 1, n_neurons):
            d_j = 0.0 if delays_s is None else float(delays_s[j])
            total += count_pairwise_coincidences(
                trial_spikes[i],
                trial_spikes[j],
                window_s,
                delay_b_s=d_j - d_i,
            )
    return total


def count_order_n_coincidences(
    trial_spikes: Sequence[np.ndarray],
    span_s: float,
    *,
    delays_s: Sequence[float] | None = None,
) -> int:
    """Count exact N-way tuples `(t_0, ..., t_{N-1})` with `max(t + d) - min(t + d) <= span_s`.

    Uses lexicographic tie-breaking `(t + d, neuron_index)` so simultaneous spikes across
    multiple neurons are counted without duplication.
    """
    if span_s < 0.0:
        raise ValueError(f"span_s must be >= 0, got {span_s}")
    n_neurons = len(trial_spikes)
    if delays_s is not None and len(delays_s) != n_neurons:
        raise ValueError(
            f"delays_s length ({len(delays_s)}) must match number of neurons ({n_neurons})"
        )
    if n_neurons == 0:
        return 0
    if n_neurons == 1:
        return int(len(trial_spikes[0]))

    sorted_trains = [
        np.sort(
            np.asarray(s, dtype=np.float64) + (0.0 if delays_s is None else float(delays_s[i]))
        )
        for i, s in enumerate(trial_spikes)
    ]
    if any(s.size == 0 for s in sorted_trains):
        return 0

    total = 0
    for k in range(n_neurons):
        anchor = sorted_trains[k]
        counts = np.ones(anchor.shape, dtype=np.int64)
        for j in range(n_neurons):
            if j == k:
                continue
            other = sorted_trains[j]
            if j < k:
                lo = np.searchsorted(other, anchor + _BOUNDARY_TOL_S, side="right")
            else:
                lo = np.searchsorted(other, anchor - _BOUNDARY_TOL_S, side="left")
            hi = np.searchsorted(other, anchor + span_s + _BOUNDARY_TOL_S, side="right")
            counts *= np.maximum(0, hi - lo)
            if not np.any(counts):
                break
        total += int(np.sum(counts))
    return total


def count_binned_coincidences(
    batch: SpikeBatch,
    min_neurons: int | None = None,
) -> torch.Tensor:
    """Count bins per trial where at least `min_neurons` (default: all N) fire together."""
    threshold = batch.n_neurons if min_neurons is None else int(min_neurons)
    if threshold < 1 or threshold > batch.n_neurons:
        raise ValueError(
            f"min_neurons must be in [1, {batch.n_neurons}], got {threshold}"
        )
    pop_count = batch.x.sum(dim=1)  # [trials, T]
    return (pop_count >= threshold).sum(dim=1).to(torch.int64)


def count_binned_pairwise_coincidences(batch: SpikeBatch) -> torch.Tensor:
    """Count total within-bin neuron pairs firing together per trial: sum_t C(k_t, 2)."""
    k = batch.x.sum(dim=1, dtype=torch.int64)  # [trials, T]
    return ((k * (k - 1)) // 2).sum(dim=1)


def count_batch_pairwise_coincidences(
    batch: SpikeBatch,
    window_s: float,
    *,
    delays_s: Sequence[float] | None = None,
) -> torch.Tensor:
    """Count exact pairwise coincidences per trial directly from a ``SpikeBatch``."""
    spike_times = spike_batch_to_spike_times(batch)
    counts = [
        count_all_pairwise_coincidences(trial, window_s, delays_s=delays_s)
        for trial in spike_times
    ]
    return torch.tensor(counts, dtype=torch.int64, device=batch.x.device)
