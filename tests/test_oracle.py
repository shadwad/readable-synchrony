"""Exact brute-force and consistency tests for the spike-time coincidence oracle."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np
import pytest
import torch

from readsync.generate import generate_batch
from readsync.oracle import (
    count_all_pairwise_coincidences,
    count_batch_pairwise_coincidences,
    count_binned_coincidences,
    count_binned_pairwise_coincidences,
    count_order_n_coincidences,
    count_pairwise_coincidences,
    spike_batch_to_spike_times,
)
from readsync.seeds import make_rngs
from readsync.theory import chance_pairwise_window_rate_hz
from readsync.types import Condition, GenParams, SpikeBatch


def _brute_force_pairwise(
    a: np.ndarray, b: np.ndarray, window_s: float, delay_b_s: float = 0.0
) -> int:
    half_w = 0.5 * window_s + 1e-12
    count = 0
    for ta in a:
        for tb in b:
            if abs(float(ta) - (float(tb) + delay_b_s)) <= half_w:
                count += 1
    return count


def _brute_force_order_n(
    trains: Sequence[np.ndarray],
    span_s: float,
    delays_s: Sequence[float] | None = None,
) -> int:
    tol = 1e-12
    shifted = [
        np.asarray(tr, dtype=np.float64) + (0.0 if delays_s is None else float(delays_s[i]))
        for i, tr in enumerate(trains)
    ]
    count = 0
    for tup in product(*shifted):
        if max(tup) - min(tup) <= span_s + tol:
            count += 1
    return count


def test_pairwise_oracle_matches_brute_force_and_edge_cases() -> None:
    rng = np.random.default_rng(123)
    for _ in range(25):
        a = np.sort(rng.uniform(0.0, 0.2, size=int(rng.integers(0, 15))))
        b = np.sort(rng.uniform(0.0, 0.2, size=int(rng.integers(0, 15))))
        window_s = float(rng.choice([0.0, 0.002, 0.01, 0.025]))
        delay_b = float(rng.choice([-0.01, 0.0, 0.007]))

        got = count_pairwise_coincidences(a, b, window_s, delay_b_s=delay_b)
        expected = _brute_force_pairwise(a, b, window_s, delay_b_s=delay_b)
        assert got == expected

    a_ties = np.array([0.003, 0.001, 0.003, 0.010])
    b_ties = np.array([0.003, 0.005, 0.001])
    assert count_pairwise_coincidences(a_ties, b_ties, 0.0) == 3
    assert count_pairwise_coincidences(a_ties, b_ties, 0.004) == _brute_force_pairwise(
        a_ties, b_ties, 0.004
    )
    assert count_pairwise_coincidences(np.array([]), b_ties, 0.005) == 0


@pytest.mark.parametrize("n_neurons", [2, 3, 4])
def test_order_n_oracle_matches_brute_force_with_ties_and_delays(n_neurons: int) -> None:
    rng = np.random.default_rng(456 + n_neurons)
    grid = np.arange(0, 25) * 0.001
    for _ in range(20):
        trains = [
            rng.choice(grid, size=int(rng.integers(0, 8)), replace=True)
            for _ in range(n_neurons)
        ]
        span_s = float(rng.choice([0.0, 0.001, 0.003, 0.006]))
        delays = [float(i) * 0.002 for i in range(n_neurons)]
        assert count_order_n_coincidences(trains, span_s) == _brute_force_order_n(trains, span_s)
        assert count_order_n_coincidences(trains, span_s, delays_s=delays) == _brute_force_order_n(
            trains, span_s, delays_s=delays
        )


def test_order_2_equals_pairwise_and_binned_consistency() -> None:
    params = GenParams(
        n_neurons=4,
        phi=0.75,
        nu=10.0,
        lambda_bar=25.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="oracle_consistency",
        regime="ongoing",
        gen_params=params,
        duration_s=1.0,
        n_trials=5,
        onset_rate_hz=2.0,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 77))
    spike_times = spike_batch_to_spike_times(batch)

    binned_pair = count_binned_pairwise_coincidences(batch)
    binned_all_n = count_binned_coincidences(batch)

    for r in range(batch.n_trials):
        assert count_all_pairwise_coincidences(spike_times[r], window_s=0.0) == int(
            binned_pair[r].item()
        )
        assert count_order_n_coincidences(spike_times[r], span_s=0.0) == int(
            binned_all_n[r].item()
        )
        assert count_order_n_coincidences(
            spike_times[r][:2], span_s=0.003
        ) == count_pairwise_coincidences(spike_times[r][0], spike_times[r][1], window_s=0.006)


def test_spike_batch_to_spike_times_preserves_t0_and_dt() -> None:
    x = torch.zeros((1, 2, 5), dtype=torch.bool)
    x[0, 0, [1, 4]] = True
    x[0, 1, [0, 4]] = True
    batch = SpikeBatch(x=x, dt=0.002, t0=1.0)
    times = spike_batch_to_spike_times(batch)
    np.testing.assert_allclose(times[0][0], [1.002, 1.008])
    np.testing.assert_allclose(times[0][1], [1.000, 1.008])


def test_oracle_window_coincidences_match_t1_discrete_exact() -> None:
    params = GenParams(
        n_neurons=3,
        phi=1.0,
        nu=0.0,
        lambda_bar=25.0,
        cv_g=0.5,
        tau_g=0.05,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="oracle_t1_win",
        regime="ongoing",
        gen_params=params,
        duration_s=10.0,
        n_trials=30,
        onset_rate_hz=0.0,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 88))
    spike_times = spike_batch_to_spike_times(batch)

    window_s = 0.004
    total_counts = sum(
        count_all_pairwise_coincidences(trial, window_s=window_s) for trial in spike_times
    )
    batch_counts = int(count_batch_pairwise_coincidences(batch, window_s=window_s).sum().item())
    assert batch_counts == total_counts
    emp_rate_hz = total_counts / (cond.n_trials * cond.duration_s)
    pred_rate_hz = chance_pairwise_window_rate_hz(params, window_s=window_s, discrete_exact=True)
    assert abs(emp_rate_hz - pred_rate_hz) < 0.8
