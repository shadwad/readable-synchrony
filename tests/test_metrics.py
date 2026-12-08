"""Tests for detection metrics, FAR calibration, TOST equivalence, and PC1/PC2/PC4 controls."""

from __future__ import annotations

import math

import numpy as np
import pytest

from readsync.generate import generate_batch
from readsync.hmm import O1Observer, O2Observer
from readsync.metrics import (
    binwise_auc,
    bootstrap_ci,
    calibrate_threshold,
    calibrate_threshold_by_bisection,
    compute_gap,
    evaluate_alarms,
    evaluate_scores,
    extract_alarms,
    extract_spike_alarms,
    holm_correction,
    roc_pd_vs_far,
    tost_equivalence,
)
from readsync.seeds import make_rngs
from readsync.types import Condition, GenParams


def test_extract_alarms_crossing_exceedance_and_refractory() -> None:
    dt = 0.001
    scores = np.zeros((2, 200), dtype=np.float64)
    scores[0, 20:90] = 0.8
    scores[0, 68] = 0.2
    scores[0, 69] = 0.8
    scores[0, 110:120] = 0.7

    scores[1, 0:5] = 0.6
    scores[1, 49] = 0.6
    scores[1, 50] = 0.6
    scores[1, 51] = 0.2
    scores[1, 52] = 0.6

    alarms = extract_alarms(scores, threshold=0.5, dt=dt, refractory_s=0.050, alarm_mode="crossing")
    assert np.array_equal(np.flatnonzero(alarms[0]), np.array([20, 110]))
    assert np.array_equal(np.flatnonzero(alarms[1]), np.array([0, 52]))

    alarms_no_init = extract_alarms(
        scores, threshold=0.5, dt=dt, refractory_s=0.050, include_initial=False
    )
    assert np.array_equal(np.flatnonzero(alarms_no_init[1]), np.array([49]))

    # Exceedance mode re-triggers every refractory_s while score stays above threshold.
    exc = extract_alarms(scores, threshold=0.5, dt=dt, refractory_s=0.050, alarm_mode="exceedance")
    assert np.array_equal(np.flatnonzero(exc[0]), np.array([20, 70, 120])[:2])  # 20, 70 (110<120)
    assert np.array_equal(np.flatnonzero(exc[1]), np.array([0, 50]))

    spikes = np.zeros((1, 120), dtype=bool)
    spikes[0, [10, 30, 59, 60, 115]] = True
    sp_alarms = extract_spike_alarms(spikes, dt=dt, refractory_s=0.050)
    assert np.array_equal(np.flatnonzero(sp_alarms[0]), np.array([10, 60, 115]))

    # NaN scores are rejected cleanly.
    bad = scores.copy()
    bad[0, 5] = math.nan
    with pytest.raises(ValueError, match="NaN"):
        extract_alarms(bad, threshold=0.5, dt=dt)


def test_evaluate_alarms_hand_constructed_boundaries_and_initial_episode() -> None:
    dt = 0.001
    truth_s = np.zeros((2, 500), dtype=bool)
    alarms = np.zeros((2, 500), dtype=bool)

    truth_s[0, 100:300] = True
    truth_s[0, 400:420] = True
    alarms[0, [90, 250, 389]] = True

    truth_s[1, 200:240] = True
    alarms[1, [230, 260, 301]] = True

    res = evaluate_alarms(
        alarms,
        truth_s,
        dt=dt,
        latency_budget_s=0.100,
        pre_window_s=0.010,
    )
    assert res.n_episodes == 3
    assert res.n_hits == 2
    assert math.isclose(res.p_d, 2.0 / 3.0, rel_tol=1e-12)
    assert res.n_false_alarms == 2

    expected_non_ep_bins = 180 + 389
    expected_non_ep_s = expected_non_ep_bins * dt
    assert math.isclose(res.non_episode_time_s, expected_non_ep_s, rel_tol=1e-12)
    assert math.isclose(res.far_hz, 2.0 / expected_non_ep_s, rel_tol=1e-12)
    np.testing.assert_allclose(res.latencies_s, np.array([-0.010, 0.030]), atol=1e-12)
    assert math.isclose(res.median_latency_s, 0.010, abs_tol=1e-12)

    # Left-censored episode active at t=0 can be excluded from hits while still excluded from FA.
    truth_init = np.zeros((1, 200), dtype=bool)
    truth_init[0, 0:40] = True
    truth_init[0, 120:160] = True
    al_init = np.zeros((1, 200), dtype=bool)
    al_init[0, [10, 130]] = True
    res_excl = evaluate_alarms(
        al_init, truth_init, dt=dt, latency_budget_s=0.050, include_initial_episode=False
    )
    assert res_excl.n_episodes == 1
    assert res_excl.n_hits == 1
    assert res_excl.n_false_alarms == 0


def test_calibrate_threshold_continuous_infinities_and_bisection() -> None:
    dt = 0.001
    rng = make_rngs("dev", "cal_synth", 9).numpy_rng
    scores = rng.random((10, 10_000))
    cal = calibrate_threshold(scores, dt=dt, target_far_hz=0.2, refractory_s=0.050)
    assert cal.achieved_far_hz <= 0.2 + 1e-12
    assert cal.achieved_far_hz >= 0.17
    assert math.isclose(cal.non_episode_time_s, 100.0, rel_tol=1e-12)

    cal0 = calibrate_threshold(scores, dt=dt, target_far_hz=0.0, refractory_s=0.050)
    assert cal0.n_false_alarms == 0
    assert cal0.achieved_far_hz == 0.0

    # Multi-item pooled calibration matches concatenated calibration.
    cal_pool = calibrate_threshold(
        [(scores[:5], None), (scores[5:], None)],
        dt=dt,
        target_far_hz=0.2,
        refractory_s=0.050,
    )
    assert math.isclose(cal_pool.threshold, cal.threshold, rel_tol=1e-12)

    # Handles -inf log-odds values gracefully.
    scores_inf = scores.copy()
    scores_inf[:, :1000] = -math.inf
    cal_inf = calibrate_threshold(scores_inf, dt=dt, target_far_hz=0.2, refractory_s=0.050)
    assert math.isfinite(cal_inf.threshold)
    assert cal_inf.achieved_far_hz <= 0.2 + 1e-12

    # Bisection calibration on a stochastic spiking threshold function hits target FAR.
    u_noise = rng.random((10, 10_000))

    def spike_fn(theta: float) -> list[np.ndarray]:
        p_fire = 1.0 - np.exp(-20.0 * dt * np.exp(np.clip(scores - theta, -30.0, 10.0)))
        return [u_noise < p_fire]

    cal_sp = calibrate_threshold_by_bisection(
        spike_fn, [None], dt=dt, target_far_hz=0.2, low=-5.0, high=10.0, refractory_s=0.050
    )
    assert cal_sp.achieved_far_hz <= 0.2 + 1e-12
    assert cal_sp.achieved_far_hz >= 0.15


def test_pc2_null_far_calibration_for_o2() -> None:
    o2_model_params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    null_params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=0.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    null_cond = Condition(
        name="pc2_null_o2",
        regime="ongoing",
        gen_params=null_params,
        duration_s=30.0,
        n_trials=1,
        onset_rate_hz=0.0,
    )
    o2 = O2Observer(o2_model_params, onset_rate_hz=0.5)

    cal_items = []
    for seed in range(1000, 1015):
        batch, truth = generate_batch(
            null_cond, make_rngs("dev", null_cond.condition_hash(), seed, stream="calibration")
        )
        cal_items.append((o2.score(batch), truth))

    target_far_hz = 0.1
    cal = calibrate_threshold(
        cal_items,
        dt=null_params.dt,
        target_far_hz=target_far_hz,
        refractory_s=0.050,
    )
    assert abs(cal.achieved_far_hz - target_far_hz) < 0.02

    eval_fars = []
    for seed in range(0, 20):
        batch, truth = generate_batch(
            null_cond, make_rngs("dev", null_cond.condition_hash(), seed, stream="eval")
        )
        m = evaluate_scores(
            o2.score(batch),
            truth,
            cal.threshold,
            dt=null_params.dt,
            refractory_s=0.050,
        )
        assert math.isnan(m.p_d)
        eval_fars.append(m.far_hz)

    ci = bootstrap_ci(
        eval_fars,
        confidence=0.95,
        n_resamples=2000,
        rng=make_rngs("dev", "pc2_ci", 1).numpy_rng,
    )
    assert ci.ci_low <= target_far_hz <= ci.ci_high


def test_pc1_strong_signal_o1_and_o2_reach_high_pd() -> None:
    # Strong-signal positive control: nu * L* = 5.0 and tau_s = 1.0 s keep the
    # competing-risk event-arrival ceiling above 0.95.
    sig_params = GenParams(
        n_neurons=10,
        phi=1.0,
        nu=25.0,
        lambda_bar=35.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=1.0,
        dt=0.001,
    )
    sig_cond = Condition(
        name="pc1_sig",
        regime="ongoing",
        gen_params=sig_params,
        duration_s=10.0,
        n_trials=10,
        onset_rate_hz=0.5,
    )

    o2 = O2Observer.from_condition(sig_cond)
    o1 = O1Observer.from_condition(sig_cond)
    cal_items_o2 = []
    cal_items_o1 = []
    for seed in range(1000, 1005):
        cb, ct = generate_batch(
            sig_cond, make_rngs("dev", sig_cond.condition_hash(), seed, stream="calibration")
        )
        cal_items_o2.append((o2.score(cb), ct))
        cal_items_o1.append((o1.score(cb), ct))

    cal_o2 = calibrate_threshold(
        cal_items_o2, dt=sig_params.dt, target_far_hz=0.1, refractory_s=0.050
    )
    cal_o1 = calibrate_threshold(
        cal_items_o1,
        dt=sig_params.dt,
        target_far_hz=0.1,
        refractory_s=0.050,
        alarm_mode="exceedance",
    )

    ev_batch, ev_truth = generate_batch(
        sig_cond, make_rngs("dev", sig_cond.condition_hash(), 7, stream="eval")
    )
    sc_o2 = o2.score(ev_batch)
    sc_o1 = o1.score(ev_batch)
    metrics_o2 = evaluate_scores(
        sc_o2,
        ev_truth,
        cal_o2.threshold,
        dt=sig_params.dt,
        refractory_s=0.050,
        latency_budget_s=0.200,
        pre_window_s=0.010,
        include_initial_episode=False,
    )
    metrics_o1 = evaluate_scores(
        sc_o1,
        ev_truth,
        cal_o1.threshold,
        dt=sig_params.dt,
        refractory_s=0.050,
        latency_budget_s=0.200,
        pre_window_s=0.010,
        alarm_mode="exceedance",
        include_initial_episode=False,
    )
    assert metrics_o2.p_d >= 0.90
    assert metrics_o1.p_d >= 0.90
    auc_o2 = binwise_auc(sc_o2, ev_truth)
    auc_o1 = binwise_auc(sc_o1, ev_truth)
    assert auc_o2 > 0.95
    assert auc_o1 >= auc_o2

    thresholds, fars, pds = roc_pd_vs_far(
        sc_o2, ev_truth, dt=sig_params.dt, latency_budget_s=0.200, n_thresholds=15
    )
    assert thresholds.size >= 2
    assert fars[-1] == 0.0
    assert pds[-1] == 0.0
    assert float(np.nanmax(pds)) >= 0.90


@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_binwise_auc_tost_consistency_gap_and_holm(method: str) -> None:
    scores = np.array([[0.1, 0.4, 0.4, 0.8, 0.9, 0.2]], dtype=np.float64)
    truth_s = np.array([[False, True, False, True, True, False]], dtype=bool)
    pos = scores[0, truth_s[0]]
    neg = scores[0, ~truth_s[0]]
    brute_auc = float(
        np.mean((pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]))
    )
    assert math.isclose(binwise_auc(scores, truth_s), brute_auc, rel_tol=1e-12)

    rng = make_rngs("dev", f"tost_{method}", 3).numpy_rng
    diff_neg = np.full(25, 0.005) + rng.normal(0.0, 0.005, size=25)
    res_neg = tost_equivalence(diff_neg, sesoi=0.05, method=method, rng=rng)  # type: ignore[arg-type]
    assert res_neg.outcome == "negligible"
    assert res_neg.p_tost < 0.05

    diff_sub = np.full(25, 0.15) + rng.normal(0.0, 0.02, size=25)
    res_sub = tost_equivalence(diff_sub, sesoi=0.05, method=method, rng=rng)  # type: ignore[arg-type]
    assert res_sub.outcome == "substantial"
    assert res_sub.p_tost > 0.5

    diff_inc = np.full(10, 0.05) + rng.normal(0.0, 0.03, size=10)
    res_inc = tost_equivalence(diff_inc, sesoi=0.05, method=method, rng=rng)  # type: ignore[arg-type]
    assert res_inc.outcome == "inconclusive"
    assert res_inc.p_tost >= 0.05

    gap = compute_gap(
        np.full(25, 0.65) + rng.normal(0.0, 0.01, size=25),
        np.full(25, 0.50) + rng.normal(0.0, 0.01, size=25),
        sesoi=0.05,
        method=method,  # type: ignore[arg-type]
        rng=rng,
    )
    assert gap.tost.outcome == "substantial"
    assert gap.ci95.ci_low > 0.10

    p_adj = holm_correction([0.01, 0.04, 0.03, 0.50])
    np.testing.assert_allclose(p_adj, np.array([0.04, 0.09, 0.09, 0.50]), atol=1e-12)
