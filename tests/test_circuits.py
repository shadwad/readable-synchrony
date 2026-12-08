"""Verification tests for T2-T7 theory, SRM primitives, and C-S/C-G/C-SG circuits."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from readsync.circuits import (
    CGCircuit,
    CSCircuit,
    CSGCircuit,
    build_stagger_delays,
)
from readsync.generate import generate_batch, generate_from_params
from readsync.hmm import HMMParams, O2Observer, O2StarObserver, compute_emission_log_probs
from readsync.metrics import (
    binwise_auc,
    calibrate_threshold,
    evaluate_alarms,
    evaluate_scores,
    extract_alarms,
    extract_spike_alarms,
)
from readsync.oracle import (
    count_all_pairwise_coincidences,
    count_order_n_coincidences,
    spike_batch_to_spike_times,
)
from readsync.seeds import make_rngs
from readsync.srm import (
    apply_causal_delays,
    bounded_leaky_integrator,
    causal_exponential_filter,
    escape_probability,
)
from readsync.theory import (
    delay_line_grouped_contamination,
    delay_line_jitter_contamination,
    delay_line_nway_bias_rate_hz,
    delay_line_operating_window,
    delay_line_pair_bias_hz,
    delay_line_pair_null_rate_hz,
    delay_line_stagger_moment,
    discretization_clipping_error,
    episode_readability_pd,
    gain_moment,
    llr_threshold_k_star,
    log_odds_bounds,
    log_odds_prior_map,
    lorden_far_upper_bound_hz,
    lorden_threshold_for_far,
    per_step_llr_exact,
    per_step_llr_softplus,
    readability_boundary_n_star,
    scalar_log_odds_filter,
    single_event_readability_pd,
    single_event_threshold_m_star,
)
from readsync.types import Condition, GenParams, Observer, ObserverOutput, SpikeBatch


def test_t2_delay_line_bias_and_general_n_moment_match_simulation() -> None:
    params_n2 = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=0.0,
        lambda_bar=30.0,
        cv_g=0.6,
        tau_g=0.05,
        tau_s=0.3,
        dt=0.001,
    )
    assert math.isclose(
        delay_line_stagger_moment(params_n2, [0.0, 0.0]),
        gain_moment(params_n2, 2),
        rel_tol=1e-12,
    )

    cond2 = Condition(
        name="t2_pair_bias",
        regime="ongoing",
        gen_params=params_n2,
        duration_s=15.0,
        n_trials=30,
        onset_rate_hz=0.0,
    )
    batch2, _ = generate_batch(cond2, make_rngs("dev", cond2.condition_hash(), 5))
    spike_times = spike_batch_to_spike_times(batch2)
    window_s = 0.004
    total_s = cond2.n_trials * cond2.duration_s

    for delta_s in (0.005, 0.025, 0.100):
        pred_null = delay_line_pair_null_rate_hz(
            params_n2, window_s, delta_s, discrete_exact=True
        )
        pred_bias = delay_line_pair_bias_hz(
            params_n2, window_s, delta_s, discrete_exact=True
        )
        assert pred_bias <= 0.0
        total_coinc = sum(
            count_all_pairwise_coincidences(tr, window_s, delays_s=[0.0, delta_s])
            for tr in spike_times
        )
        emp_rate = total_coinc / total_s
        se = math.sqrt(pred_null / total_s) * 2.5
        assert abs(emp_rate - pred_null) < max(0.25, 4.0 * se)

    # General N=3 staggered moment verified via both binned alignment and spike-time oracle.
    params_n3 = GenParams(
        n_neurons=3,
        phi=1.0,
        nu=0.0,
        lambda_bar=45.0,
        cv_g=0.6,
        tau_g=0.03,
        tau_s=0.3,
        dt=0.001,
    )
    delays_3 = [0.0, 0.015, 0.045]
    cond3 = Condition(
        name="t2_n3_stagger",
        regime="ongoing",
        gen_params=params_n3,
        duration_s=20.0,
        n_trials=40,
        onset_rate_hz=0.0,
    )
    b3, _ = generate_batch(cond3, make_rngs("dev", cond3.condition_hash(), 6))
    st3 = spike_batch_to_spike_times(b3)
    oracle_cnt = sum(count_order_n_coincidences(tr, 0.0, delays_s=delays_3) for tr in st3)
    max_d = max(round(d / params_n3.dt) for d in delays_3)
    emp_nway_hz = oracle_cnt / (cond3.n_trials * (b3.n_steps - max_d) * params_n3.dt)
    prod_p = math.prod(r * params_n3.dt for r in params_n3.lambda_bar_tuple)
    pred_nway_hz = (delay_line_stagger_moment(params_n3, delays_3) * prod_p) / params_n3.dt
    assert abs(emp_nway_hz - pred_nway_hz) < 0.03
    assert delay_line_nway_bias_rate_hz(params_n3, delays_3) < 0.0


def test_t2_jitter_contamination_and_operating_window() -> None:
    params = GenParams(
        n_neurons=4,
        phi=1.0,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    window_s = 0.004
    jitter_sigma_s = 0.003
    delta_min, tau_g = delay_line_operating_window(params, window_s, jitter_sigma_s)
    assert math.isclose(delta_min, window_s + 3.0 * math.sqrt(2.0) * jitter_sigma_s, rel_tol=1e-12)
    assert math.isclose(tau_g, 0.1, rel_tol=1e-12)

    rng = make_rngs("dev", "t2_contam", 14).numpy_rng
    pure_params = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=2.0,
        lambda_bar=0.5,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=10.0,
        dt=0.0005,
        rate_compensation=False,
    )
    b_sig, t_sig = generate_from_params(
        pure_params,
        n_trials=60,
        n_steps=20_000,
        rng=rng,
        p_s0=1.0,
        a_t=1.0,
        jitter_sigma_s=jitter_sigma_s,
    )
    null_params = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=0.0,
        lambda_bar=0.5,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=10.0,
        dt=0.0005,
        rate_compensation=False,
    )
    b_null, _ = generate_from_params(
        null_params, n_trials=60, n_steps=20_000, rng=rng, p_s0=1.0, a_t=1.0
    )

    st_sig = spike_batch_to_spike_times(b_sig)
    st_null = spike_batch_to_spike_times(b_null)
    w_eff = (2 * math.floor(0.5 * window_s / pure_params.dt + 1e-9) + 1) * pure_params.dt
    n_events = int(t_sig.event_mask.sum().item())
    for delta_s in (0.0, 0.003, 0.006, 0.015):
        shift_excess = sum(
            count_all_pairwise_coincidences(t, window_s, delays_s=[0.0, delta_s]) for t in st_sig
        ) - sum(
            count_all_pairwise_coincidences(t, window_s, delays_s=[0.0, delta_s]) for t in st_null
        )
        emp_contam = shift_excess / n_events
        pred_contam = delay_line_jitter_contamination(w_eff, delta_s, jitter_sigma_s)
        assert abs(emp_contam - pred_contam) < 0.04

    grp = delay_line_grouped_contamination(window_s, 0.010, jitter_sigma_s, [0, 0, 1, 1])
    full = delay_line_grouped_contamination(window_s, 0.010, jitter_sigma_s, [0, 1, 2, 3])
    assert grp > full


@pytest.mark.parametrize("rate_compensation", [True, False])
@pytest.mark.parametrize("phi", [0.6, 1.0])
def test_t3_per_step_llr_matches_hmm_emissions_and_softplus_regime(
    rate_compensation: bool,
    phi: float,
) -> None:
    params = GenParams(
        n_neurons=6,
        phi=phi,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
        rate_compensation=rate_compensation,
    )
    hmm_p = HMMParams.from_gen_params(params, onset_rate_hz=0.5)
    x = torch.zeros((1, 6, 7), dtype=torch.bool)
    for k in range(7):
        x[0, :k, k] = True
    log_emiss = compute_emission_log_probs(x, hmm_p)

    for z in range(2):
        p_z = float(hmm_p.p_bg[z, 0].item())
        llr_hmm = (log_emiss[0, z, 1, :] - log_emiss[0, z, 0, :]).numpy()
        llr_t3 = per_step_llr_exact(
            np.arange(7),
            p_z,
            params.nu * params.dt,
            phi,
            params.n_neurons,
            rate_compensation=rate_compensation,
        )
        np.testing.assert_allclose(llr_t3, llr_hmm, atol=1e-12, rtol=1e-12)

    # Inside the softplus regime of validity (q*phi << p, q << 1, 0 < phi < 1),
    # softplus matches exact LLR for both compensated and uncompensated models.
    if phi < 1.0:
        ks = np.arange(7)
        p_small_comp = 0.02
        q_small = 0.001  # q*phi / p = 0.03 << 1
        exact = per_step_llr_exact(
            ks, p_small_comp, q_small, phi, 6, rate_compensation=rate_compensation
        )
        approx = per_step_llr_softplus(
            ks, p_small_comp, q_small, phi, 6, include_negative_drift=True
        )
        if not rate_compensation:
            np.testing.assert_allclose(approx, exact, atol=1e-12, rtol=1e-12)
        else:
            k_star = float(llr_threshold_k_star(p_small_comp, q_small, phi, 6))
            above = ks >= math.ceil(k_star)
            np.testing.assert_allclose(approx[above], exact[above], atol=0.12)


def test_t4_scalar_recursion_matches_o2_star_exactly() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=8.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.25,
        dt=0.001,
    )
    cond = Condition(
        name="t4_vs_o2star",
        regime="ongoing",
        gen_params=params,
        duration_s=2.0,
        n_trials=3,
        onset_rate_hz=0.8,
    )
    batch, truth = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 19))
    o2_star = O2StarObserver.from_condition(cond, score_type="log_odds")
    lo_o2star = o2_star.score(batch, truth=truth).numpy()

    hmm_p = HMMParams.from_condition(cond)
    log_emiss = compute_emission_log_probs(batch.x, hmm_p)
    z_idx = truth.Z.long().view(3, 1, 1, 2000).expand(3, 1, 2, 2000)
    log_e_z = log_emiss.gather(dim=1, index=z_idx).squeeze(1)
    llr = (log_e_z[:, 1, :] - log_e_z[:, 0, :]).numpy()

    a = float(hmm_p.a_t.item())
    b = float(hmm_p.b.item())
    lam0 = math.log(float(hmm_p.pi_s[1].item() / hmm_p.pi_s[0].item()))
    lo_scalar = scalar_log_odds_filter(llr, a, b, lam0)

    np.testing.assert_allclose(lo_scalar, lo_o2star, atol=1e-11, rtol=1e-11)

    floor, ceil = log_odds_bounds(a, b)
    assert math.isclose(float(log_odds_prior_map(-50.0, a, b)), floor, rel_tol=1e-12)
    assert math.isclose(float(log_odds_prior_map(50.0, a, b)), ceil, rel_tol=1e-12)
    stat_lo = math.log(a / b)
    assert math.isclose(float(log_odds_prior_map(stat_lo, a, b)), stat_lo, rel_tol=1e-12)


def test_t5_lorden_cusum_bound_controls_null_far() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    null_params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=0.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="t5_lorden",
        regime="ongoing",
        gen_params=null_params,
        duration_s=20.0,
        n_trials=10,
        onset_rate_hz=0.0,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 23))

    p0 = 20.0 * params.dt
    q = params.nu * params.dt
    k_t = batch.x.sum(dim=1).numpy()
    llr = per_step_llr_exact(k_t, p0, q, params.phi, params.n_neurons, rate_compensation=True)

    w = np.zeros_like(llr)
    for t in range(llr.shape[1]):
        prev = 0.0 if t == 0 else w[:, t - 1]
        w[:, t] = np.maximum(0.0, prev + llr[:, t])

    target_far_hz = 1.0
    h = lorden_threshold_for_far(target_far_hz, params.dt)
    assert math.isclose(lorden_far_upper_bound_hz(h, params.dt), target_far_hz, rel_tol=1e-12)

    alarms = extract_alarms(w, h, dt=params.dt, refractory_s=0.050)
    emp_far = float(alarms.sum()) / (cond.n_trials * cond.duration_s)
    assert emp_far <= lorden_far_upper_bound_hz(h, params.dt)


def test_t6_discretization_error_and_t7_readability_boundary() -> None:
    # T6: clipping error scales linearly with dt.
    errs = [
        discretization_clipping_error(
            GenParams(
                n_neurons=5,
                phi=0.6,
                nu=3.0,
                lambda_bar=20.0,
                cv_g=0.5,
                tau_g=0.1,
                tau_s=0.3,
                dt=dt,
            )
        )
        for dt in (0.001, 0.0005, 0.00025)
    ]
    assert errs[0] < 0.025
    assert errs[0] > errs[1] > errs[2] > 0.0
    assert math.isclose(errs[0] / errs[1], 2.0, rel_tol=0.05)

    # T7: single-event threshold and readability boundary properties.
    m_pair = single_event_threshold_m_star(2, 20.0, 0.001, 0.1, cv_g=0.0)
    assert m_pair is None  # N=2 at 20 Hz has 0.4 Hz > 0.1 Hz chance coincidences
    assert single_event_readability_pd(2, 1.0, 20.0, 0.001, 0.1) == 0.0

    m_asm = single_event_threshold_m_star(10, 20.0, 0.001, 0.1, cv_g=0.0)
    assert m_asm == 4
    pd_asm = single_event_readability_pd(10, 0.6, 20.0, 0.001, 0.1, pure_participation_bound=True)
    assert pd_asm > 0.90

    n_star_low_phi = readability_boundary_n_star(0.3, 20.0, 0.001, 0.1, cv_g=0.0)
    n_star_mid_phi = readability_boundary_n_star(0.6, 20.0, 0.001, 0.1, cv_g=0.0)
    n_star_hi_phi = readability_boundary_n_star(1.0, 20.0, 0.001, 0.1, cv_g=0.0)
    n_star_comod = readability_boundary_n_star(0.6, 20.0, 0.001, 0.1, cv_g=0.5)
    assert n_star_low_phi is not None and n_star_mid_phi is not None and n_star_hi_phi is not None
    assert n_star_comod is not None
    assert n_star_low_phi > n_star_mid_phi >= n_star_hi_phi
    assert n_star_comod >= n_star_mid_phi

    # T7 competing-risk episode bound tracks empirical O2 single-trial P_D closely.
    p = GenParams(
        n_neurons=10,
        phi=0.6,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="t7_vs_o2",
        regime="ongoing",
        gen_params=p,
        duration_s=30.0,
        n_trials=4,
        onset_rate_hz=0.5,
    )
    o2 = O2Observer.from_condition(cond)
    b_cal, t_cal = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 1001))
    b_ev, t_ev = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 2))
    cal = calibrate_threshold(o2.score(b_cal), t_cal, dt=p.dt, target_far_hz=0.1)
    m_ev = evaluate_scores(
        o2.score(b_ev),
        t_ev,
        cal.threshold,
        dt=p.dt,
        latency_budget_s=0.100,
        include_initial_episode=False,
    )
    t7_ep = episode_readability_pd(p, target_far_hz=0.1, latency_budget_s=0.100)
    assert abs(m_ev.p_d - t7_ep) < 0.15


def test_srm_primitives_clamped_scan_and_delay_line_null_unbiased() -> None:
    x = torch.zeros((2, 3, 200), dtype=torch.float64)
    x[0, :, 10] = 1.0
    x[1, 0, 20] = 1.0

    y_cpu = causal_exponential_filter(x, tau_s=0.002, dt=0.001)
    x_grad = x.clone().requires_grad_(True)
    y_grad = causal_exponential_filter(x_grad, tau_s=0.002, dt=0.001)
    torch.testing.assert_close(y_grad, y_cpu, atol=1e-8, rtol=1e-8)

    delayed = apply_causal_delays(x, [0, 3, 7])
    assert torch.equal(delayed[0, 1, 13], x[0, 1, 10])
    assert torch.equal(delayed[0, 2, 17], x[0, 2, 10])
    assert float(delayed[0, 2, :17].sum().item()) == 0.0
    with pytest.raises(ValueError, match=">= 0"):
        apply_causal_delays(x, [0, -1, 2])

    p_esc = escape_probability(torch.tensor([-5.0, 0.0, 5.0]), 0.0, 1.0, 0.001, rho0_hz=100.0)
    assert bool((p_esc[0] < p_esc[1] < p_esc[2]).item())

    # Verify exact clamped-affine block scan against sequential loop across block boundaries.
    rng = make_rngs("dev", "scan_check", 7).numpy_rng
    for n_steps in (1, 64, 65, 200):
        drive = torch.from_numpy(rng.normal(0.0, 1.2, size=(3, n_steps)))
        u_scan, _ = bounded_leaky_integrator(
            drive,
            tau_s=0.1,
            dt=0.001,
            u_floor=-3.0,
            u_ceil=2.5,
            u_rest=-1.0,
            spiking=False,
        )
        alpha = math.exp(-0.001 / 0.1)
        u_seq = torch.empty_like(u_scan)
        cur = torch.full((3,), -1.0, dtype=torch.float64)
        for t in range(n_steps):
            cur = torch.clamp(-1.0 + alpha * (cur + 1.0) + drive[:, t], -3.0, 2.5)
            u_seq[:, t] = cur
        torch.testing.assert_close(u_scan, u_seq, atol=1e-12, rtol=1e-12)

    # Stationary independent Poisson inputs -> delay-line null is unbiased.
    stat_params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=0.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    stat_cond = Condition(
        name="cs_null_unbiased",
        regime="ongoing",
        gen_params=stat_params,
        duration_s=10.0,
        n_trials=20,
        onset_rate_hz=0.0,
    )
    batch, _ = generate_batch(stat_cond, make_rngs("dev", stat_cond.condition_hash(), 31))
    cs = CSCircuit(stat_params, mode="rate")
    y_d, y_null = cs.detector_responses(
        batch, theta_d=cs.cfg.theta_D, cfg=cs.cfg, spiking_detectors=False
    )
    warmup = int(cs.null_delays.max().item()) + 20
    diff = y_d[:, warmup:] - y_null.mean(dim=1)[:, warmup:]
    mean_diff = float(diff.mean().item())
    se_diff = float(diff.std().item() / math.sqrt(diff.numel()))
    assert abs(mean_diff) < 4.0 * max(se_diff, 1e-4)


@pytest.mark.parametrize("circuit_cls", [CSCircuit, CGCircuit, CSGCircuit])
@pytest.mark.parametrize("mode", ["rate", "spiking"])
def test_circuits_protocol_causality_calibration_and_strong_signal(
    circuit_cls: type[CSCircuit | CGCircuit | CSGCircuit],
    mode: str,
) -> None:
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
        name="circ_sig",
        regime="ongoing",
        gen_params=sig_params,
        duration_s=10.0,
        n_trials=6,
        onset_rate_hz=0.5,
    )
    cal_batch, cal_truth = generate_batch(
        sig_cond, make_rngs("dev", sig_cond.condition_hash(), 1001, stream="calibration")
    )
    ev_batch, ev_truth = generate_batch(
        sig_cond, make_rngs("dev", sig_cond.condition_hash(), 41, stream="eval")
    )

    def make_circ(seed: int) -> CSCircuit | CGCircuit | CSGCircuit:
        rng = make_rngs("dev", f"circ_{circuit_cls.__name__}_{mode}", seed).numpy_rng
        return circuit_cls(sig_cond, mode=mode, parameterization="derived", rng=rng)  # type: ignore[arg-type]

    circ = make_circ(1)
    assert isinstance(circ, Observer)
    assert circ.causal
    circ.fit(ev_batch, ev_truth)

    # Strict bitwise causality perturbation test (identical seed for spiking RNG).
    t_cut = 1200
    x_pert = ev_batch.x.clone()
    x_pert[:, :, t_cut + 1 :] = ~x_pert[:, :, t_cut + 1 :]
    pert_batch = SpikeBatch(x=x_pert, dt=ev_batch.dt)
    s_orig = make_circ(99).score(ev_batch)
    s_pert = make_circ(99).score(pert_batch)
    assert torch.equal(s_orig[:, : t_cut + 1], s_pert[:, : t_cut + 1])

    if mode == "rate":
        scores = circ.score(ev_batch)
        assert scores.dtype == torch.float64
        assert scores.shape == (6, 10_000)
        assert bool(torch.isfinite(scores).all().item())
        out = circ.score_output(ev_batch)
        assert isinstance(out, ObserverOutput) and out.causal
        assert binwise_auc(scores, ev_truth) > 0.90

        cal = calibrate_threshold(
            [(make_circ(2).score(cal_batch), cal_truth)],
            dt=sig_params.dt,
            target_far_hz=0.1,
            refractory_s=0.050,
        )
        m = evaluate_scores(
            scores,
            ev_truth,
            cal.threshold,
            dt=sig_params.dt,
            refractory_s=0.050,
            latency_budget_s=0.200,
            include_initial_episode=False,
        )
        assert m.p_d >= 0.85
    else:
        # Calibrate spiking output threshold theta_O directly to target FAR = 0.1 Hz.
        cal_sp = circ.calibrate_spiking_threshold(
            [(cal_batch, cal_truth)],
            target_far_hz=0.1,
            refractory_s=0.050,
            latency_budget_s=0.200,
            seed=7,
        )
        assert cal_sp.achieved_far_hz <= 0.1 + 1e-12
        scores = circ.score(ev_batch)
        assert set(torch.unique(scores).tolist()).issubset({0.0, 1.0})
        alarms = extract_spike_alarms(scores, dt=sig_params.dt, refractory_s=0.050)
        m_sp = evaluate_alarms(
            alarms,
            ev_truth.S,
            dt=sig_params.dt,
            threshold=cal_sp.threshold,
            latency_budget_s=0.200,
            include_initial_episode=False,
        )
        assert m_sp.p_d >= 0.75
        assert m_sp.far_hz <= 0.35


def test_circuits_comodulated_performance_and_pc4_vs_o2() -> None:
    params = GenParams(
        n_neurons=10,
        phi=0.6,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="circ_comod_pc4",
        regime="ongoing",
        gen_params=params,
        duration_s=30.0,
        n_trials=4,
        onset_rate_hz=0.5,
    )
    b_cal, t_cal = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 1001))
    b_ev, t_ev = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 2))

    o2 = O2Observer.from_condition(cond)
    auc_o2 = binwise_auc(o2.score(b_ev), t_ev)
    cal_o2 = calibrate_threshold(o2.score(b_cal), t_cal, dt=params.dt, target_far_hz=0.1)
    m_o2 = evaluate_scores(
        o2.score(b_ev),
        t_ev,
        cal_o2.threshold,
        dt=params.dt,
        latency_budget_s=0.100,
        include_initial_episode=False,
    )

    for cls in (CSCircuit, CGCircuit, CSGCircuit):
        circ = cls(cond, mode="rate", parameterization="derived")
        sc_cal = circ.score(b_cal)
        sc_ev = circ.score(b_ev)
        auc_c = binwise_auc(sc_ev, t_ev)
        cal_c = calibrate_threshold(sc_cal, t_cal, dt=params.dt, target_far_hz=0.1)
        m_c = evaluate_scores(
            sc_ev,
            t_ev,
            cal_c.threshold,
            dt=params.dt,
            latency_budget_s=0.100,
            include_initial_episode=False,
        )
        # Derived circuits stay within reach of O2 and never exceed O2 (PC4).
        assert auc_c > 0.78
        assert auc_c <= auc_o2 + 0.01
        assert m_c.p_d >= m_o2.p_d - 0.18
        assert m_c.p_d <= m_o2.p_d + 0.08


def test_circuits_tuned_mode_and_stagger_options() -> None:
    params = GenParams(
        n_neurons=8,
        phi=0.6,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="circ_tuned",
        regime="ongoing",
        gen_params=params,
        duration_s=5.0,
        n_trials=4,
        onset_rate_hz=0.8,
    )
    tr_b, tr_t = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 51, stream="train"))
    ev_b, ev_t = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 52, stream="eval"))

    for cls in (CSCircuit, CGCircuit, CSGCircuit):
        tuned = cls(cond, mode="rate", parameterization="tuned")
        tuned.fit(tr_b, tr_t)
        auc_tuned = binwise_auc(tuned.score(ev_b), ev_t)
        assert auc_tuned > 0.78

    d_full = build_stagger_delays(8, 4, 0.010, 0.001, stagger_groups=None)
    d_grp = build_stagger_delays(8, 4, 0.010, 0.001, stagger_groups=2)
    d_auto = build_stagger_delays(10, 4, 0.005, 0.001, stagger_groups="auto", tau_g_s=0.100)
    assert d_full.shape == (4, 8)
    assert int(d_full.max().item()) == 70
    assert int(d_grp.max().item()) == 10
    assert int(d_auto.max().item()) <= 25  # total span <= 0.25 * tau_g = 25 ms


@pytest.mark.slow
def test_dt_convergence_across_1_0p5_0p25_ms() -> None:
    aucs: dict[str, list[float]] = {"O2": [], "C-S": [], "C-G": [], "C-SG": []}
    pds: dict[str, list[float]] = {"C-S": [], "C-SG": []}

    for dt in (0.001, 0.0005, 0.00025):
        params = GenParams(
            n_neurons=8,
            phi=0.6,
            nu=10.0,
            lambda_bar=20.0,
            cv_g=0.5,
            tau_g=0.1,
            tau_s=0.3,
            dt=dt,
        )
        cond = Condition(
            name="dt_conv",
            regime="ongoing",
            gen_params=params,
            duration_s=10.0,
            n_trials=16,
            onset_rate_hz=0.5,
        )
        b_cal, t_cal = generate_batch(
            cond, make_rngs("dev", cond.condition_hash(), 1061, stream="calibration")
        )
        b_ev, t_ev = generate_batch(
            cond, make_rngs("dev", cond.condition_hash(), 61, stream="eval")
        )

        observers = {
            "O2": O2Observer.from_condition(cond),
            "C-S": CSCircuit(cond, mode="rate"),
            "C-G": CGCircuit(cond, mode="rate"),
            "C-SG": CSGCircuit(cond, mode="rate"),
        }
        for name, obs in observers.items():
            sc_ev = obs.score(b_ev)
            aucs[name].append(binwise_auc(sc_ev, t_ev))
            if name in pds:
                sc_cal = obs.score(b_cal)
                cal = calibrate_threshold(sc_cal, t_cal, dt=dt, target_far_hz=0.1)
                m = evaluate_scores(
                    sc_ev,
                    t_ev,
                    cal.threshold,
                    dt=dt,
                    latency_budget_s=0.100,
                    include_initial_episode=False,
                )
                pds[name].append(m.p_d)

    for name, vals in aucs.items():
        assert min(vals) > 0.75, f"{name} AUCs too low: {vals}"
        assert max(vals) - min(vals) < 0.08, f"{name} AUCs diverged across dt: {vals}"
    for name, vals in pds.items():
        assert min(vals) > 0.25, f"{name} P_D too low: {vals}"
        assert max(vals) - min(vals) < 0.15, f"{name} P_D diverged across dt: {vals}"


def test_derived_evidence_weight_is_not_capped_for_strong_coincidences() -> None:
    from readsync.circuits import DerivedCircuitParams
    from readsync.types import GenParams

    weak = GenParams(
        n_neurons=3, phi=0.3, nu=3.0, lambda_bar=20.0, cv_g=0.0, tau_g=0.1, tau_s=0.3, dt=0.001
    )
    strong = GenParams(
        n_neurons=10, phi=1.0, nu=35.0, lambda_bar=40.0, cv_g=0.0, tau_g=0.1, tau_s=1.0, dt=0.001
    )
    w_weak = DerivedCircuitParams.from_gen_params(weak).w_plus
    w_strong = DerivedCircuitParams.from_gen_params(strong).w_plus
    assert w_weak >= 2.0
    assert w_strong > 10.0
    assert w_strong > w_weak
