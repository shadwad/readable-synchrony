"""Verification tests for exact HMM ideal observers, causality, block scans, and ML fitting."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from readsync.generate import generate_batch, generate_from_params
from readsync.hmm import (
    HMMParams,
    O1fObserver,
    O1Observer,
    O2fObserver,
    O2LagObserver,
    O2Observer,
    O2StarObserver,
    compute_emission_log_probs,
    fit_hmm_ml,
    fixed_lag_smoother,
    forward_backward_smoother,
    forward_filter,
    forward_log_likelihood,
    oracle_rate_filter,
)
from readsync.seeds import make_rngs
from readsync.types import Condition, GenParams, Observer, ObserverOutput, SpikeBatch


def _brute_force_emission_prob(
    x_t: np.ndarray,
    p_bg_z: np.ndarray,
    q: float,
    phi: float,
    rate_compensation: bool,
    s: int,
) -> float:
    n = len(x_t)
    if s == 0:
        prob = 1.0
        for i in range(n):
            prob *= p_bg_z[i] if x_t[i] else (1.0 - p_bg_z[i])
        return prob

    if rate_compensation:
        q_phi = q * phi
        if q_phi >= 1.0:
            p_tilde = np.zeros_like(p_bg_z)
        else:
            p_tilde = np.clip((p_bg_z - q_phi) / (1.0 - q_phi), 0.0, 1.0)
    else:
        p_tilde = p_bg_z

    p_no_ev = 1.0
    for i in range(n):
        p_no_ev *= p_tilde[i] if x_t[i] else (1.0 - p_tilde[i])

    p_ev = 0.0
    for p_vec in itertools.product((0, 1), repeat=n):
        prob_p = 1.0
        prob_x_given_p = 1.0
        for i in range(n):
            prob_p *= phi if p_vec[i] else (1.0 - phi)
            if p_vec[i] == 1:
                prob_x_given_p *= 1.0 if x_t[i] else 0.0
            else:
                prob_x_given_p *= p_tilde[i] if x_t[i] else (1.0 - p_tilde[i])
        p_ev += prob_p * prob_x_given_p

    return (1.0 - q) * p_no_ev + q * p_ev


def _brute_force_hmm_marginals(
    x_trial: np.ndarray,
    params: HMMParams,
    max_t_inclusive: int | None = None,
) -> tuple[float, np.ndarray]:
    n_steps_full = x_trial.shape[1]
    u_end = n_steps_full - 1 if max_t_inclusive is None else max_t_inclusive
    T = u_end + 1
    K = params.n_gain_states

    p_bg = params.p_bg.cpu().numpy()
    pi_z = params.pi_z.cpu().numpy()
    P_z = params.P_z.cpu().numpy()
    pi_s = params.pi_s.cpu().numpy()
    a_arr = params.a_t.cpu().numpy()
    b = float(params.b.item())
    q = float(params.q.item())
    phi = float(params.phi.item())

    def a_at(t: int) -> float:
        return float(a_arr) if a_arr.ndim == 0 else float(a_arr[t])

    emiss = np.zeros((K, 2, T), dtype=np.float64)
    for z in range(K):
        for s in range(2):
            for t in range(T):
                emiss[z, s, t] = _brute_force_emission_prob(
                    x_trial[:, t], p_bg[z], q, phi, params.rate_compensation, s
                )

    joint_probs = np.zeros((K, 2, T), dtype=np.float64)
    total_prob = 0.0

    for z_seq in itertools.product(range(K), repeat=T):
        p_z_path = pi_z[z_seq[0]]
        for t in range(1, T):
            p_z_path *= P_z[z_seq[t - 1], z_seq[t]]
        if p_z_path == 0.0:
            continue

        for s_seq in itertools.product((0, 1), repeat=T):
            p_path = p_z_path * pi_s[s_seq[0]] * emiss[z_seq[0], s_seq[0], 0]
            for t in range(1, T):
                a_val = a_at(t)
                p_s_trans = (
                    (a_val if s_seq[t] == 1 else (1.0 - a_val))
                    if s_seq[t - 1] == 0
                    else (b if s_seq[t] == 0 else (1.0 - b))
                )
                p_path *= p_s_trans * emiss[z_seq[t], s_seq[t], t]
            if p_path == 0.0:
                continue
            total_prob += p_path
            for t in range(T):
                joint_probs[z_seq[t], s_seq[t], t] += p_path

    return math.log(total_prob), joint_probs / total_prob


def _sequential_reference_fb(
    log_emiss: torch.Tensor,
    pi_z: torch.Tensor,
    P_z: torch.Tensor,
    pi_s: torch.Tensor,
    a_t: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct sequential forward-backward reference for testing block-scan equivalence."""
    B, K, _, T = log_emiss.shape
    H = 2 * K
    log_e = log_emiss.reshape(B, H, T)
    log_max = log_e.max(dim=1, keepdim=True).values
    e_sc = torch.exp(log_e - log_max)
    pi_h = (pi_z.view(K, 1) * pi_s.view(1, 2)).reshape(H)

    def p_step(t: int) -> torch.Tensor:
        a_v = a_t if a_t.ndim == 0 else a_t[t + 1]
        p_s = torch.stack((torch.stack((1.0 - a_v, a_v)), torch.stack((b, 1.0 - b))))
        return (P_z.view(K, 1, K, 1) * p_s.view(1, 2, 1, 2)).reshape(H, H)

    alpha = torch.empty((B, H, T), dtype=torch.float64)
    cur = pi_h.view(1, H) * e_sc[:, :, 0]
    n0 = cur.sum(-1, keepdim=True)
    ll = log_max[:, 0, 0] + torch.log(n0.squeeze(-1))
    cur = cur / n0
    alpha[:, :, 0] = cur
    for t in range(1, T):
        cur = (cur @ p_step(t - 1)) * e_sc[:, :, t]
        nt = cur.sum(-1, keepdim=True)
        ll = ll + log_max[:, 0, t] + torch.log(nt.squeeze(-1))
        cur = cur / nt
        alpha[:, :, t] = cur

    beta = torch.ones((B, H, T), dtype=torch.float64)
    cur_b = torch.ones((B, H), dtype=torch.float64)
    for t in range(T - 2, -1, -1):
        cur_b = (e_sc[:, :, t + 1] * cur_b) @ p_step(t).T
        cur_b = cur_b / cur_b.sum(-1, keepdim=True)
        beta[:, :, t] = cur_b

    gamma = alpha * beta
    gamma = gamma / gamma.sum(dim=1, keepdim=True)
    return alpha.reshape(B, K, 2, T), gamma.reshape(B, K, 2, T), ll


def _brute_force_oracle_s_marginals(
    x_trial: np.ndarray,
    z_seq: np.ndarray,
    params: HMMParams,
    u_end: int,
) -> np.ndarray:
    T = u_end + 1
    p_bg = params.p_bg.cpu().numpy()
    pi_s = params.pi_s.cpu().numpy()
    a_arr = params.a_t.cpu().numpy()
    b = float(params.b.item())
    q = float(params.q.item())
    phi = float(params.phi.item())

    def a_at(t: int) -> float:
        return float(a_arr) if a_arr.ndim == 0 else float(a_arr[t])

    emiss_s = np.zeros((2, T), dtype=np.float64)
    for s in range(2):
        for t in range(T):
            emiss_s[s, t] = _brute_force_emission_prob(
                x_trial[:, t], p_bg[int(z_seq[t])], q, phi, params.rate_compensation, s
            )

    s_probs = np.zeros((2, T), dtype=np.float64)
    total = 0.0
    for s_seq in itertools.product((0, 1), repeat=T):
        p_path = pi_s[s_seq[0]] * emiss_s[s_seq[0], 0]
        for t in range(1, T):
            a_val = a_at(t)
            p_trans = (
                (a_val if s_seq[t] == 1 else (1.0 - a_val))
                if s_seq[t - 1] == 0
                else (b if s_seq[t] == 0 else (1.0 - b))
            )
            p_path *= p_trans * emiss_s[s_seq[t], t]
        total += p_path
        for t in range(T):
            s_probs[s_seq[t], t] += p_path
    return s_probs / total


@pytest.mark.parametrize("rate_compensation", [True, False])
@pytest.mark.parametrize("phi", [0.6, 1.0])
def test_emissions_match_generative_enumeration(rate_compensation: bool, phi: float) -> None:
    params = GenParams(
        n_neurons=3,
        phi=phi,
        nu=5.0,
        lambda_bar=(15.0, 20.0, 30.0),
        cv_g=0.5,
        tau_g=0.05,
        tau_s=0.1,
        dt=0.002,
        rate_compensation=rate_compensation,
    )
    hmm_p = HMMParams.from_gen_params(params, onset_rate_hz=1.0)
    patterns = torch.tensor(list(itertools.product((False, True), repeat=3)), dtype=torch.bool)
    x = patterns.T.unsqueeze(0)

    log_emiss = compute_emission_log_probs(x, hmm_p)
    assert log_emiss.dtype == torch.float64
    assert log_emiss.shape == (1, 2, 2, 8)

    p_bg_np = hmm_p.p_bg.numpy()
    for t in range(8):
        x_t = x[0, :, t].numpy()
        for z in range(2):
            for s in range(2):
                expected = _brute_force_emission_prob(
                    x_t, p_bg_np[z], params.nu * params.dt, phi, rate_compensation, s
                )
                got = math.exp(float(log_emiss[0, z, s, t].item()))
                assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-13)


@pytest.mark.parametrize("n_gain_states", [1, 2, 3])
@pytest.mark.parametrize("phi", [0.5, 1.0])
@pytest.mark.parametrize("time_varying_a", [False, True])
def test_forward_backward_and_fixed_lag_match_brute_force(
    n_gain_states: int,
    phi: float,
    time_varying_a: bool,
) -> None:
    rng = make_rngs("dev", f"bf_k{n_gain_states}_phi{phi}_tv{time_varying_a}", 3).numpy_rng
    N, T = 3, 5

    if n_gain_states == 1:
        pi_z = np.array([1.0])
        P_z = np.array([[1.0]])
        gains = np.array([1.0])
    elif n_gain_states == 2:
        pi_z = np.array([0.75, 0.25])
        P_z = np.array([[0.85, 0.15], [0.45, 0.55]])
        gains = np.array([0.7, 1.9])
    else:
        pi_z = np.array([0.5, 0.3, 0.2])
        P_z = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
        gains = np.array([0.5, 1.0, 2.25])

    lam = np.array([25.0, 35.0, 45.0])
    dt = 0.005
    p_bg = np.clip(gains[:, None] * lam[None, :] * dt, 0.0, 0.9)

    if time_varying_a:
        a_t_arr = np.array([0.0, 0.0, 0.35, 0.35, 0.02], dtype=np.float64)
        pi_s = np.array([1.0, 0.0], dtype=np.float64)
        a_tensor = torch.tensor(a_t_arr, dtype=torch.float64)
    else:
        pi_s = np.array([0.8, 0.2], dtype=np.float64)
        a_tensor = torch.tensor(0.08, dtype=torch.float64)

    hmm_p = HMMParams(
        p_bg=torch.tensor(p_bg, dtype=torch.float64),
        pi_z=torch.tensor(pi_z, dtype=torch.float64),
        P_z=torch.tensor(P_z, dtype=torch.float64),
        pi_s=torch.tensor(pi_s, dtype=torch.float64),
        a_t=a_tensor,
        b=torch.tensor(0.2, dtype=torch.float64),
        q=torch.tensor(0.15, dtype=torch.float64),
        phi=torch.tensor(phi, dtype=torch.float64),
        dt=dt,
        rate_compensation=True,
    )

    x_np = rng.random((2, N, T)) < 0.35
    x_np[0, :, 2] = True
    x = torch.from_numpy(x_np)
    log_emiss = compute_emission_log_probs(x, hmm_p)

    ll_tree = forward_log_likelihood(
        log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b
    )
    alpha, ll_seq = forward_filter(
        log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b
    )
    gamma, ll_fb = forward_backward_smoother(
        log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b
    )

    torch.testing.assert_close(ll_tree, ll_seq, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ll_fb, ll_seq, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        alpha.sum(dim=(1, 2)), torch.ones((2, T), dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        gamma.sum(dim=(1, 2)), torch.ones((2, T), dtype=torch.float64), atol=1e-12, rtol=1e-12
    )

    for r in range(2):
        bf_ll, bf_gamma = _brute_force_hmm_marginals(x_np[r], hmm_p, max_t_inclusive=T - 1)
        assert math.isclose(float(ll_seq[r].item()), bf_ll, rel_tol=1e-12, abs_tol=1e-12)
        np.testing.assert_allclose(gamma[r].numpy(), bf_gamma, atol=1e-12, rtol=1e-12)
        for t in range(T):
            _, bf_prefix = _brute_force_hmm_marginals(x_np[r], hmm_p, max_t_inclusive=t)
            np.testing.assert_allclose(alpha[r, :, :, t].numpy(), bf_prefix[:, :, t], atol=1e-12)

    for lag_steps in (0, 1, 2, T - 1):
        gamma_lag, ll_lag = fixed_lag_smoother(
            log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b, lag_steps
        )
        torch.testing.assert_close(ll_lag, ll_seq, atol=1e-12, rtol=1e-12)
        for r in range(2):
            for t in range(T):
                horizon = min(T - 1, t + lag_steps)
                _, bf_lag = _brute_force_hmm_marginals(x_np[r], hmm_p, max_t_inclusive=horizon)
                np.testing.assert_allclose(
                    gamma_lag[r, :, :, t].numpy(), bf_lag[:, :, t], atol=1e-12, rtol=1e-12
                )


@pytest.mark.parametrize("n_steps", [64, 65, 129, 200])
@pytest.mark.parametrize("regime", ["ongoing", "trial_structured"])
def test_block_scan_matches_sequential_reference(n_steps: int, regime: str) -> None:
    params = GenParams(
        n_neurons=4,
        phi=0.6,
        nu=8.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.05,
        tau_s=0.1,
        dt=0.001,
    )
    dur_s = n_steps * params.dt
    if regime == "ongoing":
        cond = Condition(
            name=f"scan_ong_{n_steps}",
            regime="ongoing",
            gen_params=params,
            duration_s=dur_s,
            n_trials=3,
            onset_rate_hz=2.0,
        )
    else:
        cond = Condition(
            name=f"scan_ts_{n_steps}",
            regime="trial_structured",
            gen_params=params,
            duration_s=dur_s,
            n_trials=3,
            lock_window_s=(0.02, 0.04),
            p_lock=0.8,
        )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 9))
    hmm_p = HMMParams.from_condition(cond)
    log_emiss = compute_emission_log_probs(batch.x, hmm_p)

    alpha_ref, gamma_ref, ll_ref = _sequential_reference_fb(
        log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b
    )
    alpha_scan, ll_scan = forward_filter(
        log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b
    )
    gamma_scan, ll_fb = forward_backward_smoother(
        log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b
    )
    ll_tree = forward_log_likelihood(
        log_emiss, hmm_p.pi_z, hmm_p.P_z, hmm_p.pi_s, hmm_p.a_t, hmm_p.b
    )

    torch.testing.assert_close(alpha_scan, alpha_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gamma_scan, gamma_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ll_scan, ll_ref, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(ll_fb, ll_ref, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(ll_tree, ll_ref, atol=1e-11, rtol=1e-11)


def test_oracle_rate_filter_matches_brute_force_and_scalar_recursion() -> None:
    params = GenParams(
        n_neurons=3,
        phi=0.6,
        nu=10.0,
        lambda_bar=25.0,
        cv_g=0.5,
        tau_g=0.05,
        tau_s=0.1,
        dt=0.005,
    )
    rng = make_rngs("dev", "oracle_bf", 5).numpy_rng
    batch, truth = generate_from_params(
        params, n_trials=2, n_steps=6, rng=rng, p_s0=0.2, a_t=5.0 * params.dt
    )
    hmm_p = HMMParams.from_gen_params(params, p_s0=0.2, a_t=5.0 * params.dt)
    alpha_s, log_odds = oracle_rate_filter(batch.x, hmm_p, Z=truth.Z)

    torch.testing.assert_close(
        alpha_s.sum(dim=1), torch.ones((2, 6), dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
    x_np = batch.x.numpy()
    z_np = truth.Z.numpy()
    for r in range(2):
        for t in range(6):
            bf_s = _brute_force_oracle_s_marginals(x_np[r], z_np[r], hmm_p, t)
            np.testing.assert_allclose(alpha_s[r, :, t].numpy(), bf_s[:, t], atol=1e-12)

    log_emiss_full = compute_emission_log_probs(batch.x, hmm_p)
    a = float(hmm_p.a_t.item())
    b = float(hmm_p.b.item())
    p_s0 = float(hmm_p.pi_s[1].item())
    for r in range(2):
        lam_prev = math.log(p_s0 / (1.0 - p_s0))
        for t in range(6):
            z_t = int(z_np[r, t])
            llr_t = float((log_emiss_full[r, z_t, 1, t] - log_emiss_full[r, z_t, 0, t]).item())
            if t == 0:
                lam_cur = llr_t + lam_prev
            else:
                f_prev = math.log(
                    (math.exp(lam_prev) * (1.0 - b) + a) / (math.exp(lam_prev) * b + (1.0 - a))
                )
                lam_cur = llr_t + f_prev
            assert math.isclose(float(log_odds[r, t].item()), lam_cur, rel_tol=1e-11, abs_tol=1e-11)
            lam_prev = lam_cur


def test_observers_protocol_and_lag_endpoints() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=5.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="obs_protocol",
        regime="trial_structured",
        gen_params=params,
        duration_s=0.5,
        n_trials=3,
        lock_window_s=(0.20, 0.25),
        p_lock=0.8,
    )
    batch, truth = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 11))

    o1 = O1Observer.from_condition(cond)
    o2 = O2Observer.from_condition(cond)
    o2_l0 = O2LagObserver.from_condition(cond, lag_s=0.0)
    o2_l25 = O2LagObserver.from_condition(cond, lag_s=0.025)
    o2_linf = O2LagObserver.from_condition(cond, lag_s=1.0)
    o2_star = O2StarObserver.from_condition(cond)
    o2_star.set_truth(truth)

    for obs in (o1, o2, o2_l0, o2_l25, o2_linf, o2_star):
        assert isinstance(obs, Observer)
        obs.fit(batch, truth)
        scores = obs.score(batch)
        assert scores.dtype == torch.float64
        assert scores.shape == (3, 500)
        assert bool(torch.isfinite(scores).all().item())
        assert bool(((scores >= 0.0) & (scores <= 1.0)).all().item())
        assert bool((scores[:, :200] == 0.0).all().item())
        out = obs.score_output(batch)
        assert isinstance(out, ObserverOutput)
        assert out.observer_name == obs.name

    assert not o1.causal
    assert o2.causal
    assert o2_l25.causal
    assert o2_star.causal

    torch.testing.assert_close(o2_l0.score(batch), o2.score(batch), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(o2_linf.score(batch), o1.score(batch), atol=1e-12, rtol=1e-12)


def test_causality_perturbation_invariance() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=5.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.2,
        dt=0.001,
    )
    cond = Condition(
        name="causality_test",
        regime="ongoing",
        gen_params=params,
        duration_s=0.4,
        n_trials=4,
        onset_rate_hz=2.0,
    )
    train_batch, _ = generate_batch(
        cond, make_rngs("dev", cond.condition_hash(), 101, stream="train")
    )
    eval_batch, eval_truth = generate_batch(
        cond, make_rngs("dev", cond.condition_hash(), 102, stream="eval")
    )

    o1 = O1Observer.from_condition(cond)
    o2 = O2Observer.from_condition(cond)
    o2_l10 = O2LagObserver.from_condition(cond, lag_s=0.010)
    o2_star = O2StarObserver.from_condition(cond)
    fit_res = fit_hmm_ml(train_batch, n_restarts=2, max_iter=20)
    o1f = O1fObserver.from_fitted(fit_res)
    o2f = O2fObserver.from_fitted(fit_res)

    assert isinstance(o1f, Observer)
    assert isinstance(o2f, Observer)
    assert not o1f.causal
    assert o2f.causal

    for t_cut in (50, 150, 250):
        x_pert_zero_lag = eval_batch.x.clone()
        x_pert_zero_lag[:, :, t_cut + 1 :] = ~x_pert_zero_lag[:, :, t_cut + 1 :]
        batch_pert_0 = SpikeBatch(x=x_pert_zero_lag, dt=eval_batch.dt)

        z_pert = eval_truth.Z.clone()
        z_pert[:, t_cut + 1 :] = 1 - z_pert[:, t_cut + 1 :]

        assert torch.equal(
            o2.score(eval_batch)[:, : t_cut + 1],
            o2.score(batch_pert_0)[:, : t_cut + 1],
        )
        assert torch.equal(
            o2f.score(eval_batch)[:, : t_cut + 1],
            o2f.score(batch_pert_0)[:, : t_cut + 1],
        )
        assert torch.equal(
            o2_star.score(eval_batch, Z=eval_truth.Z)[:, : t_cut + 1],
            o2_star.score(batch_pert_0, Z=z_pert)[:, : t_cut + 1],
        )

        x_pert_lag10 = eval_batch.x.clone()
        x_pert_lag10[:, :, t_cut + 11 :] = ~x_pert_lag10[:, :, t_cut + 11 :]
        batch_pert_10 = SpikeBatch(x=x_pert_lag10, dt=eval_batch.dt)
        assert torch.equal(
            o2_l10.score(eval_batch)[:, : t_cut + 1],
            o2_l10.score(batch_pert_10)[:, : t_cut + 1],
        )

        assert not torch.allclose(
            o1.score(eval_batch)[:, : t_cut + 1], o1.score(batch_pert_0)[:, : t_cut + 1]
        )
        assert not torch.allclose(
            o2_l10.score(eval_batch)[:, : t_cut + 1], o2_l10.score(batch_pert_0)[:, : t_cut + 1]
        )


def test_ml_fitting_likelihood_feasibility_and_parameter_recovery() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="ml_recovery_n5",
        regime="ongoing",
        gen_params=params,
        duration_s=25.0,
        n_trials=4,
        onset_rate_hz=1.0,
    )
    train_batch, _ = generate_batch(
        cond, make_rngs("dev", cond.condition_hash(), 42, stream="train")
    )
    eval_batch, _ = generate_batch(
        cond, make_rngs("dev", cond.condition_hash(), 43, stream="eval")
    )

    true_model = HMMParams.from_condition(cond)
    with torch.no_grad():
        true_ll = float(
            forward_log_likelihood(
                compute_emission_log_probs(train_batch.x, true_model),
                true_model.pi_z,
                true_model.P_z,
                true_model.pi_s,
                true_model.a_t,
                true_model.b,
            )
            .sum()
            .item()
        )

    o1f = O1fObserver(n_restarts=5, max_iter=50)
    o1f.fit(train_batch)
    assert o1f.fit_result_ is not None
    fit_res = o1f.fit_result_
    assert not fit_res.phi_fixed
    assert fit_res.log_likelihood >= true_ll - 1e-6

    # Fitted rate-compensated parameters strictly satisfy q * phi < min(p_bg).
    p_fit = fit_res.params
    assert float((p_fit.q * p_fit.phi).item()) < float(p_fit.p_bg.min().item())

    est = fit_res.summary_dict()
    lam_est = np.asarray(est["lambda_bar_hz"], dtype=np.float64)
    np.testing.assert_allclose(lam_est, 20.0, rtol=0.15)
    assert abs(float(est["cv_g"]) - 0.5) < 0.08  # type: ignore[arg-type]
    assert abs(float(est["tau_g_s"]) - 0.1) < 0.04  # type: ignore[arg-type]
    assert abs(float(est["tau_s_s"]) - 0.3) < 0.12  # type: ignore[arg-type]
    assert abs(float(est["onset_base_hz"]) - 1.0) < 0.5  # type: ignore[arg-type]
    assert abs(float(est["nu_hz"]) - 10.0) < 2.5  # type: ignore[arg-type]
    assert abs(float(est["phi"]) - 0.6) < 0.12  # type: ignore[arg-type]

    # Null (S == 0) gain-only HMM achieves strictly lower log-likelihood than the full model.
    null_res = fit_hmm_ml(train_batch, n_restarts=3, max_iter=40, include_synchrony=False)
    assert not null_res.include_synchrony
    assert null_res.log_likelihood < fit_res.log_likelihood - 50.0

    warm_full = fit_hmm_ml(
        train_batch,
        n_restarts=1,
        max_iter=20,
        include_synchrony=True,
        init_gain_params=null_res.params,
    )
    assert warm_full.log_likelihood >= null_res.log_likelihood
    assert warm_full.log_likelihood > null_res.log_likelihood + 20.0

    # On null data (nu=0), warm-started full fit must never fall below null_ll.
    null_cond = Condition(
        name="ml_null_warm_check",
        regime="ongoing",
        gen_params=GenParams(
            n_neurons=2,
            phi=1.0,
            nu=0.0,
            lambda_bar=15.0,
            cv_g=0.25,
            tau_g=0.2,
            tau_s=0.1,
            dt=0.001,
        ),
        duration_s=5.0,
        n_trials=8,
        onset_rate_hz=0.0,
    )
    null_batch, _ = generate_batch(null_cond, make_rngs("dev", null_cond.condition_hash(), 7))
    null_only = fit_hmm_ml(null_batch, n_restarts=2, max_iter=25, include_synchrony=False)
    warm_on_null = fit_hmm_ml(
        null_batch,
        n_restarts=1,
        max_iter=20,
        include_synchrony=True,
        init_gain_params=null_only.params,
    )
    assert warm_on_null.log_likelihood >= null_only.log_likelihood
    null_est = null_res.summary_dict()
    assert abs(float(null_est["cv_g"]) - 0.5) < 0.10  # type: ignore[arg-type]

    o1 = O1Observer.from_condition(cond)
    o2 = O2Observer.from_condition(cond)
    o2f = O2fObserver.from_fitted(fit_res)

    s_o1 = o1.score(eval_batch).ravel().numpy()
    s_o1f = o1f.score(eval_batch).ravel().numpy()
    s_o2 = o2.score(eval_batch).ravel().numpy()
    s_o2f = o2f.score(eval_batch).ravel().numpy()
    assert float(np.corrcoef(s_o1, s_o1f)[0, 1]) > 0.99
    assert float(np.corrcoef(s_o2, s_o2f)[0, 1]) > 0.99


def test_ml_fitting_n2_fixes_phi_and_trial_structured() -> None:
    params_n2 = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=5.0,
        lambda_bar=20.0,
        cv_g=0.25,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond_n2 = Condition(
        name="ml_n2",
        regime="ongoing",
        gen_params=params_n2,
        duration_s=15.0,
        n_trials=3,
        onset_rate_hz=1.0,
    )
    b_n2, _ = generate_batch(
        cond_n2, make_rngs("dev", cond_n2.condition_hash(), 77, stream="train")
    )
    true_m_n2 = HMMParams.from_condition(cond_n2)
    with torch.no_grad():
        true_ll_n2 = float(
            forward_log_likelihood(
                compute_emission_log_probs(b_n2.x, true_m_n2),
                true_m_n2.pi_z,
                true_m_n2.P_z,
                true_m_n2.pi_s,
                true_m_n2.a_t,
                true_m_n2.b,
            )
            .sum()
            .item()
        )
    res_n2 = fit_hmm_ml(b_n2, n_restarts=3, max_iter=40)
    assert res_n2.phi_fixed
    assert math.isclose(float(res_n2.params.phi.item()), 1.0, abs_tol=1e-12)
    assert res_n2.log_likelihood >= true_ll_n2 - 1e-6

    params_ts = GenParams(
        n_neurons=4,
        phi=0.7,
        nu=6.0,
        lambda_bar=20.0,
        cv_g=0.3,
        tau_g=0.1,
        tau_s=0.2,
        dt=0.001,
    )
    cond_ts = Condition(
        name="ml_ts",
        regime="trial_structured",
        gen_params=params_ts,
        duration_s=1.0,
        n_trials=25,
        lock_window_s=(0.45, 0.50),
        p_lock=0.8,
    )
    b_ts, _ = generate_batch(
        cond_ts, make_rngs("dev", cond_ts.condition_hash(), 88, stream="train")
    )
    true_m_ts = HMMParams.from_condition(cond_ts)
    with torch.no_grad():
        true_ll_ts = float(
            forward_log_likelihood(
                compute_emission_log_probs(b_ts.x, true_m_ts),
                true_m_ts.pi_z,
                true_m_ts.P_z,
                true_m_ts.pi_s,
                true_m_ts.a_t,
                true_m_ts.b,
            )
            .sum()
            .item()
        )
    o2f_ts = O2fObserver(n_restarts=3, max_iter=40, lock_window_s=(0.45, 0.50))
    o2f_ts.fit(b_ts)
    assert o2f_ts.fit_result_ is not None
    assert o2f_ts.fit_result_.log_likelihood >= true_ll_ts - 1e-6
    scores_ts = o2f_ts.score(b_ts)
    assert scores_ts.shape == (25, 1000)
    lock_mean = float(scores_ts[:, 450:600].mean().item())
    pre_mean = float(scores_ts[:, :400].mean().item())
    assert lock_mean > pre_mean + 0.1


def test_hmm_observer_validation_errors() -> None:
    params = GenParams(
        n_neurons=3,
        phi=0.6,
        nu=3.0,
        lambda_bar=20.0,
        cv_g=0.25,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    o2 = O2Observer(params)
    wrong_n = SpikeBatch(x=torch.zeros((1, 4, 10), dtype=torch.bool), dt=0.001)
    with pytest.raises(ValueError, match="n_neurons"):
        o2.score(wrong_n)

    wrong_dt = SpikeBatch(x=torch.zeros((1, 3, 10), dtype=torch.bool), dt=0.002)
    with pytest.raises(ValueError, match="dt"):
        o2.score(wrong_dt)

    unfitted = O1fObserver()
    ok_batch = SpikeBatch(x=torch.zeros((1, 3, 10), dtype=torch.bool), dt=0.001)
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.score(ok_batch)

    o2_star = O2StarObserver(params)
    with pytest.raises(ValueError, match="truth"):
        o2_star.score(ok_batch)
