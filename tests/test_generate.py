"""Statistical and invariance tests for the HMM-MIP spike-train generator and variants."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from readsync.generate import generate_batch, generate_from_params
from readsync.oracle import count_binned_coincidences, count_binned_pairwise_coincidences
from readsync.seeds import make_rngs
from readsync.theory import (
    chance_nway_bin_rate_hz,
    chance_pairwise_bin_rate_hz,
    episode_nway_prob_per_bin,
    episode_pairwise_bin_rate_hz,
)
from readsync.types import Condition, GenParams


def test_generator_determinism_given_seed() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=3.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
    )
    cond = Condition(name="det_test", regime="ongoing", gen_params=params, duration_s=5.0)
    h = cond.condition_hash()

    b1, t1 = generate_batch(cond, make_rngs("dev", h, 7, stream="eval"))
    b2, t2 = generate_batch(cond, make_rngs("dev", h, 7, stream="eval"))
    b3, t3 = generate_batch(cond, make_rngs("dev", h, 8, stream="eval"))

    assert torch.equal(b1.x, b2.x)
    assert torch.equal(t1.S, t2.S)
    assert torch.equal(t1.Z, t2.Z)
    assert torch.equal(t1.event_mask, t2.event_mask)

    assert not torch.equal(b1.x, b3.x)
    assert not torch.equal(t1.Z, t3.Z)


@pytest.mark.parametrize("cv_g", [0.0, 0.5])
def test_empirical_rates_and_gain_chain_within_cis(cv_g: float) -> None:
    params = GenParams(
        n_neurons=4,
        phi=0.6,
        nu=3.0,
        lambda_bar=(10.0, 15.0, 20.0, 25.0),
        cv_g=cv_g,
        tau_g=0.1,
        tau_s=0.2,
        dt=0.001,
    )
    cond = Condition(
        name=f"rates_cv_{cv_g}",
        regime="ongoing",
        gen_params=params,
        duration_s=10.0,
        n_trials=20,
        onset_rate_hz=1.0,
    )
    batch, truth = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 10))

    total_time_s = cond.n_trials * cond.duration_s
    emp_rates_hz = batch.x.float().sum(dim=(0, 2)).numpy() / total_time_s
    expected_rates = np.array(params.lambda_bar_tuple)

    for i in range(params.n_neurons):
        se_hz = math.sqrt(expected_rates[i] / total_time_s) * (1.0 + 3.0 * cv_g)
        assert abs(emp_rates_hz[i] - expected_rates[i]) < 5.0 * se_hz

    z_np = truth.Z.numpy()
    emp_pi1 = float(z_np.mean())
    pi1 = params.gain_state_probs[1]
    n_eff = (cond.n_trials * cond.duration_s) / (2.0 * params.tau_g)
    se_pi1 = math.sqrt(pi1 * (1.0 - pi1) / n_eff)
    assert abs(emp_pi1 - pi1) < 4.5 * se_pi1

    if cv_g > 0.0:
        gains = np.array(params.gain_levels)
        g_series = gains[z_np]
        g_curr = g_series[:, :-1].ravel() - 1.0
        g_next = g_series[:, 1:].ravel() - 1.0
        emp_corr = float(np.mean(g_curr * g_next) / np.var(g_series))
        expected_corr = 1.0 - params.dt / params.tau_g
        assert abs(emp_corr - expected_corr) < 0.015


def test_rate_compensation_preserves_marginal_rates_across_s() -> None:
    common = dict(
        n_neurons=4,
        phi=1.0,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    p_comp = GenParams(**common, rate_compensation=True)
    p_uncomp = GenParams(**common, rate_compensation=False)

    rng = make_rngs("dev", "rate_comp_check", 12).numpy_rng
    b_comp, t_comp = generate_from_params(
        p_comp, n_trials=40, n_steps=5000, rng=rng, p_s0=0.5, a_t=0.5 / 1000.0
    )
    b_uncomp, t_uncomp = generate_from_params(
        p_uncomp, n_trials=40, n_steps=5000, rng=rng, p_s0=0.5, a_t=0.5 / 1000.0
    )

    def rates_by_s(batch_x: torch.Tensor, s_mask: torch.Tensor) -> tuple[float, float]:
        r0 = float(batch_x.permute(1, 0, 2)[:, ~s_mask].float().mean().item()) / common["dt"]
        r1 = float(batch_x.permute(1, 0, 2)[:, s_mask].float().mean().item()) / common["dt"]
        return r0, r1

    r0_c, r1_c = rates_by_s(b_comp.x, t_comp.S)
    assert abs(r0_c - 20.0) < 0.8
    assert abs(r1_c - 20.0) < 0.8
    assert abs(r1_c - r0_c) < 1.0

    r0_u, r1_u = rates_by_s(b_uncomp.x, t_uncomp.S)
    assert abs(r0_u - 20.0) < 0.8
    assert r1_u - r0_u > 7.5


@pytest.mark.parametrize("n_neurons,cv_g", [(2, 0.0), (2, 0.5), (3, 0.5), (5, 0.5)])
def test_null_coincidence_rates_match_t1(n_neurons: int, cv_g: float) -> None:
    params = GenParams(
        n_neurons=n_neurons,
        phi=1.0,
        nu=0.0,
        lambda_bar=25.0,
        cv_g=cv_g,
        tau_g=0.05,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name=f"t1_null_n{n_neurons}_cv{cv_g}",
        regime="ongoing",
        gen_params=params,
        duration_s=10.0,
        n_trials=40,
        onset_rate_hz=0.0,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 21))
    total_s = cond.n_trials * cond.duration_s

    emp_pair_hz = float(count_binned_pairwise_coincidences(batch).sum().item()) / total_s
    pred_pair_hz = chance_pairwise_bin_rate_hz(params)
    se_pair = math.sqrt(pred_pair_hz / total_s) * (1.0 + 4.0 * cv_g)
    assert abs(emp_pair_hz - pred_pair_hz) < 5.0 * max(se_pair, 0.05)

    if n_neurons <= 3:
        emp_nway_hz = float(count_binned_coincidences(batch).sum().item()) / total_s
        pred_nway_hz = chance_nway_bin_rate_hz(params)
        se_nway = math.sqrt(max(pred_nway_hz, 1e-4) / total_s) * (1.0 + 4.0 * cv_g)
        assert abs(emp_nway_hz - pred_nway_hz) < 5.0 * max(se_nway, 0.02)


def test_episode_coincidence_rates_match_exact_t1_identity() -> None:
    params = GenParams(
        n_neurons=4,
        phi=0.6,
        nu=8.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
        rate_compensation=True,
    )
    rng = make_rngs("dev", "episode_exact_t1", 33).numpy_rng
    batch, truth = generate_from_params(
        params,
        n_trials=30,
        n_steps=5000,
        rng=rng,
        p_s0=0.8,
        a_t=2.0 * params.dt,
    )
    s1 = truth.S
    k_s1 = batch.x.sum(dim=1, dtype=torch.int64)[s1]
    n_s1_bins = int(s1.sum().item())
    emp_pair_hz = float(((k_s1 * (k_s1 - 1)) // 2).sum().item()) / (n_s1_bins * params.dt)
    emp_nway_prob = float((k_s1 == params.n_neurons).sum().item()) / n_s1_bins

    pred_pair_hz = episode_pairwise_bin_rate_hz(params)
    pred_nway_prob = episode_nway_prob_per_bin(params)

    assert abs(emp_pair_hz - pred_pair_hz) < 1.2
    assert abs(emp_nway_prob - pred_nway_prob) < 5e-4


def test_trial_structured_lock_window_and_gain_modes() -> None:
    params = GenParams(
        n_neurons=3,
        phi=1.0,
        nu=5.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.2,
        dt=0.001,
    )
    cond = Condition(
        name="trial_locked_test",
        regime="trial_structured",
        gen_params=params,
        duration_s=2.0,
        n_trials=200,
        lock_window_s=(1.00, 1.05),
        p_lock=0.75,
    )
    batch, truth = generate_batch(
        cond,
        make_rngs("dev", cond.condition_hash(), 44),
        gain_mode="trial_constant",
    )

    i0 = round(1.00 / params.dt)
    i1 = round(1.05 / params.dt)
    assert not bool(truth.S[:, :i0].any().item())

    entered_in_window = truth.S[:, i0:i1].any(dim=1).float().mean().item()
    se = math.sqrt(0.75 * 0.25 / cond.n_trials)
    assert abs(entered_in_window - 0.75) < 4.0 * se

    # trial_constant keeps Z constant within every trial.
    assert torch.all(truth.Z[:, :1] == truth.Z)
    assert batch.x.shape == (200, 3, 2000)

    # trial_locked shares a single Z trajectory identically across all trials.
    _, truth_locked = generate_batch(
        cond,
        make_rngs("dev", cond.condition_hash(), 45),
        gain_mode="trial_locked",
    )
    assert torch.all(truth_locked.Z[:1, :] == truth_locked.Z)


def test_event_jitter_disperses_coincidences() -> None:
    params = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="jitter_test",
        regime="ongoing",
        gen_params=params,
        duration_s=10.0,
        n_trials=20,
        onset_rate_hz=2.0,
    )
    b_sharp, _ = generate_batch(
        cond, make_rngs("dev", cond.condition_hash(), 55), jitter_sigma_s=0.0
    )
    b_jitter, _ = generate_batch(
        cond, make_rngs("dev", cond.condition_hash(), 55), jitter_sigma_s=0.003
    )

    sharp_same_bin = int(count_binned_coincidences(b_sharp).sum().item())
    jitter_same_bin = int(count_binned_coincidences(b_jitter).sum().item())
    assert sharp_same_bin > 3 * jitter_same_bin


def test_model_mismatch_variants_ou_gamma_refractory_and_heterogeneous_gains() -> None:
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
        name="mismatch_variants",
        regime="ongoing",
        gen_params=params,
        duration_s=10.0,
        n_trials=30,
        onset_rate_hz=0.0,
    )

    # 1. Log-normal OU gain preserves mean rate and inflates pairwise coincidences by 1 + cv_g^2.
    b_ou, _ = generate_batch(
        cond, make_rngs("dev", cond.condition_hash(), 60), gain_mode="ou_lognormal"
    )
    total_s = cond.n_trials * cond.duration_s
    emp_rate_ou = float(b_ou.x.float().sum().item()) / (params.n_neurons * total_s)
    emp_pair_ou = float(count_binned_pairwise_coincidences(b_ou).sum().item()) / total_s
    pred_pair = chance_pairwise_bin_rate_hz(params)
    assert abs(emp_rate_ou - 25.0) < 2.0
    assert abs(emp_pair_ou - pred_pair) < 0.4

    # 2. Absolute refractory background enforces minimum ISI >= 2 ms and preserves mean rate.
    p_stat = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=0.0,
        lambda_bar=30.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond_stat = Condition(
        name="refrac_gamma",
        regime="ongoing",
        gen_params=p_stat,
        duration_s=10.0,
        n_trials=20,
        onset_rate_hz=0.0,
    )
    b_ref, _ = generate_batch(
        cond_stat,
        make_rngs("dev", cond_stat.condition_hash(), 61),
        background_mode="refractory",
        refractory_s=0.002,
    )
    x_ref = b_ref.x.numpy()
    for r in range(cond_stat.n_trials):
        for i in range(p_stat.n_neurons):
            idx = np.flatnonzero(x_ref[r, i])
            if idx.size >= 2:
                assert int(np.min(np.diff(idx))) >= 2
    emp_rate_ref = float(x_ref.sum()) / (p_stat.n_neurons * cond_stat.n_trials * 10.0)
    assert abs(emp_rate_ref - 30.0) < 1.5

    # 3. Gamma-ISI background with shape k=4 gives ISI CV ~ 1/sqrt(4) = 0.5 and preserves mean rate.
    b_gam, _ = generate_batch(
        cond_stat,
        make_rngs("dev", cond_stat.condition_hash(), 62),
        background_mode="gamma",
        gamma_shape=4.0,
    )
    x_gam = b_gam.x.numpy()
    isis: list[np.ndarray] = []
    for r in range(cond_stat.n_trials):
        for i in range(p_stat.n_neurons):
            idx = np.flatnonzero(x_gam[r, i])
            if idx.size >= 2:
                isis.append(np.diff(idx) * p_stat.dt)
    all_isis = np.concatenate(isis)
    cv_isi = float(np.std(all_isis) / np.mean(all_isis))
    assert abs(cv_isi - 0.5) < 0.08
    emp_rate_gam = float(x_gam.sum()) / (p_stat.n_neurons * cond_stat.n_trials * 10.0)
    assert abs(emp_rate_gam - 30.0) < 1.5

    # 4. Heterogeneous gain exponents modulate per-neuron sensitivity to Z.
    b_het, t_het = generate_batch(
        cond,
        make_rngs("dev", cond.condition_hash(), 63),
        gain_exponents=(0.0, 1.0, 1.5),
    )
    z1 = t_het.Z == 1
    z0 = t_het.Z == 0
    r_hi = b_het.x.permute(1, 0, 2)[:, z1].float().mean(dim=1).numpy() / params.dt
    r_lo = b_het.x.permute(1, 0, 2)[:, z0].float().mean(dim=1).numpy() / params.dt
    ratios = r_hi / r_lo
    assert abs(ratios[0] - 1.0) < 0.15
    assert ratios[2] > ratios[1] > 1.5
