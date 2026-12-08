"""Verification tests for vectorized UEA, Elephant agreement, null FPR, and PC3 inflation."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from readsync.generate import generate_batch
from readsync.seeds import make_rngs
from readsync.theory import (
    uea_predicted_fpr_cross_trial,
    uea_trial_average_inflation,
    uea_trial_by_trial_inflation_pair,
)
from readsync.types import Condition, GenParams, Observer, ObserverOutput, SpikeBatch
from readsync.uea import (
    UEAObserver,
    run_assembly_pairwise_uea,
    run_pairs_uea,
    run_pairwise_uea,
    run_uea,
    run_uea_elephant,
)


@pytest.mark.parametrize("method", ["analytic_trial_by_trial", "analytic_trial_average"])
@pytest.mark.parametrize("bin_width_s", [0.001, 0.005])
@pytest.mark.parametrize("t0", [0.0, 0.25])
def test_vectorized_uea_matches_elephant(
    method: str,
    bin_width_s: float,
    t0: float,
) -> None:
    params = GenParams(
        n_neurons=3,
        phi=1.0,
        nu=10.0,
        lambda_bar=25.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.15,
        dt=0.001,
    )
    cond = Condition(
        name=f"uea_agree_{method}_{bin_width_s}",
        regime="trial_structured",
        gen_params=params,
        duration_s=0.5,
        n_trials=25,
        lock_window_s=(0.20, 0.25),
        p_lock=0.8,
    )
    raw_batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 17))
    batch = SpikeBatch(x=raw_batch.x, dt=raw_batch.dt, t0=t0)

    own = run_uea(
        batch,
        method=method,  # type: ignore[arg-type]
        bin_width_s=bin_width_s,
        window_s=0.100,
        step_s=0.005,
        alpha=0.05,
    )
    ref = run_uea_elephant(
        batch,
        method=method,  # type: ignore[arg-type]
        bin_width_s=bin_width_s,
        window_s=0.100,
        step_s=0.005,
        alpha=0.05,
    )

    assert own.n_windows == ref.n_windows
    np.testing.assert_allclose(own.window_starts_s, ref.window_starts_s, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(own.n_emp, ref.n_emp, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(own.n_exp, ref.n_exp, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(own.p_values, ref.p_values, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(own.significant_windows, ref.significant_windows)
    np.testing.assert_array_equal(own.ue_mask, ref.ue_mask)

    finite_mask = np.isfinite(own.joint_surprise) & np.isfinite(ref.joint_surprise)
    assert bool(np.any(finite_mask))
    # Elephant evaluates (1 - gammaincc) in float32, which loses accuracy when Js > 10.
    moderate_mask = finite_mask & (np.abs(own.joint_surprise) < 10.0)
    if np.any(moderate_mask):
        np.testing.assert_allclose(
            own.joint_surprise[moderate_mask],
            ref.joint_surprise[moderate_mask],
            atol=1e-5,
            rtol=1e-5,
        )
    np.testing.assert_allclose(
        own.joint_surprise[finite_mask], ref.joint_surprise[finite_mask], atol=0.15, rtol=1e-2
    )
    assert own.any_significant
    assert own.n_unitary_events > 0


def test_uea_custom_pattern_and_pairwise_uea() -> None:
    params = GenParams(
        n_neurons=3,
        phi=0.6,
        nu=10.0,
        lambda_bar=25.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.15,
        dt=0.001,
    )
    cond = Condition(
        name="uea_pattern_pair",
        regime="trial_structured",
        gen_params=params,
        duration_s=0.5,
        n_trials=30,
        lock_window_s=(0.20, 0.25),
        p_lock=0.9,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 19))

    pat = (1, 1, 0)
    own_pat = run_uea(batch, pattern=pat, bin_width_s=0.001, window_s=0.100, step_s=0.010)
    ref_pat = run_uea_elephant(batch, pattern=pat, bin_width_s=0.001, window_s=0.100, step_s=0.010)
    np.testing.assert_allclose(own_pat.n_emp, ref_pat.n_emp, atol=1e-12)
    np.testing.assert_allclose(own_pat.n_exp, ref_pat.n_exp, atol=1e-6, rtol=1e-6)

    # Pooled pairwise UEA equals sum over all individual 2-neuron sub-batches.
    pw = run_pairwise_uea(batch, method="analytic_trial_by_trial", bin_width_s=0.001, step_s=0.010)
    sum_emp = np.zeros_like(pw.n_emp)
    sum_exp = np.zeros_like(pw.n_exp)
    for i in range(3):
        for j in range(i + 1, 3):
            sub = SpikeBatch(x=batch.x[:, [i, j], :], dt=batch.dt, t0=batch.t0)
            res_ij = run_uea(sub, method="analytic_trial_by_trial", bin_width_s=0.001, step_s=0.010)
            sum_emp += res_ij.n_emp
            sum_exp += res_ij.n_exp
    np.testing.assert_allclose(pw.n_emp, sum_emp, atol=1e-12)
    np.testing.assert_allclose(pw.n_exp, sum_exp, atol=1e-12)
    assert pw.any_significant


def test_uea_zero_activity_edge_case_has_no_nans() -> None:
    batch = SpikeBatch(x=torch.zeros((5, 3, 200), dtype=torch.bool), dt=0.001)
    res = run_uea(batch, method="analytic_trial_by_trial", bin_width_s=0.001, window_s=0.100)
    assert np.all(res.n_emp == 0.0)
    assert np.all(res.n_exp == 0.0)
    assert np.all(res.p_values == 1.0)
    assert not res.any_significant
    assert res.n_unitary_events == 0


@pytest.mark.parametrize("method", ["analytic_trial_by_trial", "analytic_trial_average"])
def test_uea_null_false_positive_rate_controlled(method: str) -> None:
    params = GenParams(
        n_neurons=3,
        phi=1.0,
        nu=0.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name=f"uea_null_fpr_{method}",
        regime="ongoing",
        gen_params=params,
        duration_s=1.0,
        n_trials=160,
        onset_rate_hz=0.0,
    )
    alpha = 0.05
    sig_flags: list[np.ndarray] = []
    ratios: list[float] = []
    for seed in range(15):
        batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), seed))
        res = run_uea(
            batch,
            method=method,  # type: ignore[arg-type]
            bin_width_s=0.005,
            window_s=0.100,
            step_s=0.100,
            alpha=alpha,
        )
        sig_flags.append(res.significant_windows)
        ratios.append(float(res.n_emp.sum() / res.n_exp.sum()))

    emp_fpr = float(np.mean(np.concatenate(sig_flags)))
    n_total = len(sig_flags) * sig_flags[0].size
    se_fpr = math.sqrt(alpha * (1.0 - alpha) / n_total)
    total_exp = float(len(sig_flags) * 10 * 3.2)
    se_ratio = 1.0 / math.sqrt(total_exp)
    assert emp_fpr <= alpha + 3.0 * se_fpr
    assert emp_fpr > 0.01
    assert abs(float(np.mean(ratios)) - 1.0) < 4.0 * se_ratio


def test_pc3_cross_trial_gain_variability_inflates_trial_average_uea() -> None:
    base = dict(
        n_neurons=3,
        phi=1.0,
        nu=0.0,
        lambda_bar=20.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    alpha = 0.05
    n_trials = 100
    window_s = 0.100
    bin_width_s = 0.005
    n_seeds = 16

    fpr_tavg_by_cv: dict[float, float] = {}
    fpr_tbt_by_cv: dict[float, float] = {}
    for cv_g in (0.0, 0.5, 0.8):
        p = GenParams(**base, cv_g=cv_g)
        cond = Condition(
            name=f"pc3_cv_{cv_g}",
            regime="ongoing",
            gen_params=p,
            duration_s=1.0,
            n_trials=n_trials,
            onset_rate_hz=0.0,
        )
        tavg_sig = []
        tbt_sig = []
        tavg_emp = 0.0
        tavg_exp = 0.0
        for seed in range(n_seeds):
            batch, _ = generate_batch(
                cond,
                make_rngs("dev", cond.condition_hash(), seed),
                gain_mode="trial_constant",
            )
            res_avg = run_uea(
                batch,
                method="analytic_trial_average",
                bin_width_s=bin_width_s,
                window_s=window_s,
                step_s=window_s,
                alpha=alpha,
            )
            res_tbt = run_uea(
                batch,
                method="analytic_trial_by_trial",
                bin_width_s=bin_width_s,
                window_s=window_s,
                step_s=window_s,
                alpha=alpha,
            )
            tavg_sig.append(res_avg.significant_windows)
            tbt_sig.append(res_tbt.significant_windows)
            tavg_emp += float(res_avg.n_emp.sum())
            tavg_exp += float(res_avg.n_exp.sum())

        emp_fpr_avg = float(np.mean(np.concatenate(tavg_sig)))
        emp_fpr_tbt = float(np.mean(np.concatenate(tbt_sig)))
        fpr_tavg_by_cv[cv_g] = emp_fpr_avg
        fpr_tbt_by_cv[cv_g] = emp_fpr_tbt

        pred_fpr = uea_predicted_fpr_cross_trial(
            p, n_trials=n_trials, window_s=window_s, alpha=alpha, bin_width_s=bin_width_s
        )
        n_win_tot = n_seeds * 10
        se_pred = math.sqrt(max(1e-4, pred_fpr * (1.0 - pred_fpr)) / n_win_tot)
        assert abs(emp_fpr_avg - pred_fpr) < max(0.08, 4.0 * se_pred)

        pred_infl = uea_trial_average_inflation(p)
        assert abs((tavg_emp / tavg_exp) - pred_infl) < 0.25 * pred_infl
        assert emp_fpr_tbt <= alpha + 0.04

    assert fpr_tavg_by_cv[0.0] <= 0.06
    assert fpr_tavg_by_cv[0.5] > 0.15
    assert fpr_tavg_by_cv[0.8] > fpr_tavg_by_cv[0.5]


def test_fast_markov_comodulation_inflates_trial_by_trial_uea() -> None:
    params = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=0.0,
        lambda_bar=35.0,
        cv_g=0.5,
        tau_g=0.02,
        tau_s=0.3,
        dt=0.001,
    )
    cond = Condition(
        name="uea_fast_markov_tbt",
        regime="ongoing",
        gen_params=params,
        duration_s=10.0,
        n_trials=80,
        onset_rate_hz=0.0,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 21))
    res = run_uea(
        batch,
        method="analytic_trial_by_trial",
        bin_width_s=0.001,
        window_s=0.100,
        step_s=0.100,
        alpha=0.05,
    )
    emp_ratio = float(res.n_emp.sum() / res.n_exp.sum())
    pred_ratio = uea_trial_by_trial_inflation_pair(params, window_s=0.100)
    assert emp_ratio > 1.10
    assert abs(emp_ratio - pred_ratio) < 0.07


def test_uea_observer_protocol_and_vectorized_single_trial_scoring() -> None:
    params = GenParams(
        n_neurons=5,
        phi=1.0,
        nu=10.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.15,
        dt=0.001,
    )
    cond = Condition(
        name="uea_observer_check",
        regime="trial_structured",
        gen_params=params,
        duration_s=0.6,
        n_trials=10,
        lock_window_s=(0.25, 0.30),
        p_lock=1.0,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 31))

    obs = UEAObserver(method="analytic_trial_by_trial", bin_width_s=0.001, window_s=0.100)
    assert isinstance(obs, Observer)
    assert not obs.causal
    obs.fit(batch)

    pooled = obs.analyze(batch)
    assert pooled.any_significant
    assert pooled.min_p_value < 1e-4

    scores = obs.score(batch)
    assert scores.dtype == torch.float64
    assert scores.shape == (10, 600)
    assert bool(torch.isfinite(scores).all().item())
    assert float(scores[:, 250:350].mean().item()) > float(scores[:, :150].mean().item()) + 1.0

    # Verify vectorized score() matches calling score() on each trial independently.
    for r in range(3):
        single = SpikeBatch(x=batch.x[r : r + 1], dt=batch.dt, t0=batch.t0)
        torch.testing.assert_close(scores[r : r + 1], obs.score(single), atol=1e-12, rtol=1e-12)

    out = obs.score_output(batch)
    assert isinstance(out, ObserverOutput)
    assert out.observer_name == obs.name
    assert not out.causal


@pytest.mark.parametrize("method", ["analytic_trial_by_trial", "analytic_trial_average"])
@pytest.mark.parametrize("bin_width_s", [0.001, 0.005])
def test_run_pairs_uea_matches_individual_run_uea(method: str, bin_width_s: float) -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=10.0,
        lambda_bar=(12.0, 18.0, 22.0, 15.0, 25.0),
        cv_g=0.25,
        tau_g=0.1,
        tau_s=0.15,
        dt=0.001,
    )
    cond = Condition(
        name="pairs_uea_agree",
        regime="trial_structured",
        gen_params=params,
        duration_s=0.6,
        n_trials=20,
        onset_rate_hz=0.0,
        lock_window_s=(0.20, 0.25),
        p_lock=0.9,
    )
    batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 41))
    pairs = [(0, 1), (0, 4), (2, 3), (1, 3)]
    batched = run_pairs_uea(
        batch,
        pairs,
        method=method,  # type: ignore[arg-type]
        bin_width_s=bin_width_s,
        window_s=0.100,
        step_s=0.020,
        alpha=0.05,
    )
    assert batched.n_pairs == len(pairs)
    for pi, (i, j) in enumerate(pairs):
        sub = SpikeBatch(x=batch.x[:, [i, j], :], dt=batch.dt, t0=batch.t0)
        single = run_uea(
            sub,
            method=method,  # type: ignore[arg-type]
            bin_width_s=bin_width_s,
            window_s=0.100,
            step_s=0.020,
            alpha=0.05,
        )
        np.testing.assert_allclose(batched.n_emp[pi], single.n_emp, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(batched.n_exp[pi], single.n_exp, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(batched.p_values[pi], single.p_values, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(batched.significant_windows[pi], single.significant_windows)


def test_run_assembly_pairwise_uea_controls_null_and_detects_mip_large_n() -> None:
    null_params = GenParams(
        n_neurons=20,
        phi=1.0,
        nu=0.0,
        lambda_bar=20.0,
        cv_g=0.0,
        tau_g=0.1,
        tau_s=0.2,
        dt=0.001,
    )
    null_cond = Condition(
        name="assembly_uea_null_n20",
        regime="ongoing",
        gen_params=null_params,
        duration_s=2.0,
        n_trials=30,
        onset_rate_hz=0.0,
    )
    sig_wins = 0
    tot_wins = 0
    for rep in range(10):
        nb, _ = generate_batch(null_cond, make_rngs("dev", null_cond.condition_hash(), rep))
        res = run_assembly_pairwise_uea(
            nb, method="analytic_trial_by_trial", bin_width_s=0.001, window_s=0.100, step_s=0.100
        )
        sig_wins += int(res.significant_windows.sum())
        tot_wins += res.n_windows
    assert sig_wins / tot_wins <= 0.06

    mip_params = GenParams(
        n_neurons=20,
        phi=0.6,
        nu=6.0,
        lambda_bar=20.0,
        cv_g=0.25,
        tau_g=0.1,
        tau_s=0.2,
        dt=0.001,
    )
    mip_cond = Condition(
        name="assembly_uea_mip_n20",
        regime="trial_structured",
        gen_params=mip_params,
        duration_s=1.0,
        n_trials=30,
        onset_rate_hz=0.0,
        lock_window_s=(0.40, 0.45),
        p_lock=0.9,
    )
    mb, _ = generate_batch(mip_cond, make_rngs("dev", mip_cond.condition_hash(), 5))
    res_pw = run_assembly_pairwise_uea(
        mb, method="analytic_trial_by_trial", bin_width_s=0.001, window_s=0.100, step_s=0.025
    )
    res_order_n = run_uea(
        mb, method="analytic_trial_by_trial", bin_width_s=0.001, window_s=0.100, step_s=0.025
    )
    assert res_pw.any_significant
    assert float(res_order_n.n_emp.max()) == 0.0


def test_adapter_and_spike_time_isolation() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src" / "readsync"
    forbidden_libs = {"elephant", "neo", "quantities"}
    allowed_lib_files = {"uea.py", "realdata.py"}

    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if py_file.name not in allowed_lib_files:
                if isinstance(node, ast.Import):
                    roots = {alias.name.split(".")[0] for alias in node.names}
                    assert not (roots & forbidden_libs), (
                        f"{py_file.name} imports {roots & forbidden_libs}"
                    )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    root = node.module.split(".")[0]
                    assert root not in forbidden_libs, (
                        f"{py_file.name} imports from {node.module}"
                    )
            if (
                py_file.name not in {"oracle.py", "uea.py"}
                and isinstance(node, ast.ImportFrom)
                and node.module == "readsync.oracle"
            ):
                names = {a.name for a in node.names}
                assert "spike_batch_to_spike_times" not in names
