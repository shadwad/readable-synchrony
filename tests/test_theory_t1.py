"""Tests for T1 closed-form theoretical predictions against simulation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from readsync.generate import generate_batch
from readsync.seeds import make_rngs
from readsync.theory import (
    gain_moment,
    uea_expected_nexp,
    uea_predicted_fpr_cross_trial,
    uea_trial_average_inflation,
    uea_trial_by_trial_inflation_pair,
    window_gain_variance,
)
from readsync.types import Condition, GenParams


def test_gain_moment_identities() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=3.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
    )
    assert math.isclose(gain_moment(params, 0), 1.0, rel_tol=1e-12)
    assert math.isclose(gain_moment(params, 1), 1.0, rel_tol=1e-12)
    assert math.isclose(gain_moment(params, 2), 1.0 + params.cv_g**2, rel_tol=1e-12)
    assert uea_trial_average_inflation(params) == gain_moment(params, 5)
    assert gain_moment(params, 5) > gain_moment(params, 3) > gain_moment(params, 2) > 1.0


@pytest.mark.parametrize("tau_g", [0.02, 0.1, 0.5])
def test_window_gain_variance_and_tbt_inflation_match_simulation(tau_g: float) -> None:
    params = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=0.0,
        lambda_bar=40.0,
        cv_g=0.5,
        tau_g=tau_g,
        tau_s=0.3,
        dt=0.001,
    )
    window_s = 0.1
    cond = Condition(
        name=f"tbt_tau_{tau_g}",
        regime="ongoing",
        gen_params=params,
        duration_s=20.0,
        n_trials=80,
        onset_rate_hz=0.0,
    )
    batch, truth = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 101))

    gains = np.array(params.gain_levels)
    g_seq = gains[truth.Z.numpy()]
    n_win = g_seq.shape[1] // 100
    g_win = g_seq[:, : n_win * 100].reshape(cond.n_trials, n_win, 100)
    bar_g = g_win.mean(axis=2)
    emp_var_bar_g = float(np.var(bar_g))
    pred_var_bar_g = window_gain_variance(params, window_s)
    assert abs(emp_var_bar_g - pred_var_bar_g) < 0.015

    x_np = batch.x.numpy()[:, :, : n_win * 100].reshape(cond.n_trials, 2, n_win, 100)
    n_emp = (x_np[:, 0] & x_np[:, 1]).sum(axis=(0, 2)).mean()
    n_exp_tbt = (x_np[:, 0].sum(axis=2) * x_np[:, 1].sum(axis=2) / 100.0).sum(axis=0).mean()
    emp_ratio = float(n_emp / n_exp_tbt)
    pred_ratio = uea_trial_by_trial_inflation_pair(params, window_s)
    assert abs(emp_ratio - pred_ratio) < 0.045


def test_uea_predicted_fpr_cross_trial_monotonicity() -> None:
    base = dict(
        n_neurons=3,
        phi=1.0,
        nu=0.0,
        lambda_bar=20.0,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
    )
    p0 = GenParams(**base, cv_g=0.0)
    p_mid = GenParams(**base, cv_g=0.5)
    p_hi = GenParams(**base, cv_g=0.8)

    n_exp = uea_expected_nexp(p0, n_trials=100, window_s=0.1, bin_width_s=0.005)
    assert math.isclose(n_exp, 100 * 20 * (0.1**3), rel_tol=1e-12)

    fpr0 = uea_predicted_fpr_cross_trial(
        p0, n_trials=100, window_s=0.1, alpha=0.05, bin_width_s=0.005
    )
    fpr_mid = uea_predicted_fpr_cross_trial(
        p_mid, n_trials=100, window_s=0.1, alpha=0.05, bin_width_s=0.005
    )
    fpr_hi = uea_predicted_fpr_cross_trial(
        p_hi, n_trials=100, window_s=0.1, alpha=0.05, bin_width_s=0.005
    )

    assert fpr0 <= 0.05
    assert fpr_mid > 0.05
    assert fpr_hi > fpr_mid
