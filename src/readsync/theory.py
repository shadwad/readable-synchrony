"""Closed-form theoretical predictions (T1: chance-coincidence inflation)."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom, poisson

from readsync.types import GenParams


def gain_moment(params: GenParams, order: int) -> float:
    """Return the exact stationary moment `E[g^order] = sum_z pi_z * g_z^order` (T1).

    For ``order == N``, this equals the chance-coincidence inflation factor `I_N` for N-way
    coincidences relative to constant firing rates (`cv_g == 0`).
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    pi = params.gain_state_probs
    gains = params.gain_levels
    return float(sum(p * (g**order) for p, g in zip(pi, gains, strict=True)))


def chance_nway_prob_per_bin(params: GenParams) -> float:
    """Exact per-bin N-way chance-coincidence probability `I_N * prod_i (lambda_bar_i * dt)`."""
    prod_p = math.prod(rate * params.dt for rate in params.lambda_bar_tuple)
    return gain_moment(params, params.n_neurons) * prod_p


def chance_nway_bin_rate_hz(params: GenParams) -> float:
    """Expected N-way chance-coincidence rate (Hz) in discrete bins of width `params.dt` (T1)."""
    return chance_nway_prob_per_bin(params) / params.dt


def _sum_rate_pairs(params: GenParams) -> float:
    """Return `sum_{i < j} lambda_bar_i * lambda_bar_j` in Hz^2."""
    rates = params.lambda_bar_tuple
    total_sum = sum(rates)
    sum_sq = sum(r * r for r in rates)
    return 0.5 * (total_sum * total_sum - sum_sq)


def chance_pairwise_bin_rate_hz(params: GenParams) -> float:
    """Expected total pairwise within-bin chance-coincidence rate (Hz) across all pairs (T1)."""
    return params.dt * _sum_rate_pairs(params) * gain_moment(params, 2)


def chance_pairwise_window_rate_hz(
    params: GenParams,
    window_s: float,
    *,
    discrete_exact: bool = False,
) -> float:
    """Expected pairwise chance-coincidence rate (Hz) for `|t_i - t_j| <= window_s / 2` (T1).

    When ``discrete_exact=False`` (default), returns the continuous-time limit
    `window_s * (1 + cv_g^2) * sum_{i<j} lambda_bar_i * lambda_bar_j`.
    When ``discrete_exact=True``, accounts for the discrete grid of step `params.dt`
    with half-window `m = floor(window_s / (2 * dt))` and Markov correlation `rho^|k|`.
    """
    if window_s < 0.0:
        raise ValueError(f"window_s must be >= 0, got {window_s}")
    pair_sum = _sum_rate_pairs(params)
    if not discrete_exact:
        return window_s * pair_sum * (1.0 + params.cv_g**2)

    dt = params.dt
    m = math.floor(0.5 * window_s / dt + 1e-9)
    rho = 1.0 - dt / params.tau_g
    cv2 = params.cv_g**2
    lag_factor = 1.0 + cv2
    if m > 0:
        ks = np.arange(1, m + 1, dtype=np.float64)
        lag_factor += 2.0 * float(np.sum(1.0 + cv2 * (rho**ks)))
    return dt * pair_sum * lag_factor


def episode_nway_prob_per_bin(params: GenParams) -> float:
    """Exact per-bin N-way coincidence probability during an active episode (`S_t = 1`)."""
    q = params.nu * params.dt
    phi = params.phi
    q_phi = q * phi
    rates = params.lambda_bar_tuple
    pi = params.gain_state_probs
    gains = params.gain_levels

    prob = 0.0
    for pi_z, g_z in zip(pi, gains, strict=True):
        p_bg = [r * g_z * params.dt for r in rates]
        if params.rate_compensation:
            p_tilde = [
                0.0 if q_phi >= 1.0 else min(1.0, max(0.0, (p - q_phi) / (1.0 - q_phi)))
                for p in p_bg
            ]
        else:
            p_tilde = p_bg

        p_no_event = math.prod(p_tilde)
        p_event = math.prod(phi + (1.0 - phi) * p for p in p_tilde)
        prob += pi_z * ((1.0 - q) * p_no_event + q * p_event)
    return float(prob)


def episode_pairwise_bin_rate_hz(params: GenParams) -> float:
    """Exact total pairwise within-bin coincidence rate (Hz) during an active episode (`S_t=1`)."""
    q = params.nu * params.dt
    phi = params.phi
    q_phi = q * phi
    rates = params.lambda_bar_tuple
    n = params.n_neurons
    pi = params.gain_state_probs
    gains = params.gain_levels

    prob_pair_sum = 0.0
    for pi_z, g_z in zip(pi, gains, strict=True):
        p_bg = [r * g_z * params.dt for r in rates]
        if params.rate_compensation:
            cov_factor = q * (1.0 - q) * (phi**2) / ((1.0 - q_phi) ** 2) if q_phi < 1.0 else 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    p_ij = p_bg[i] * p_bg[j] + cov_factor * (1.0 - p_bg[i]) * (1.0 - p_bg[j])
                    prob_pair_sum += pi_z * p_ij
        else:
            for i in range(n):
                for j in range(i + 1, n):
                    p_no = p_bg[i] * p_bg[j]
                    p_ev = (phi + (1.0 - phi) * p_bg[i]) * (phi + (1.0 - phi) * p_bg[j])
                    prob_pair_sum += pi_z * ((1.0 - q) * p_no + q * p_ev)
    return float(prob_pair_sum / params.dt)


def window_gain_variance(params: GenParams, window_s: float) -> float:
    """Exact variance `Var(bar_g_w)` of the window-averaged Markov gain over `window_s`."""
    if window_s <= 0.0:
        raise ValueError(f"window_s must be > 0, got {window_s}")
    m = max(1, round(window_s / params.dt))
    if params.cv_g == 0.0:
        return 0.0
    if m == 1:
        return float(params.cv_g**2)

    rho = 1.0 - params.dt / params.tau_g
    ks = np.arange(1, m, dtype=np.float64)
    corr_sum = m + 2.0 * float(np.sum((m - ks) * (rho**ks)))
    return float((params.cv_g**2) * corr_sum / (m * m))


def uea_trial_average_inflation(params: GenParams) -> float:
    """Predicted inflation `E[n_emp] / E[n_exp]` for trial-averaged UEA (T1)."""
    return gain_moment(params, params.n_neurons)


def uea_trial_by_trial_inflation_pair(params: GenParams, window_s: float) -> float:
    """Predicted inflation `E[n_emp] / E[n_exp]` for pairwise trial-by-trial UEA (T1)."""
    if params.n_neurons != 2:
        raise ValueError(
            f"Exact closed-form trial-by-trial UEA inflation is defined for N=2, "
            f"got n_neurons={params.n_neurons}"
        )
    var_bar_g = window_gain_variance(params, window_s)
    return float((1.0 + params.cv_g**2) / (1.0 + var_bar_g))


def uea_expected_nexp(
    params: GenParams,
    n_trials: int,
    window_s: float,
    *,
    bin_width_s: float | None = None,
) -> float:
    """Baseline Poisson expectation `n_exp` in a UEA window assuming constant rates (`g=1`)."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if window_s <= 0.0:
        raise ValueError(f"window_s must be > 0, got {window_s}")
    wb = params.dt if bin_width_s is None else float(bin_width_s)
    if wb <= 0.0:
        raise ValueError(f"bin_width_s must be > 0, got {wb}")
    n_bins_per_trial = window_s / wb
    p_const = math.prod(rate * wb for rate in params.lambda_bar_tuple)
    return float(n_trials * n_bins_per_trial * p_const)


def uea_predicted_fpr_cross_trial(
    params: GenParams,
    n_trials: int,
    window_s: float,
    *,
    alpha: float = 0.05,
    bin_width_s: float | None = None,
) -> float:
    """Predicted trial-averaged UEA false-positive rate under cross-trial constant-gain variability.

    Models `N_1 ~ Bin(n_trials, pi_1)` high-gain trials in the window and evaluates the exact
    Binomial-Poisson mixture tail probability against the nominal Poisson(n_exp) alpha threshold.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    wb = params.dt if bin_width_s is None else float(bin_width_s)
    n_bins = window_s / wb
    n_exp = uea_expected_nexp(params, n_trials, window_s, bin_width_s=wb)
    if n_exp <= 0.0:
        return 0.0

    k_crit = int(poisson.isf(alpha, n_exp)) + 1
    while k_crit > 0 and float(poisson.sf(k_crit - 1, n_exp)) >= alpha:
        k_crit += 1

    pi_0, pi_1 = params.gain_state_probs
    g_0, g_1 = params.gain_levels
    p_0 = math.prod(min(1.0, rate * g_0 * wb) for rate in params.lambda_bar_tuple)
    p_1 = math.prod(min(1.0, rate * g_1 * wb) for rate in params.lambda_bar_tuple)

    n1_vals = np.arange(n_trials + 1)
    weights = binom.pmf(n1_vals, n_trials, pi_1)
    means = ((n_trials - n1_vals) * p_0 + n1_vals * p_1) * n_bins
    tail_probs = poisson.sf(k_crit - 1, means)
    return float(np.sum(weights * tail_probs))
