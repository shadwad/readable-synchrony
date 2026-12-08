"""Closed-form theoretical predictions T1-T7.

Implements:
- T1: Chance-coincidence inflation under rate co-modulation and rate-compensated episode rates.
- T2: Delay-line null bias, general-N delay moment, jitter contamination, and operating window.
- T3: Per-step log-likelihood ratio (exact and softplus threshold-linear approximation).
- T4: Scalar log-odds recursion, prior map bounds, and SRM mapping helpers.
- T5: Lorden CUSUM false-alarm rate upper bound.
- T6: Discrete-time Bernoulli-to-Poisson clipping error diagnostic.
- T7: Single-event and within-budget episode readability boundary N*(phi, p, f*).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom, poisson

from readsync.types import GenParams

# ---------------------------------------------------------------------------
# T1: Chance-coincidence inflation under rate co-modulation
# ---------------------------------------------------------------------------


def gain_moment(params: GenParams, order: int) -> float:
    """Return the exact stationary moment `E[g^order] = sum_z pi_z * g_z^order` (T1)."""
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
    """Expected pairwise chance-coincidence rate (Hz) for `|t_i - t_j| <= window_s / 2` (T1)."""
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
    """Predicted trial-averaged UEA FPR under cross-trial constant-gain variability."""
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


# ---------------------------------------------------------------------------
# T2: Delay-line null bias, general-N moment, contamination, operating window
# ---------------------------------------------------------------------------


def delay_line_stagger_moment(params: GenParams, delays_s: Sequence[float]) -> float:
    """Exact stationary gain product ``E[prod_i g_{t - d_i}]`` for staggered delays (T2)."""
    if len(delays_s) != params.n_neurons:
        raise ValueError(
            f"delays_s length ({len(delays_s)}) must match n_neurons ({params.n_neurons})"
        )
    steps = sorted(round(float(d) / params.dt) for d in delays_s)
    pi = np.asarray(params.gain_state_probs, dtype=np.float64)
    g = np.asarray(params.gain_levels, dtype=np.float64)
    p_z = np.asarray(params.gain_transition_matrix, dtype=np.float64)

    vec = pi * g
    for prev_k, cur_k in zip(steps[:-1], steps[1:], strict=True):
        delta_k = cur_k - prev_k
        if delta_k > 0:
            vec = vec @ np.linalg.matrix_power(p_z, delta_k)
        vec = vec * g
    return float(np.sum(vec))


def delay_line_pair_null_rate_hz(
    params: GenParams,
    window_s: float,
    delta_s: float,
    *,
    discrete_exact: bool = False,
) -> float:
    """Expected pairwise coincidence rate (Hz) of a delay-line null with lag ``delta_s``."""
    if window_s < 0.0:
        raise ValueError(f"window_s must be >= 0, got {window_s}")
    if delta_s < 0.0:
        raise ValueError(f"delta_s must be >= 0, got {delta_s}")
    pair_sum = _sum_rate_pairs(params)
    cv2 = params.cv_g**2

    if not discrete_exact:
        return float(window_s * pair_sum * (1.0 + cv2 * math.exp(-delta_s / params.tau_g)))

    dt = params.dt
    m = math.floor(0.5 * window_s / dt + 1e-9)
    d_steps = round(delta_s / dt)
    rho = 1.0 - dt / params.tau_g
    lags = np.arange(d_steps - m, d_steps + m + 1, dtype=np.int64)
    lag_factor = float(np.sum(1.0 + cv2 * (rho ** np.abs(lags))))
    return float(dt * pair_sum * lag_factor)


def delay_line_pair_bias_hz(
    params: GenParams,
    window_s: float,
    delta_s: float,
    *,
    discrete_exact: bool = False,
) -> float:
    """Pairwise delay-line null bias ``r_null(delta) - r_chance <= 0`` in Hz (T2)."""
    null_rate = delay_line_pair_null_rate_hz(
        params, window_s, delta_s, discrete_exact=discrete_exact
    )
    chance_rate = chance_pairwise_window_rate_hz(
        params, window_s, discrete_exact=discrete_exact
    )
    return float(null_rate - chance_rate)


def delay_line_nway_bias_rate_hz(params: GenParams, delays_s: Sequence[float]) -> float:
    """Per-bin N-way chance-coincidence bias ``r_null(delays) - r_chance`` in Hz (T2)."""
    prod_p = math.prod(rate * params.dt for rate in params.lambda_bar_tuple)
    moment_diff = delay_line_stagger_moment(params, delays_s) - gain_moment(
        params, params.n_neurons
    )
    return float((prod_p * moment_diff) / params.dt)


def delay_line_jitter_contamination(
    window_s: float,
    delta_s: float,
    jitter_sigma_s: float,
) -> float:
    """Fraction of jittered event pairs counted by a delay-line pair with lag ``delta_s`` (T2)."""
    if window_s < 0.0:
        raise ValueError(f"window_s must be >= 0, got {window_s}")
    if jitter_sigma_s < 0.0:
        raise ValueError(f"jitter_sigma_s must be >= 0, got {jitter_sigma_s}")

    half_w = 0.5 * window_s
    abs_d = abs(delta_s)
    if jitter_sigma_s == 0.0:
        return 1.0 if abs_d <= half_w + 1e-12 else 0.0

    denom = math.sqrt(2.0) * jitter_sigma_s
    return float(ndtr((half_w - abs_d) / denom) - ndtr((-half_w - abs_d) / denom))


def delay_line_grouped_contamination(
    window_s: float,
    delta_s: float,
    jitter_sigma_s: float,
    group_assignments: Sequence[int],
) -> float:
    """Average pairwise contamination across all pairs under grouped delay stagger (T2)."""
    n = len(group_assignments)
    if n < 2:
        raise ValueError(f"Need at least 2 neurons, got {n}")
    total = 0.0
    n_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            pair_delta = abs(int(group_assignments[i]) - int(group_assignments[j])) * abs(delta_s)
            total += delay_line_jitter_contamination(window_s, pair_delta, jitter_sigma_s)
            n_pairs += 1
    return float(total / n_pairs)


def delay_line_operating_window(
    params: GenParams,
    window_s: float,
    jitter_sigma_s: float = 0.0,
) -> tuple[float, float]:
    """Return ``(delta_min_s, tau_g_s)`` bounding ``w_c + 3*sqrt(2)*sigma_j <= delta << tau_g``."""
    if window_s < 0.0 or jitter_sigma_s < 0.0:
        raise ValueError("window_s and jitter_sigma_s must be >= 0")
    delta_min = window_s + 3.0 * math.sqrt(2.0) * jitter_sigma_s
    return (float(delta_min), float(params.tau_g))


# ---------------------------------------------------------------------------
# T3: Per-step log-likelihood ratio (exact and softplus approximation)
# ---------------------------------------------------------------------------


def per_step_llr_exact(
    k: int | np.ndarray,
    p: float | np.ndarray,
    q: float,
    phi: float,
    n_neurons: int,
    *,
    rate_compensation: bool = True,
) -> np.ndarray:
    """Exact per-step log-likelihood ratio ``log(P(k | S=1, p) / P(k | S=0, p))`` (T3)."""
    if n_neurons < 2:
        raise ValueError(f"n_neurons must be >= 2, got {n_neurons}")
    k_arr = np.asarray(k, dtype=np.float64)
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)

    if rate_compensation:
        q_phi = q * phi
        if q_phi >= 1.0:
            p_prime = np.zeros_like(p_arr)
        else:
            p_prime = np.clip((p_arr - q_phi) / (1.0 - q_phi), 1e-15, 1.0 - 1e-15)
    else:
        p_prime = p_arr

    ll_s0 = k_arr * np.log(p_arr) + (n_neurons - k_arr) * np.log1p(-p_arr)
    ll_e0 = k_arr * np.log(p_prime) + (n_neurons - k_arr) * np.log1p(-p_prime)

    if q <= 0.0:
        return ll_e0 - ll_s0

    if phi >= 1.0:
        ll_e1 = np.where(k_arr >= n_neurons - 1e-9, 0.0, -np.inf)
    else:
        p_ev = np.clip(phi + (1.0 - phi) * p_prime, 1e-15, 1.0 - 1e-15)
        ll_e1 = k_arr * np.log(p_ev) + (n_neurons - k_arr) * np.log1p(-p_ev)

    ll_s1 = ll_e1 if q >= 1.0 else np.logaddexp(math.log1p(-q) + ll_e0, math.log(q) + ll_e1)
    return ll_s1 - ll_s0


def llr_threshold_k_star(
    p: float | np.ndarray,
    q: float,
    phi: float,
    n_neurons: int,
) -> np.ndarray:
    """Soft coincidence threshold ``k*`` from the threshold-linear LLR approximation (T3)."""
    if not (0.0 < q <= 1.0):
        raise ValueError(f"q must lie in (0, 1], got {q}")
    if not (0.0 < phi <= 1.0):
        raise ValueError(f"phi must lie in (0, 1], got {phi}")
    if phi >= 1.0:
        return np.full_like(np.asarray(p, dtype=np.float64), float(n_neurons), dtype=np.float64)

    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    a_ratio = (phi + (1.0 - phi) * p_arr) / p_arr
    num = -(math.log(q) + n_neurons * math.log1p(-phi))
    den = np.log(a_ratio / (1.0 - phi))
    return num / den


def per_step_llr_softplus(
    k: int | np.ndarray,
    p: float | np.ndarray,
    q: float,
    phi: float,
    n_neurons: int,
    *,
    include_negative_drift: bool = False,
) -> np.ndarray:
    """Threshold-linear softplus approximation to the per-step LLR (T3; valid when q*phi << p)."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must lie in (0, 1), got {q}")
    if not (0.0 < phi < 1.0):
        raise ValueError(f"softplus approximation requires 0 < phi < 1, got {phi}")

    k_arr = np.asarray(k, dtype=np.float64)
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    a_ratio = (phi + (1.0 - phi) * p_arr) / p_arr
    log_q_term = math.log(q / (1.0 - q)) if include_negative_drift else math.log(q)
    arg = k_arr * np.log(a_ratio / (1.0 - phi)) + n_neurons * math.log1p(-phi) + log_q_term
    val = np.logaddexp(0.0, arg)
    if include_negative_drift:
        val = val + math.log1p(-q)
    return val


# ---------------------------------------------------------------------------
# T4: Scalar log-odds recursion & bounds
# ---------------------------------------------------------------------------


def log_odds_bounds(a: float, b: float) -> tuple[float, float]:
    """Return ``(floor, ceiling)`` saturation bounds of the Markov prior map ``f(Lambda)`` (T4)."""
    if not (0.0 <= a < 1.0) or not (0.0 < b < 1.0):
        raise ValueError(f"Expected a in [0, 1) and b in (0, 1), got a={a}, b={b}")
    floor = -math.inf if a == 0.0 else math.log(a / (1.0 - a))
    ceil = math.log((1.0 - b) / b)
    return (floor, ceil)


def log_odds_prior_map(
    lam: float | np.ndarray,
    a: float,
    b: float,
) -> np.ndarray:
    """Evaluate ``f(Lambda) = log((e^Lambda (1 - b) + a) / (e^Lambda b + (1 - a)))`` stably (T4)."""
    lam_arr = np.asarray(lam, dtype=np.float64)
    if a <= 0.0:
        num = lam_arr + math.log1p(-b)
    else:
        num = np.logaddexp(lam_arr + math.log1p(-b), math.log(a))
    den = np.logaddexp(lam_arr + math.log(b), math.log1p(-a))
    return num - den


def scalar_log_odds_filter(
    llr: np.ndarray,
    a: float | np.ndarray,
    b: float,
    lam0: float,
) -> np.ndarray:
    """Run the exact scalar log-odds recursion ``Lambda_t = l_t + f(Lambda_{t-1})`` (T4)."""
    llr_np = np.asarray(llr, dtype=np.float64)
    squeeze = llr_np.ndim == 1
    if squeeze:
        llr_2d = llr_np[None, :]
    elif llr_np.ndim == 2:
        llr_2d = llr_np
    else:
        raise ValueError(f"llr must be 1D or 2D, got shape {llr_np.shape}")

    n_trials, n_steps = llr_2d.shape
    a_arr = np.asarray(a, dtype=np.float64)
    is_scalar_a = a_arr.ndim == 0

    out = np.empty((n_trials, n_steps), dtype=np.float64)
    if n_steps == 0:
        return out[0] if squeeze else out

    out[:, 0] = llr_2d[:, 0] + float(lam0)
    for t in range(1, n_steps):
        a_t = float(a_arr) if is_scalar_a else float(a_arr[t])
        out[:, t] = llr_2d[:, t] + log_odds_prior_map(out[:, t - 1], a_t, b)
    return out[0] if squeeze else out


# ---------------------------------------------------------------------------
# T5: Lorden CUSUM false-alarm control bound
# ---------------------------------------------------------------------------


def lorden_far_upper_bound_hz(threshold_llr: float, dt: float) -> float:
    """Upper bound ``FAR <= exp(-h) / dt`` (Hz) for CUSUM threshold ``h`` (T5)."""
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if threshold_llr < 0.0:
        return 1.0 / dt
    return float(math.exp(-threshold_llr) / dt)


def lorden_threshold_for_far(target_far_hz: float, dt: float) -> float:
    """Minimum CUSUM threshold ``h = -log(target_far_hz * dt)`` for ``FAR <= target`` (T5)."""
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if target_far_hz <= 0.0:
        raise ValueError(f"target_far_hz must be > 0, got {target_far_hz}")
    prod = target_far_hz * dt
    if prod >= 1.0:
        return 0.0
    return float(-math.log(prod))


# ---------------------------------------------------------------------------
# T6: Discrete-time clipping error diagnostic
# ---------------------------------------------------------------------------


def discretization_clipping_error(params: GenParams) -> float:
    """Worst-case relative single-bin Bernoulli-vs-Poisson error ``(p - (1 - e^-p)) / p`` (T6)."""
    g_max = max(params.gain_levels)
    p_max = max(params.lambda_bar_tuple) * g_max * params.dt
    if p_max <= 0.0:
        return 0.0
    p_pois = -math.expm1(-p_max)
    return float((p_max - p_pois) / p_max)


# ---------------------------------------------------------------------------
# T7: Single-event and within-budget episode readability boundary
# ---------------------------------------------------------------------------


def _gain_distribution(
    cv_g: float,
    gain_state_probs: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    pi_1, pi_2 = gain_state_probs
    if pi_1 <= 0.0 or pi_2 <= 0.0 or not math.isclose(pi_1 + pi_2, 1.0, rel_tol=1e-9):
        raise ValueError(f"gain_state_probs must be positive and sum to 1, got {gain_state_probs}")
    g_1 = 1.0 - float(cv_g) * math.sqrt(pi_2 / pi_1)
    g_2 = 1.0 + float(cv_g) * math.sqrt(pi_1 / pi_2)
    if g_1 < 0.0:
        raise ValueError(f"cv_g={cv_g} yields negative low gain g_1={g_1:.4f}")
    return (pi_1, pi_2), (g_1, g_2)


def single_event_threshold_m_star(
    n_neurons: int,
    lambda_bar_hz: float,
    dt: float,
    target_far_hz: float,
    *,
    cv_g: float = 0.0,
    gain_state_probs: tuple[float, float] = (0.8, 0.2),
) -> int | None:
    """Smallest integer coincidence threshold ``m* in [1, N]`` with null step FAR <= ``f* * dt``."""
    if n_neurons < 2:
        raise ValueError(f"n_neurons must be >= 2, got {n_neurons}")
    if lambda_bar_hz <= 0.0 or dt <= 0.0 or target_far_hz <= 0.0:
        raise ValueError("lambda_bar_hz, dt, and target_far_hz must be > 0")

    pi, gains = _gain_distribution(cv_g, gain_state_probs)
    p_states = [min(1.0, lambda_bar_hz * g * dt) for g in gains]
    alpha_step = target_far_hz * dt

    for m in range(1, n_neurons + 1):
        tail = sum(
            pi_z * float(binom.sf(m - 1, n_neurons, p_z))
            for pi_z, p_z in zip(pi, p_states, strict=True)
        )
        if tail <= alpha_step:
            return m
    return None


def single_event_readability_pd(
    n_neurons: int,
    phi: float,
    lambda_bar_hz: float,
    dt: float,
    target_far_hz: float,
    *,
    cv_g: float = 0.0,
    gain_state_probs: tuple[float, float] = (0.8, 0.2),
    nu_hz: float = 0.0,
    rate_compensation: bool = True,
    pure_participation_bound: bool = False,
) -> float:
    """Single-event detection probability ``P_D^(1)(N)`` at null-calibrated threshold ``m*``."""
    if not (0.0 < phi <= 1.0):
        raise ValueError(f"phi must be in (0, 1], got {phi}")
    m_star = single_event_threshold_m_star(
        n_neurons,
        lambda_bar_hz,
        dt,
        target_far_hz,
        cv_g=cv_g,
        gain_state_probs=gain_state_probs,
    )
    if m_star is None:
        return 0.0
    if pure_participation_bound:
        return float(binom.sf(m_star - 1, n_neurons, phi))

    pi, gains = _gain_distribution(cv_g, gain_state_probs)
    q_phi = float(nu_hz) * dt * phi
    pd = 0.0
    for pi_z, g_z in zip(pi, gains, strict=True):
        p_z = min(1.0, lambda_bar_hz * g_z * dt)
        if rate_compensation and q_phi > 0.0:
            p_prime = 0.0 if q_phi >= 1.0 else min(1.0, max(0.0, (p_z - q_phi) / (1.0 - q_phi)))
        else:
            p_prime = p_z
        p_ev = min(1.0, phi + (1.0 - phi) * p_prime)
        pd += pi_z * float(binom.sf(m_star - 1, n_neurons, p_ev))
    return float(pd)


def episode_readability_pd(
    params: GenParams,
    *,
    target_far_hz: float = 0.1,
    latency_budget_s: float = 0.100,
    pure_participation_bound: bool = False,
) -> float:
    """Closed-form competing-risk episode detection bound ``P_D^{(ep)}`` within ``L*`` (T7)."""
    if params.nu <= 0.0 or latency_budget_s <= 0.0:
        return 0.0
    mean_lam = float(np.mean(params.lambda_bar_tuple))
    pd_single = single_event_readability_pd(
        params.n_neurons,
        params.phi,
        mean_lam,
        params.dt,
        target_far_hz,
        cv_g=params.cv_g,
        gain_state_probs=params.gain_state_probs,
        nu_hz=params.nu,
        rate_compensation=params.rate_compensation,
        pure_participation_bound=pure_participation_bound,
    )
    r_det = params.nu * pd_single
    if r_det <= 0.0:
        return 0.0
    r_off = 1.0 / params.tau_s
    r_tot = r_det + r_off
    return float((r_det / r_tot) * (-math.expm1(-r_tot * latency_budget_s)))


def readability_boundary_n_star(
    phi: float,
    lambda_bar_hz: float,
    dt: float,
    target_far_hz: float,
    *,
    min_pd: float = 0.5,
    cv_g: float = 0.0,
    gain_state_probs: tuple[float, float] = (0.8, 0.2),
    max_n: int = 200,
    pure_participation_bound: bool = True,
) -> int | None:
    """Smallest ``N*(phi, p, f*)`` satisfying ``m* <= N*phi`` and ``P_D^(1) >= min_pd`` (T7)."""
    if not (0.0 < phi <= 1.0):
        raise ValueError(f"phi must be in (0, 1], got {phi}")
    if not (0.0 < min_pd <= 1.0):
        raise ValueError(f"min_pd must be in (0, 1], got {min_pd}")
    if max_n < 2:
        raise ValueError(f"max_n must be >= 2, got {max_n}")

    for n in range(2, max_n + 1):
        m_star = single_event_threshold_m_star(
            n, lambda_bar_hz, dt, target_far_hz, cv_g=cv_g, gain_state_probs=gain_state_probs
        )
        if m_star is None or m_star > n * phi + 1e-12:
            continue
        pd = single_event_readability_pd(
            n,
            phi,
            lambda_bar_hz,
            dt,
            target_far_hz,
            cv_g=cv_g,
            gain_state_probs=gain_state_probs,
            pure_participation_bound=pure_participation_bound,
        )
        if pd >= min_pd:
            return n
    return None
