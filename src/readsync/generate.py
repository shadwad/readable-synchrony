"""HMM-MIP spike-train generator and model-mismatch variants.

Implements the discrete-time Markov-modulated Single/Multiple Interaction Process (SIP/MIP)
with rate compensation (default on), supporting both ``ongoing`` and ``trial_structured``
regimes as well as robustness variants (event jitter, refractory and gamma-ISI backgrounds,
heterogeneous gain exponents, trial-locked gain, and log-normal Ornstein-Uhlenbeck gain).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch

from readsync.seeds import RNGHandles
from readsync.types import Condition, GenParams, SpikeBatch, Truth

GainMode = Literal["markov", "trial_constant", "trial_locked", "ou_lognormal"]
BackgroundMode = Literal["poisson", "refractory", "gamma"]


def synchrony_onset_probabilities(condition: Condition) -> tuple[float, np.ndarray]:
    """Return initial probability `P(S_0 = 1)` and per-step onset array `a_t` of shape `[T]`.

    For ``ongoing`` trials, `a_t` is constant (`onset_rate_hz * dt`) and `S_0` starts at its
    stationary probability `a / (a + b)`. For ``trial_structured`` trials, `a_t` is elevated
    inside `lock_window_s` so the cumulative onset probability across the window matches `p_lock`.
    """
    params = condition.gen_params
    n_steps = condition.n_steps
    dt = params.dt
    b = dt / params.tau_s
    a_base = float(condition.onset_rate_hz or 0.0) * dt

    a_t = np.full(n_steps, a_base, dtype=np.float64)
    p_s0 = a_base / (a_base + b) if (a_base + b) > 0.0 and a_base > 0.0 else 0.0

    if condition.regime == "trial_structured":
        assert condition.lock_window_s is not None and condition.p_lock is not None
        i0 = max(0, min(n_steps, round(condition.lock_window_s[0] / dt)))
        i1 = max(i0 + 1, min(n_steps, round(condition.lock_window_s[1] / dt)))
        p_lock = condition.p_lock

        if i0 == 0:
            # Step 0 uses p_s0 rather than a_t[0]; distribute p_lock over transitions in [1, i1).
            n_trans = i1 - 1
            if n_trans <= 0:
                p_s0 = max(p_s0, p_lock)
            elif p_lock >= 1.0:
                a_t[1:i1] = 1.0
            elif p_lock > 0.0:
                a_lock = 1.0 - (1.0 - p_lock) ** (1.0 / n_trans)
                a_t[1:i1] = max(a_base, a_lock)
        else:
            width = i1 - i0
            if p_lock >= 1.0:
                a_lock = 1.0
            elif p_lock <= 0.0:
                a_lock = a_base
            else:
                a_lock = 1.0 - (1.0 - p_lock) ** (1.0 / width)
            a_t[i0:i1] = max(a_base, a_lock)

    return p_s0, a_t


def _sample_two_state_chain(
    n_trials: int,
    n_steps: int,
    p_init_1: float,
    p01: float | np.ndarray,
    p10: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a binary `{0, 1}` Markov chain of shape `[n_trials, n_steps]`."""
    states = np.zeros((n_trials, n_steps), dtype=np.int8)
    u = rng.random((n_trials, n_steps))
    states[:, 0] = (u[:, 0] < p_init_1).astype(np.int8)

    p11 = 1.0 - p10
    is_scalar_p01 = np.ndim(p01) == 0

    if n_trials == 1:
        u_list = u[0].tolist()
        s_list = [int(states[0, 0])] + [0] * (n_steps - 1)
        s = s_list[0]
        if is_scalar_p01:
            p01_val = float(p01)
            for t in range(1, n_steps):
                thresh = p01_val if s == 0 else p11
                s = 1 if u_list[t] < thresh else 0
                s_list[t] = s
        else:
            p01_arr = np.asarray(p01, dtype=np.float64).tolist()
            for t in range(1, n_steps):
                thresh = p01_arr[t] if s == 0 else p11
                s = 1 if u_list[t] < thresh else 0
                s_list[t] = s
        states[0] = np.asarray(s_list, dtype=np.int8)
        return states

    cur = states[:, 0]
    if is_scalar_p01:
        p01_val = float(p01)
        for t in range(1, n_steps):
            thresh = np.where(cur == 0, p01_val, p11)
            cur = (u[:, t] < thresh).astype(np.int8)
            states[:, t] = cur
    else:
        p01_arr = np.asarray(p01, dtype=np.float64)
        for t in range(1, n_steps):
            thresh = np.where(cur == 0, p01_arr[t], p11)
            cur = (u[:, t] < thresh).astype(np.int8)
            states[:, t] = cur
    return states


def _sample_ou_lognormal_gain(
    n_trials: int,
    n_steps: int,
    cv_g: float,
    tau_g: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample stationary log-normal Ornstein-Uhlenbeck gain ``[n_trials, n_steps]``.

    Normalized so ``E[g_t] = 1``, ``Var(g_t) = cv_g^2``, and log-gain correlation decays as
    ``exp(-|k| * dt / tau_g)``.
    """
    if cv_g <= 0.0:
        return np.ones((n_trials, n_steps), dtype=np.float64)

    sigma2 = math.log1p(cv_g * cv_g)
    sigma = math.sqrt(sigma2)
    mu = -0.5 * sigma2
    phi_ou = math.exp(-dt / tau_g)
    innov_sd = sigma * math.sqrt(max(0.0, 1.0 - phi_ou * phi_ou))

    eps = rng.normal(0.0, 1.0, size=(n_trials, n_steps))
    y = np.empty((n_trials, n_steps), dtype=np.float64)
    y[:, 0] = mu + sigma * eps[:, 0]

    if n_trials == 1:
        y_list = [float(y[0, 0])] + [0.0] * (n_steps - 1)
        e_list = eps[0].tolist()
        cur_val = y_list[0]
        drift = mu * (1.0 - phi_ou)
        for t in range(1, n_steps):
            cur_val = drift + phi_ou * cur_val + innov_sd * e_list[t]
            y_list[t] = cur_val
        y[0] = np.asarray(y_list, dtype=np.float64)
    else:
        cur = y[:, 0]
        drift = mu * (1.0 - phi_ou)
        for t in range(1, n_steps):
            cur = drift + phi_ou * cur + innov_sd * eps[:, t]
            y[:, t] = cur

    return np.exp(y)


def _sample_refractory_background(
    p_tilde: np.ndarray,
    refrac_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample background spikes with absolute refractoriness preserving marginal rates."""
    if refrac_steps <= 0:
        return rng.random(p_tilde.shape) < p_tilde

    # For a renewal process with absolute dead time d, hazard p/(1 - p*d) preserves mean rate.
    p_haz = np.clip(p_tilde / np.maximum(1e-6, 1.0 - p_tilde * refrac_steps), 0.0, 1.0)
    u = rng.random(p_tilde.shape)
    n_trials, n_neurons, n_steps = p_tilde.shape
    spikes = np.zeros((n_trials, n_neurons, n_steps), dtype=np.bool_)
    cooldown = np.zeros((n_trials, n_neurons), dtype=np.int64)

    for t in range(n_steps):
        eligible = cooldown == 0
        fired = eligible & (u[:, :, t] < p_haz[:, :, t])
        spikes[:, :, t] = fired
        cooldown = np.where(fired, refrac_steps, np.maximum(0, cooldown - 1))
    return spikes


def _sample_gamma_background(
    p_tilde: np.ndarray,
    gamma_shape: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample renewal gamma-ISI background spikes via time-rescaling in operational time.

    Each neuron's operational time ``Lambda(t) = sum_{u<=t} p_tilde[u]`` drives a stationary
    renewal process with ``Gamma(shape=gamma_shape, scale=1/gamma_shape)`` intervals.
    """
    n_trials, n_neurons, n_steps = p_tilde.shape
    spikes = np.zeros((n_trials, n_neurons, n_steps), dtype=np.bool_)
    cum_lambda = np.cumsum(p_tilde, axis=2)  # [R, N, T]
    scale = 1.0 / gamma_shape

    for r in range(n_trials):
        for i in range(n_neurons):
            total_l = float(cum_lambda[r, i, -1])
            if total_l <= 0.0:
                continue
            # Start from an approximately stationary renewal phase via short burn-in.
            n_draw = max(16, int(math.ceil(total_l * 1.6)) + 12)
            burn = 5.0
            t_op_list: list[np.ndarray] = []
            cur_t = -burn
            while cur_t < total_l:
                isis = rng.gamma(gamma_shape, scale, size=n_draw)
                ts = cur_t + np.cumsum(isis)
                t_op_list.append(ts)
                cur_t = float(ts[-1])
            all_t = np.concatenate(t_op_list)
            valid_t = all_t[(all_t > 0.0) & (all_t <= total_l)]
            if valid_t.size == 0:
                continue
            idx = np.searchsorted(cum_lambda[r, i], valid_t, side="left")
            idx = idx[idx < n_steps]
            spikes[r, i, idx] = True
    return spikes


def _apply_event_jitter(
    participating: np.ndarray,
    jitter_sigma_s: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Displace each participating spike independently by round(N(0, sigma_j^2) / dt)."""
    _, _, n_steps = participating.shape
    trials_idx, neurons_idx, times_idx = np.nonzero(participating)
    if trials_idx.size == 0:
        return participating.copy()

    shifts = np.rint(rng.normal(0.0, jitter_sigma_s / dt, size=trials_idx.size)).astype(np.int64)
    new_times = times_idx + shifts
    valid = (new_times >= 0) & (new_times < n_steps)

    out = np.zeros_like(participating)
    out[trials_idx[valid], neurons_idx[valid], new_times[valid]] = True
    return out


def generate_from_params(
    params: GenParams,
    n_trials: int,
    n_steps: int,
    rng: np.random.Generator,
    *,
    p_s0: float = 0.0,
    a_t: float | np.ndarray = 0.0,
    gain_mode: GainMode = "markov",
    jitter_sigma_s: float = 0.0,
    background_mode: BackgroundMode = "poisson",
    refractory_s: float = 0.002,
    gamma_shape: float = 3.0,
    gain_exponents: Sequence[float] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[SpikeBatch, Truth]:
    """Generate a `(SpikeBatch, Truth)` pair directly from `GenParams` and onset schedule."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if jitter_sigma_s < 0.0:
        raise ValueError(f"jitter_sigma_s must be >= 0, got {jitter_sigma_s}")
    if background_mode == "refractory" and refractory_s < 0.0:
        raise ValueError(f"refractory_s must be >= 0, got {refractory_s}")
    if background_mode == "gamma" and gamma_shape <= 0.0:
        raise ValueError(f"gamma_shape must be > 0, got {gamma_shape}")
    if gain_exponents is not None and len(gain_exponents) != params.n_neurons:
        raise ValueError(
            f"gain_exponents length ({len(gain_exponents)}) must match n_neurons "
            f"({params.n_neurons})"
        )

    pi_0, pi_1 = params.gain_state_probs
    p_z_mat = params.gain_transition_matrix
    p_z01 = p_z_mat[0][1]
    p_z10 = p_z_mat[1][0]
    gains_lut = np.asarray(params.gain_levels, dtype=np.float64)

    if gain_mode == "markov":
        z_arr = _sample_two_state_chain(n_trials, n_steps, pi_1, p_z01, p_z10, rng)
        g_arr = gains_lut[z_arr]  # [R, T]
    elif gain_mode == "trial_constant":
        z0 = (rng.random((n_trials, 1)) < pi_1).astype(np.int8)
        z_arr = np.broadcast_to(z0, (n_trials, n_steps)).copy()
        g_arr = gains_lut[z_arr]
    elif gain_mode == "trial_locked":
        z_shared = _sample_two_state_chain(1, n_steps, pi_1, p_z01, p_z10, rng)
        z_arr = np.broadcast_to(z_shared, (n_trials, n_steps)).copy()
        g_arr = gains_lut[z_arr]
    elif gain_mode == "ou_lognormal":
        g_arr = _sample_ou_lognormal_gain(
            n_trials, n_steps, params.cv_g, params.tau_g, params.dt, rng
        )
        # Map continuous gain to the nearest discrete nominal state for O2* reference.
        z_arr = (np.abs(g_arr - gains_lut[1]) < np.abs(g_arr - gains_lut[0])).astype(np.int8)
    else:
        raise ValueError(
            f"Unknown gain_mode {gain_mode!r}; expected one of "
            "('markov', 'trial_constant', 'trial_locked', 'ou_lognormal')"
        )

    b_s = params.dt / params.tau_s
    s_arr = _sample_two_state_chain(n_trials, n_steps, p_s0, a_t, b_s, rng)
    s_bool = s_arr.astype(bool)

    q = params.nu * params.dt
    event_mask = s_bool & (rng.random((n_trials, n_steps)) < q)

    participating = event_mask[:, None, :] & (
        rng.random((n_trials, params.n_neurons, n_steps)) < params.phi
    )

    lambdas = np.asarray(params.lambda_bar_tuple, dtype=np.float64)[None, :, None]
    if gain_exponents is None:
        g_per_neuron = g_arr[:, None, :]
    else:
        exps = np.asarray(gain_exponents, dtype=np.float64)[None, :, None]
        g_per_neuron = np.power(np.maximum(g_arr[:, None, :], 0.0), exps)
    p_bg = np.clip(lambdas * g_per_neuron * params.dt, 0.0, 1.0)

    if params.rate_compensation:
        q_phi = q * params.phi
        if q_phi >= 1.0:
            p_comp = np.zeros_like(p_bg)
        else:
            p_comp = np.clip((p_bg - q_phi) / (1.0 - q_phi), 0.0, 1.0)
        p_tilde = np.where(s_bool[:, None, :], p_comp, p_bg)
    else:
        p_tilde = p_bg

    if background_mode == "poisson":
        background = rng.random((n_trials, params.n_neurons, n_steps)) < p_tilde
    elif background_mode == "refractory":
        refrac_steps = round(refractory_s / params.dt)
        background = _sample_refractory_background(p_tilde, refrac_steps, rng)
    elif background_mode == "gamma":
        background = _sample_gamma_background(p_tilde, gamma_shape, rng)
    else:
        raise ValueError(
            f"Unknown background_mode {background_mode!r}; expected 'poisson', 'refractory', "
            "or 'gamma'"
        )

    if jitter_sigma_s > 0.0:
        participating_spikes = _apply_event_jitter(participating, jitter_sigma_s, params.dt, rng)
    else:
        participating_spikes = participating

    spikes = background | participating_spikes

    batch = SpikeBatch(
        x=torch.from_numpy(spikes).to(device=device),
        dt=params.dt,
    )
    truth = Truth(
        S=torch.from_numpy(s_bool).to(device=device),
        Z=torch.from_numpy(z_arr).to(device=device),
        event_mask=torch.from_numpy(event_mask).to(device=device),
    )
    return batch, truth


def generate_batch(
    condition: Condition,
    rngs: RNGHandles,
    *,
    gain_mode: GainMode = "markov",
    jitter_sigma_s: float = 0.0,
    background_mode: BackgroundMode = "poisson",
    refractory_s: float = 0.002,
    gamma_shape: float = 3.0,
    gain_exponents: Sequence[float] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[SpikeBatch, Truth]:
    """Generate a deterministic `(SpikeBatch, Truth)` for a `Condition` and `RNGHandles`."""
    p_s0, a_t = synchrony_onset_probabilities(condition)
    return generate_from_params(
        params=condition.gen_params,
        n_trials=condition.n_trials,
        n_steps=condition.n_steps,
        rng=rngs.numpy_rng,
        p_s0=p_s0,
        a_t=a_t,
        gain_mode=gain_mode,
        jitter_sigma_s=jitter_sigma_s,
        background_mode=background_mode,
        refractory_s=refractory_s,
        gamma_shape=gamma_shape,
        gain_exponents=gain_exponents,
        device=device,
    )
