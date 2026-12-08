"""Spike Response Model primitives: kernels, causal delays, escape noise, and leaky integration."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import scipy.signal
import torch
import torch.nn.functional as F

_CLAMP_SCAN_BLOCK_SIZE = 64


def exponential_kernel(
    tau_s: float,
    dt: float,
    *,
    n_taps: int | None = None,
    normalize: bool = False,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return causal discrete exponential kernel ``exp(-k * dt / tau_s)`` for ``k >= 0``."""
    if tau_s <= 0.0:
        raise ValueError(f"tau_s must be > 0, got {tau_s}")
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if n_taps is None:
        n_taps = max(1, math.ceil(10.0 * tau_s / dt) + 1)
    if n_taps < 1:
        raise ValueError(f"n_taps must be >= 1, got {n_taps}")

    k = torch.arange(n_taps, dtype=dtype, device=device)
    kernel = torch.exp(-k * (dt / tau_s))
    if normalize:
        kernel = kernel / kernel.sum()
    return kernel


def causal_exponential_filter(
    x: torch.Tensor,
    tau_s: float,
    dt: float,
    *,
    init_value: float | torch.Tensor | None = None,
    gain: float = 1.0,
) -> torch.Tensor:
    """Apply exact causal first-order exponential IIR along the last dimension ``T``.

    Computes ``y[..., t] = alpha * y[..., t - 1] + gain * x[..., t]`` with
    ``alpha = exp(-dt / tau_s)`` and optional initial state ``y[..., -1] = init_value``.
    """
    if tau_s <= 0.0:
        raise ValueError(f"tau_s must be > 0, got {tau_s}")
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if x.ndim < 1:
        raise ValueError(f"Expected tensor with ndim >= 1, got shape {tuple(x.shape)}")

    alpha = math.exp(-dt / tau_s)
    n_steps = int(x.shape[-1])
    if n_steps == 0:
        return x.to(dtype=torch.float64).clone()

    if not x.requires_grad and x.device.type == "cpu":
        x_np = x.detach().to(dtype=torch.float64).numpy()
        b_coef = np.array([float(gain)], dtype=np.float64)
        a_coef = np.array([1.0, -alpha], dtype=np.float64)
        if init_value is None:
            y_np = scipy.signal.lfilter(b_coef, a_coef, x_np, axis=-1)
        else:
            init_arr = (
                init_value.detach().cpu().numpy()
                if isinstance(init_value, torch.Tensor)
                else np.asarray(init_value, dtype=np.float64)
            )
            zi = np.broadcast_to(init_arr * alpha, x_np.shape[:-1])[..., None].copy()
            y_np, _ = scipy.signal.lfilter(b_coef, a_coef, x_np, axis=-1, zi=zi)
        return torch.from_numpy(np.ascontiguousarray(y_np)).to(device=x.device, dtype=torch.float64)

    x_f = x.to(dtype=torch.float64)
    lead_shape = x_f.shape[:-1]
    flat = x_f.reshape(-1, 1, n_steps)
    n_taps = min(n_steps, max(1, math.ceil(25.0 * tau_s / dt) + 1))
    kern = exponential_kernel(
        tau_s, dt, n_taps=n_taps, normalize=False, dtype=torch.float64, device=x.device
    ) * float(gain)
    kern_flip = torch.flip(kern, dims=(0,)).view(1, 1, n_taps)
    padded = F.pad(flat, (n_taps - 1, 0))
    conv_out = F.conv1d(padded, kern_flip).reshape(*lead_shape, n_steps)

    if init_value is not None:
        init_t = torch.as_tensor(init_value, dtype=torch.float64, device=x.device)
        decay = alpha ** torch.arange(1, n_steps + 1, dtype=torch.float64, device=x.device)
        conv_out = conv_out + init_t.unsqueeze(-1) * decay
    return conv_out


def apply_causal_delays(
    x: torch.Tensor,
    delay_steps: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Shift each neuron channel backward by non-negative integer bin delays."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor [trials, N, T], got shape {tuple(x.shape)}")
    n_trials, n_neurons, n_steps = x.shape

    d_tensor = torch.as_tensor(delay_steps, dtype=torch.int64, device="cpu")
    if d_tensor.ndim not in (1, 2) or d_tensor.shape[-1] != n_neurons:
        raise ValueError(
            f"delay_steps must have shape ({n_neurons},) or (M, {n_neurons}), "
            f"got {tuple(d_tensor.shape)}"
        )
    if bool((d_tensor < 0).any().item()):
        raise ValueError("All causal delay_steps must be >= 0")

    squeeze_m = d_tensor.ndim == 1
    d_2d = d_tensor.unsqueeze(0) if squeeze_m else d_tensor
    n_copies = int(d_2d.shape[0])

    out = torch.zeros((n_trials, n_copies, n_neurons, n_steps), dtype=x.dtype, device=x.device)
    for m in range(n_copies):
        for i in range(n_neurons):
            d = int(d_2d[m, i].item())
            if d == 0:
                out[:, m, i, :] = x[:, i, :]
            elif d < n_steps:
                out[:, m, i, d:] = x[:, i, : n_steps - d]

    return out.squeeze(1) if squeeze_m else out


def escape_probability(
    u: torch.Tensor,
    threshold: float | torch.Tensor,
    delta_u: float | torch.Tensor,
    dt: float,
    *,
    rho0_hz: float = 1000.0,
) -> torch.Tensor:
    """Evaluate SRM escape probability ``1 - exp(-rho0 * dt * exp((u - theta) / delta_u))``."""
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if rho0_hz <= 0.0:
        raise ValueError(f"rho0_hz must be > 0, got {rho0_hz}")

    u_f = u.to(dtype=torch.float64)
    du_val = float(delta_u.item()) if isinstance(delta_u, torch.Tensor) else float(delta_u)
    if du_val < 0.0:
        raise ValueError(f"delta_u must be >= 0, got {du_val}")
    if du_val == 0.0:
        return (u_f >= threshold).to(dtype=torch.float64)

    exponent = torch.clamp((u_f - threshold) / delta_u, min=-60.0, max=40.0)
    hazard_step = (rho0_hz * dt) * torch.exp(exponent)
    return -torch.expm1(-hazard_step)


def draw_uniform_like(
    shape: tuple[int, ...],
    *,
    device: str | torch.device = "cpu",
    rng: np.random.Generator | torch.Generator | None = None,
) -> torch.Tensor:
    """Draw uniform ``[0, 1)`` float64 samples deterministically from NumPy or PyTorch RNG."""
    if isinstance(rng, np.random.Generator):
        return torch.from_numpy(rng.random(shape)).to(device=device, dtype=torch.float64)
    if isinstance(rng, torch.Generator):
        return torch.rand(shape, generator=rng, dtype=torch.float64, device=device)
    if rng is None:
        return torch.rand(shape, dtype=torch.float64, device=device)
    raise TypeError(f"Unsupported rng type {type(rng).__name__}")


def sample_escape_spikes(
    probs: torch.Tensor,
    *,
    rng: np.random.Generator | torch.Generator | None = None,
) -> torch.Tensor:
    """Sample independent binary escape spikes from step firing probabilities."""
    u = draw_uniform_like(tuple(probs.shape), device=probs.device, rng=rng)
    return u < probs


def _clamped_affine_scan(
    drive_f: torch.Tensor,
    alpha: float,
    u_rest: float,
    u_floor: float,
    u_ceil: float,
    init_val: float,
) -> torch.Tensor:
    """Exact causal block scan for ``u_t = clip((1-alpha)*u_rest + alpha*u_{t-1} + drive_t)``.

    Uses the associative semigroup of monotone clamped affine maps ``x -> clip(a*x + b, lo, hi)``
    with ``a >= 0``: composing ``f2(f1(x))`` yields ``(a2*a1, a2*b1 + b2, clip(a2*lo1 + b2),
    clip(a2*hi1 + b2))``.
    """
    n_trials, n_steps = drive_f.shape
    device = drive_f.device
    if n_steps == 0:
        return torch.empty((n_trials, 0), dtype=torch.float64, device=device)

    b_in = (1.0 - alpha) * u_rest + drive_f
    if n_steps <= _CLAMP_SCAN_BLOCK_SIZE:
        u_trace = torch.empty((n_trials, n_steps), dtype=torch.float64, device=device)
        cur = torch.full((n_trials,), init_val, dtype=torch.float64, device=device)
        for t in range(n_steps):
            cur = torch.clamp(alpha * cur + b_in[:, t], min=u_floor, max=u_ceil)
            u_trace[:, t] = cur
        return u_trace

    block = _CLAMP_SCAN_BLOCK_SIZE
    n_blocks = (n_steps + block - 1) // block
    pad = n_blocks * block - n_steps
    if pad > 0:
        b_pad = torch.cat(
            (b_in, torch.zeros((n_trials, pad), dtype=torch.float64, device=device)), dim=1
        )
    else:
        b_pad = b_in

    a = torch.full((n_trials, n_blocks, block), alpha, dtype=torch.float64, device=device)
    b = b_pad.view(n_trials, n_blocks, block)
    lo = torch.full_like(b, u_floor)
    hi = torch.full_like(b, u_ceil)

    step = 1
    while step < block:
        a1, b1, lo1, hi1 = a[:, :, :-step], b[:, :, :-step], lo[:, :, :-step], hi[:, :, :-step]
        a2, b2, lo2, hi2 = a[:, :, step:], b[:, :, step:], lo[:, :, step:], hi[:, :, step:]
        a_new = a2 * a1
        b_new = a2 * b1 + b2
        lo_new = torch.clamp(a2 * lo1 + b2, min=lo2, max=hi2)
        hi_new = torch.clamp(a2 * hi1 + b2, min=lo2, max=hi2)
        a = torch.cat((a[:, :, :step], a_new), dim=2)
        b = torch.cat((b[:, :, :step], b_new), dim=2)
        lo = torch.cat((lo[:, :, :step], lo_new), dim=2)
        hi = torch.cat((hi[:, :, :step], hi_new), dim=2)
        step *= 2

    a_tot = a[:, :, -1]
    b_tot = b[:, :, -1]
    lo_tot = lo[:, :, -1]
    hi_tot = hi[:, :, -1]

    starts_list: list[torch.Tensor] = []
    cur = torch.full((n_trials,), init_val, dtype=torch.float64, device=device)
    for nb in range(n_blocks):
        starts_list.append(cur)
        cur = torch.clamp(a_tot[:, nb] * cur + b_tot[:, nb], min=lo_tot[:, nb], max=hi_tot[:, nb])
    starts = torch.stack(starts_list, dim=1)  # [n_trials, n_blocks]

    out = torch.clamp(a * starts.unsqueeze(-1) + b, min=lo, max=hi)
    return out.reshape(n_trials, n_blocks * block)[:, :n_steps]


def bounded_leaky_integrator(
    drive: torch.Tensor,
    *,
    tau_s: float,
    dt: float,
    u_floor: float,
    u_ceil: float,
    u_rest: float = 0.0,
    u_init: float | None = None,
    spiking: bool = False,
    threshold: float = 0.0,
    delta_u: float = 1.0,
    rho0_hz: float = 10.0,
    eta_adapt: float = 0.0,
    refractory_s: float = 0.0,
    rng: np.random.Generator | torch.Generator | None = None,
    u_rand_override: torch.Tensor | None = None,
    return_pre_clamp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a causal bounded leaky integrator with optional escape-noise spiking and adaptation.

    Returns ``(u_trace, spikes_or_rates)`` both of shape ``[trials, T]`` in ``torch.float64``.
    When ``return_pre_clamp=True`` (rate mode), ``u_trace`` contains the instantaneous post-drive
    potential ``u_rest + alpha * (s_{t-1} - u_rest) + drive_t`` while the recurrent state ``s_t``
    remains bounded in ``[u_floor, u_ceil]`` (matching T4 ``Lambda_t = f(Lambda_{t-1}) + l_t``).
    """
    if drive.ndim != 2:
        raise ValueError(f"drive must be 2D [trials, T], got shape {tuple(drive.shape)}")
    if tau_s <= 0.0 or dt <= 0.0:
        raise ValueError("tau_s and dt must be > 0")
    if u_floor > u_ceil:
        raise ValueError(f"u_floor ({u_floor}) must be <= u_ceil ({u_ceil})")

    n_trials, n_steps = drive.shape
    device = drive.device
    drive_f = drive.to(dtype=torch.float64)
    alpha = math.exp(-dt / tau_s)
    init_val = float(np.clip(u_rest if u_init is None else u_init, u_floor, u_ceil))

    if not spiking:
        s_trace = _clamped_affine_scan(drive_f, alpha, u_rest, u_floor, u_ceil, init_val)
        if return_pre_clamp and n_steps > 0:
            s_init = torch.full((n_trials, 1), init_val, dtype=torch.float64, device=device)
            s_prev = torch.cat((s_init, s_trace[:, :-1]), dim=1)
            u_trace = u_rest + alpha * (s_prev - u_rest) + drive_f
        else:
            u_trace = s_trace
        rates = escape_probability(u_trace, threshold, delta_u, dt, rho0_hz=rho0_hz)
        return u_trace, rates

    if u_rand_override is not None:
        if tuple(u_rand_override.shape) != (n_trials, n_steps):
            raise ValueError(
                f"u_rand_override shape {tuple(u_rand_override.shape)} != {(n_trials, n_steps)}"
            )
        u_rand = u_rand_override.to(device=device, dtype=torch.float64)
    else:
        # Draw all uniforms up front so future input perturbations never shift earlier RNG state.
        u_rand = draw_uniform_like((n_trials, n_steps), device=device, rng=rng)

    refrac_steps = round(refractory_s / dt)

    if device.type == "cpu" and not drive_f.requires_grad:
        drv_np = drive_f.detach().numpy()
        ur_np = u_rand.detach().numpy()
        u_np = np.empty((n_trials, n_steps), dtype=np.float64)
        s_np = np.zeros((n_trials, n_steps), dtype=np.float64)
        s_cur = np.full(n_trials, init_val, dtype=np.float64)
        last_sp = np.full(n_trials, -refrac_steps - 1, dtype=np.int64)
        prev_sp = np.zeros(n_trials, dtype=np.float64)
        drift = (1.0 - alpha) * u_rest
        rho_dt = rho0_hz * dt
        det_thresh = delta_u == 0.0

        for t in range(n_steps):
            u_raw = drift + alpha * s_cur + drv_np[:, t] - eta_adapt * prev_sp
            s_cur = np.clip(u_raw, u_floor, u_ceil)
            u_eval = u_raw if return_pre_clamp else s_cur
            u_np[:, t] = u_eval

            if det_thresh:
                p_t = (u_eval >= threshold).astype(np.float64)
            else:
                ex = np.clip((u_eval - threshold) / delta_u, -60.0, 40.0)
                p_t = -np.expm1(-rho_dt * np.exp(ex))

            if refrac_steps > 1:
                sp = (ur_np[:, t] < p_t) & ((t - last_sp) >= refrac_steps)
            else:
                sp = ur_np[:, t] < p_t
            prev_sp = sp.astype(np.float64)
            if sp.any():
                s_np[sp, t] = 1.0
                last_sp[sp] = t

        return (
            torch.from_numpy(u_np).to(device=device, dtype=torch.float64),
            torch.from_numpy(s_np).to(device=device, dtype=torch.float64),
        )

    u_trace = torch.empty((n_trials, n_steps), dtype=torch.float64, device=device)
    spikes_out = torch.zeros((n_trials, n_steps), dtype=torch.float64, device=device)
    s_cur_t = torch.full((n_trials,), init_val, dtype=torch.float64, device=device)
    last_spike = torch.full((n_trials,), -refrac_steps - 1, dtype=torch.int64, device=device)
    prev_spike = torch.zeros((n_trials,), dtype=torch.float64, device=device)

    for t in range(n_steps):
        u_raw_t = u_rest + alpha * (s_cur_t - u_rest) + drive_f[:, t] - eta_adapt * prev_spike
        s_cur_t = torch.clamp(u_raw_t, min=u_floor, max=u_ceil)
        u_eval_t = u_raw_t if return_pre_clamp else s_cur_t
        u_trace[:, t] = u_eval_t

        p_t = escape_probability(u_eval_t, threshold, delta_u, dt, rho0_hz=rho0_hz)
        eligible = (t - last_spike) >= refrac_steps if refrac_steps > 1 else True
        spiked = (u_rand[:, t] < p_t) & eligible
        prev_spike = spiked.to(dtype=torch.float64)
        spikes_out[:, t] = prev_spike
        if bool(spiked.any().item()):
            last_spike = torch.where(spiked, t, last_spike)

    return u_trace, spikes_out


__all__ = [
    "apply_causal_delays",
    "bounded_leaky_integrator",
    "causal_exponential_filter",
    "draw_uniform_like",
    "escape_probability",
    "exponential_kernel",
    "sample_escape_spikes",
]
