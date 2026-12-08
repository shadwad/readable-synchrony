"""Exact HMM ideal observers (O1, O2, O2-L, O2*) and maximum-likelihood fitting (O1f, O2f).

All emission likelihoods and HMM filtering/smoothing recursions are evaluated in ``torch.float64``
using log-space emissions and block parallel prefix/suffix scans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from readsync.generate import synchrony_onset_probabilities
from readsync.types import Condition, GenParams, ObserverOutput, SpikeBatch, Truth

ScoreType = Literal["prob", "log_odds"]

# Block width (power of 2) for within-block Hillis-Steele matrix scans.
_SCAN_BLOCK_SIZE = 64


@dataclass(frozen=True)
class HMMParams:
    """Complete parameter specification for the two-chain (gain x synchrony) HMM-MIP model."""

    p_bg: torch.Tensor  # float64, [K, N]
    pi_z: torch.Tensor  # float64, [K]
    P_z: torch.Tensor  # float64, [K, K]
    pi_s: torch.Tensor  # float64, [2]
    a_t: torch.Tensor  # float64, [] or [T]
    b: torch.Tensor  # float64, []
    q: torch.Tensor  # float64, []
    phi: torch.Tensor  # float64, []
    dt: float
    rate_compensation: bool = True
    lambda_bar: torch.Tensor | None = None
    gains: torch.Tensor | None = None

    @property
    def n_gain_states(self) -> int:
        return int(self.p_bg.shape[0])

    @property
    def n_neurons(self) -> int:
        return int(self.p_bg.shape[1])

    def to(self, device: str | torch.device) -> HMMParams:
        """Return a copy of all parameter tensors on ``device`` in ``torch.float64``."""
        return HMMParams(
            p_bg=self.p_bg.to(device=device, dtype=torch.float64),
            pi_z=self.pi_z.to(device=device, dtype=torch.float64),
            P_z=self.P_z.to(device=device, dtype=torch.float64),
            pi_s=self.pi_s.to(device=device, dtype=torch.float64),
            a_t=self.a_t.to(device=device, dtype=torch.float64),
            b=self.b.to(device=device, dtype=torch.float64),
            q=self.q.to(device=device, dtype=torch.float64),
            phi=self.phi.to(device=device, dtype=torch.float64),
            dt=self.dt,
            rate_compensation=self.rate_compensation,
            lambda_bar=(
                None
                if self.lambda_bar is None
                else self.lambda_bar.to(device=device, dtype=torch.float64)
            ),
            gains=(
                None if self.gains is None else self.gains.to(device=device, dtype=torch.float64)
            ),
        )

    @classmethod
    def from_gen_params(
        cls,
        params: GenParams,
        *,
        onset_rate_hz: float = 0.5,
        p_s0: float | None = None,
        a_t: float | np.ndarray | torch.Tensor | None = None,
        device: str | torch.device = "cpu",
    ) -> HMMParams:
        """Construct ``HMMParams`` from ``GenParams`` and an onset schedule."""
        dt = params.dt
        b_val = dt / params.tau_s
        if a_t is None:
            if onset_rate_hz < 0.0 or onset_rate_hz * dt > 1.0:
                raise ValueError(
                    f"onset_rate_hz * dt must lie in [0, 1], got {onset_rate_hz * dt}"
                )
            a_scalar = float(onset_rate_hz) * dt
            a_tensor = torch.tensor(a_scalar, dtype=torch.float64, device=device)
            if p_s0 is None:
                p_s0 = a_scalar / (a_scalar + b_val) if (a_scalar + b_val) > 0.0 else 0.0
        else:
            a_tensor = torch.as_tensor(a_t, dtype=torch.float64, device=device)
            if a_tensor.ndim > 1:
                raise ValueError(f"a_t must be scalar or 1D [T], got shape {tuple(a_tensor.shape)}")
            if p_s0 is None:
                a0 = float(a_tensor.item() if a_tensor.ndim == 0 else a_tensor[0].item())
                p_s0 = a0 / (a0 + b_val) if (a0 + b_val) > 0.0 else 0.0

        if not (0.0 <= p_s0 <= 1.0):
            raise ValueError(f"p_s0 must be in [0, 1], got {p_s0}")

        gains = torch.tensor(params.gain_levels, dtype=torch.float64, device=device)
        lam = torch.tensor(params.lambda_bar_tuple, dtype=torch.float64, device=device)
        p_bg = torch.clamp(gains.unsqueeze(1) * lam.unsqueeze(0) * dt, 0.0, 1.0)

        return cls(
            p_bg=p_bg,
            pi_z=torch.tensor(params.gain_state_probs, dtype=torch.float64, device=device),
            P_z=torch.tensor(params.gain_transition_matrix, dtype=torch.float64, device=device),
            pi_s=torch.tensor([1.0 - p_s0, p_s0], dtype=torch.float64, device=device),
            a_t=a_tensor,
            b=torch.tensor(b_val, dtype=torch.float64, device=device),
            q=torch.tensor(params.nu * dt, dtype=torch.float64, device=device),
            phi=torch.tensor(params.phi, dtype=torch.float64, device=device),
            dt=dt,
            rate_compensation=params.rate_compensation,
            lambda_bar=lam,
            gains=gains,
        )

    @classmethod
    def from_condition(
        cls,
        condition: Condition,
        *,
        device: str | torch.device = "cpu",
    ) -> HMMParams:
        """Construct ``HMMParams`` matching a ``Condition`` (ongoing or trial-structured)."""
        p_s0, a_arr = synchrony_onset_probabilities(condition)
        a_arg: float | np.ndarray = (
            float(a_arr[0]) if condition.regime == "ongoing" else a_arr
        )
        return cls.from_gen_params(
            condition.gen_params,
            p_s0=p_s0,
            a_t=a_arg,
            device=device,
        )


def _bernoulli_log_prob_sum(x_float: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Compute exact sum_i log Bern(x_{r,i,t}; p_{k,i}) without 0*(-inf) NaNs."""
    is_zero = p <= 0.0
    is_one = p >= 1.0
    interior = ~(is_zero | is_one)
    p_safe = torch.where(interior, p, 0.5)
    logit_safe = torch.where(interior, torch.log(p_safe) - torch.log1p(-p_safe), 0.0)
    base_safe = torch.where(interior, torch.log1p(-p_safe), 0.0).sum(dim=-1)

    ll = base_safe.view(1, -1, 1) + torch.einsum("rnt,kn->rkt", x_float, logit_safe)
    if bool(is_zero.any()):
        impossible_zero = torch.einsum("rnt,kn->rkt", x_float, is_zero.to(torch.float64)) > 0.0
        ll = torch.where(impossible_zero, -math.inf, ll)
    if bool(is_one.any()):
        impossible_one = (
            torch.einsum("rnt,kn->rkt", 1.0 - x_float, is_one.to(torch.float64)) > 0.0
        )
        ll = torch.where(impossible_one, -math.inf, ll)
    return ll


def _bernoulli_log_prob_sum_per_step(x_float: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Compute exact sum_i log Bern(x_{r,i,t}; p_{r,i,t}) for ``[trials, N, T]`` probabilities."""
    is_zero = p <= 0.0
    is_one = p >= 1.0
    interior = ~(is_zero | is_one)
    p_safe = torch.where(interior, p, 0.5)
    term = torch.where(x_float > 0.5, torch.log(p_safe), torch.log1p(-p_safe))
    term = torch.where(is_zero, torch.where(x_float > 0.5, -math.inf, 0.0), term)
    term = torch.where(is_one, torch.where(x_float < 0.5, -math.inf, 0.0), term)
    return term.sum(dim=1)  # [trials, T]


def _compensate_probs(
    p_bg: torch.Tensor,
    q: torch.Tensor,
    phi: torch.Tensor,
    rate_compensation: bool,
    *,
    clamp_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(p_prime, p_event)`` with optional rate compensation."""
    if rate_compensation:
        q_phi = q * phi
        if isinstance(q_phi, torch.Tensor):
            denom = torch.clamp(1.0 - q_phi, min=1e-15)
            p_prime = torch.where(q_phi >= 1.0, 0.0, (p_bg - q_phi) / denom)
        else:
            p_prime = torch.zeros_like(p_bg) if q_phi >= 1.0 else (p_bg - q_phi) / (1.0 - q_phi)
        p_prime = torch.clamp(p_prime, clamp_eps, 1.0 - clamp_eps)
    else:
        p_prime = torch.clamp(p_bg, clamp_eps, 1.0 - clamp_eps)

    p_event = torch.clamp(phi + (1.0 - phi) * p_prime, clamp_eps, 1.0 - clamp_eps)
    return p_prime, p_event


def _mix_s1_log_probs(
    ll_e0: torch.Tensor,
    ll_e1: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """Compute ``log((1 - q) * exp(ll_e0) + q * exp(ll_e1))`` handling boundary ``q``."""
    if not q.requires_grad:
        q_val = float(q.item())
        if q_val <= 0.0:
            return ll_e0
        if q_val >= 1.0:
            return ll_e1
    return torch.logaddexp(torch.log1p(-q) + ll_e0, torch.log(q) + ll_e1)


def compute_emission_log_probs(
    x: torch.Tensor,
    params: HMMParams,
    *,
    clamp_eps: float = 0.0,
) -> torch.Tensor:
    """Compute exact log emission probabilities ``log P(x_t | Z_t=z, S_t=s)``."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D spike tensor [trials, N, T], got shape {tuple(x.shape)}")
    if x.shape[1] != params.n_neurons:
        raise ValueError(
            f"Spike tensor has {x.shape[1]} neurons, expected {params.n_neurons}"
        )

    p = params if x.device == params.p_bg.device else params.to(x.device)
    x_f = x.to(dtype=torch.float64)
    p_bg = torch.clamp(p.p_bg, clamp_eps, 1.0 - clamp_eps)
    p_prime, p_event = _compensate_probs(
        p_bg, p.q, p.phi, p.rate_compensation, clamp_eps=clamp_eps
    )

    ll_s0 = _bernoulli_log_prob_sum(x_f, p_bg)  # [trials, K, T]
    ll_e0 = _bernoulli_log_prob_sum(x_f, p_prime) if p.rate_compensation else ll_s0
    ll_e1 = _bernoulli_log_prob_sum(x_f, p_event)
    ll_s1 = _mix_s1_log_probs(ll_e0, ll_e1, p.q)

    return torch.stack((ll_s0, ll_s1), dim=2)  # [trials, K, 2, T]


def _scale_emissions(log_emiss: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale ``log_emiss`` (``[B, H, T]``) per step by its max for underflow-free products."""
    log_max = log_emiss.max(dim=1, keepdim=True).values  # [B, 1, T]
    finite = torch.isfinite(log_max)
    log_max_safe = torch.where(finite, log_max, 0.0)
    e_scaled = torch.where(finite, torch.exp(log_emiss - log_max_safe), 0.0)
    return e_scaled, log_max.squeeze(1)


def _build_joint_transition(
    P_z: torch.Tensor,
    a_t: torch.Tensor,
    b: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Build Kronecker transition matrix ``P^H = P^Z kron P^S``."""
    K = int(P_z.shape[0])
    H = 2 * K
    if a_t.ndim == 0:
        P_s = torch.stack(
            (
                torch.stack((1.0 - a_t, a_t)),
                torch.stack((b, 1.0 - b)),
            )
        )
        return (P_z.view(K, 1, K, 1) * P_s.view(1, 2, 1, 2)).reshape(H, H)

    if a_t.ndim == 1:
        if int(a_t.shape[0]) != n_steps:
            raise ValueError(
                f"Time-varying a_t has length {int(a_t.shape[0])}, expected n_steps={n_steps}"
            )
        a_step = a_t[1:]  # [T - 1]
        b_step = b.expand_as(a_step)
        row0 = torch.stack((1.0 - a_step, a_step), dim=-1)
        row1 = torch.stack((b_step, 1.0 - b_step), dim=-1)
        P_s_t = torch.stack((row0, row1), dim=-2)  # [T - 1, 2, 2]
        return (P_z.view(1, K, 1, K, 1) * P_s_t.view(n_steps - 1, 1, 2, 1, 2)).reshape(
            n_steps - 1, H, H
        )

    raise ValueError(f"a_t must be scalar or 1D, got shape {tuple(a_t.shape)}")


def _build_s_transition(a_t: torch.Tensor, b: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Build 2x2 synchrony transition matrix ``P^S`` (``[2, 2]`` or ``[T-1, 2, 2]``)."""
    if a_t.ndim == 0:
        return torch.stack(
            (
                torch.stack((1.0 - a_t, a_t)),
                torch.stack((b, 1.0 - b)),
            )
        )
    if a_t.ndim == 1:
        if int(a_t.shape[0]) != n_steps:
            raise ValueError(
                f"Time-varying a_t has length {int(a_t.shape[0])}, expected n_steps={n_steps}"
            )
        a_step = a_t[1:]
        b_step = b.expand_as(a_step)
        row0 = torch.stack((1.0 - a_step, a_step), dim=-1)
        row1 = torch.stack((b_step, 1.0 - b_step), dim=-1)
        return torch.stack((row0, row1), dim=-2)
    raise ValueError(f"a_t must be scalar or 1D, got shape {tuple(a_t.shape)}")


def _forward_scan_flat(
    e_scaled: torch.Tensor,
    log_max: torch.Tensor,
    pi_h: torch.Tensor,
    P_h: torch.Tensor,
    *,
    return_mats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact forward filter on flattened states ``[B, H, T]`` via block parallel scan."""
    B, H, T = e_scaled.shape
    device = e_scaled.device
    is_homog = P_h.ndim == 2

    v0 = pi_h.view(1, H) * e_scaled[:, :, 0]
    norm0 = v0.sum(dim=-1, keepdim=True)
    ll = log_max[:, 0] + torch.where(
        norm0.squeeze(-1) > 0.0,
        torch.log(norm0.squeeze(-1).clamp(min=1e-300)),
        -math.inf,
    )
    v0 = torch.where(norm0 > 0.0, v0 / norm0.clamp(min=1e-300), 0.0)
    if T == 1:
        return v0.unsqueeze(-1), ll, None

    if T <= _SCAN_BLOCK_SIZE and not return_mats:
        alpha_out = torch.empty((B, H, T), dtype=torch.float64, device=device)
        cur = v0
        alpha_out[:, :, 0] = cur
        for t in range(1, T):
            P_step = P_h if is_homog else P_h[t - 1]
            cur = (cur @ P_step) * e_scaled[:, :, t]
            norm = cur.sum(dim=-1, keepdim=True)
            ll = ll + log_max[:, t] + torch.where(
                norm.squeeze(-1) > 0.0,
                torch.log(norm.squeeze(-1).clamp(min=1e-300)),
                -math.inf,
            )
            cur = torch.where(norm > 0.0, cur / norm.clamp(min=1e-300), 0.0)
            alpha_out[:, :, t] = cur
        return alpha_out, ll, None

    P_view = P_h.view(1, 1, H, H) if is_homog else P_h.unsqueeze(0)
    mats = P_view * e_scaled[:, :, 1:].permute(0, 2, 1).unsqueeze(2)  # [B, T - 1, H, H]

    if T <= _SCAN_BLOCK_SIZE:
        alpha_out = torch.empty((B, H, T), dtype=torch.float64, device=device)
        cur = v0
        alpha_out[:, :, 0] = cur
        for t in range(1, T):
            cur = (cur.unsqueeze(1) @ mats[:, t - 1]).squeeze(1)
            norm = cur.sum(dim=-1, keepdim=True)
            ll = ll + log_max[:, t] + torch.where(
                norm.squeeze(-1) > 0.0,
                torch.log(norm.squeeze(-1).clamp(min=1e-300)),
                -math.inf,
            )
            cur = torch.where(norm > 0.0, cur / norm.clamp(min=1e-300), 0.0)
            alpha_out[:, :, t] = cur
        return alpha_out, ll, mats

    block = _SCAN_BLOCK_SIZE
    tm1 = T - 1
    n_blocks = (tm1 + block - 1) // block
    pad = n_blocks * block - tm1
    if pad > 0:
        eye = torch.eye(H, dtype=torch.float64, device=device).view(1, 1, H, H).expand(B, pad, H, H)
        mats_pad = torch.cat((mats, eye), dim=1)
    else:
        mats_pad = mats

    pref = mats_pad.view(B, n_blocks, block, H, H)
    log_pref = torch.zeros((B, n_blocks, block), dtype=torch.float64, device=device)

    step = 1
    while step < block:
        prod = pref[:, :, :-step] @ pref[:, :, step:]
        mx = prod.amax(dim=(-2, -1), keepdim=True)
        pos = mx > 0.0
        safe_mx = torch.where(pos, mx, 1.0)
        prod = prod / safe_mx
        log_mx = torch.where(
            pos.squeeze(-1).squeeze(-1),
            torch.log(safe_mx.squeeze(-1).squeeze(-1)),
            -math.inf,
        )
        log_prod = log_pref[:, :, :-step] + log_pref[:, :, step:] + log_mx
        pref = torch.cat((pref[:, :, :step], prod), dim=2)
        log_pref = torch.cat((log_pref[:, :, :step], log_prod), dim=2)
        step *= 2

    totals = pref[:, :, -1]  # [B, n_blocks, H, H]
    log_totals = log_pref[:, :, -1]  # [B, n_blocks]

    starts = torch.empty((B, n_blocks, H), dtype=torch.float64, device=device)
    cur = v0
    ll = ll + log_max[:, 1:].sum(dim=-1)
    for nb in range(n_blocks):
        starts[:, nb] = cur
        nxt = (cur.unsqueeze(1) @ totals[:, nb]).squeeze(1)
        norm = nxt.sum(dim=-1, keepdim=True)
        norm_s = norm.squeeze(-1)
        ll = ll + log_totals[:, nb] + torch.where(
            norm_s > 0.0,
            torch.log(norm_s.clamp(min=1e-300)),
            -math.inf,
        )
        cur = torch.where(norm > 0.0, nxt / norm.clamp(min=1e-300), 0.0)

    all_v = (starts.unsqueeze(2).unsqueeze(3) @ pref).squeeze(3)  # [B, n_blocks, block, H]
    norm_v = all_v.sum(dim=-1, keepdim=True)
    all_v = torch.where(norm_v > 0.0, all_v / norm_v.clamp(min=1e-300), 0.0)
    tail = all_v.reshape(B, n_blocks * block, H)[:, :tm1]
    alpha_out = torch.cat((v0.unsqueeze(1), tail), dim=1).permute(0, 2, 1)  # [B, H, T]
    return alpha_out, ll, (mats if return_mats else None)


def _backward_scan_flat(mats: torch.Tensor) -> torch.Tensor:
    """Exact normalized backward messages ``beta[t]`` (``[B, H, T]``) from ``[B, T-1, H, H]``."""
    B, tm1, H, _ = mats.shape
    T = tm1 + 1
    device = mats.device
    ones = torch.ones((B, H), dtype=torch.float64, device=device)

    if T <= _SCAN_BLOCK_SIZE:
        beta_out = torch.empty((B, H, T), dtype=torch.float64, device=device)
        cur = ones
        beta_out[:, :, -1] = cur
        for t in range(T - 2, -1, -1):
            cur = (mats[:, t] @ cur.unsqueeze(-1)).squeeze(-1)
            norm = cur.sum(dim=-1, keepdim=True)
            cur = torch.where(norm > 0.0, cur / norm.clamp(min=1e-300), 0.0)
            beta_out[:, :, t] = cur
        return beta_out

    block = _SCAN_BLOCK_SIZE
    n_blocks = (tm1 + block - 1) // block
    pad = n_blocks * block - tm1
    if pad > 0:
        eye = torch.eye(H, dtype=torch.float64, device=device).view(1, 1, H, H).expand(B, pad, H, H)
        mats_pad = torch.cat((mats, eye), dim=1)
    else:
        mats_pad = mats

    suff = mats_pad.view(B, n_blocks, block, H, H)
    step = 1
    while step < block:
        prod = suff[:, :, :-step] @ suff[:, :, step:]
        mx = prod.amax(dim=(-2, -1), keepdim=True)
        safe_mx = torch.where(mx > 0.0, mx, 1.0)
        prod = prod / safe_mx
        suff = torch.cat((prod, suff[:, :, -step:]), dim=2)
        step *= 2

    ends = torch.empty((B, n_blocks, H), dtype=torch.float64, device=device)
    cur = ones
    for nb in range(n_blocks - 1, -1, -1):
        ends[:, nb] = cur
        nxt = (suff[:, nb, 0] @ cur.unsqueeze(-1)).squeeze(-1)
        norm = nxt.sum(dim=-1, keepdim=True)
        cur = torch.where(norm > 0.0, nxt / norm.clamp(min=1e-300), 0.0)

    all_b = (suff @ ends.unsqueeze(2).unsqueeze(-1)).squeeze(-1)  # [B, n_blocks, block, H]
    norm_b = all_b.sum(dim=-1, keepdim=True)
    all_b = torch.where(norm_b > 0.0, all_b / norm_b.clamp(min=1e-300), 0.0)
    head = all_b.reshape(B, n_blocks * block, H)[:, :tm1]
    return torch.cat((head, ones.unsqueeze(1)), dim=1).permute(0, 2, 1)  # [B, H, T]


def forward_log_likelihood(
    log_emiss: torch.Tensor,
    pi_z: torch.Tensor,
    P_z: torch.Tensor,
    pi_s: torch.Tensor,
    a_t: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """Compute exact marginal log-likelihood ``log P(x_{0:T-1})`` via associative tree reduction."""
    B, K, S, T = log_emiss.shape
    if S != 2:
        raise ValueError(f"Expected 2 synchrony states, got {S}")
    H = 2 * K
    log_e = log_emiss.to(dtype=torch.float64).reshape(B, H, T)
    e_scaled, log_max = _scale_emissions(log_e)

    pi_h = (pi_z.view(K, 1) * pi_s.view(1, 2)).reshape(H)
    v0 = pi_h.view(1, H) * e_scaled[:, :, 0]  # [B, H]
    if T == 1:
        s0 = v0.sum(dim=-1)
        return log_max[:, 0] + torch.where(s0 > 0.0, torch.log(s0.clamp(min=1e-300)), -math.inf)

    P_h = _build_joint_transition(P_z, a_t, b, T)
    P_view = P_h.view(1, 1, H, H) if P_h.ndim == 2 else P_h.unsqueeze(0)

    mats = P_view * e_scaled[:, :, 1:].permute(0, 2, 1).unsqueeze(2)  # [B, T - 1, H, H]
    log_scale = log_max.sum(dim=-1)

    cur = mats
    while cur.shape[1] > 1:
        n = cur.shape[1]
        odd_tail = cur[:, -1:] if (n % 2 == 1) else None
        if odd_tail is not None:
            cur = cur[:, :-1]
        prod = cur[:, 0::2] @ cur[:, 1::2]
        mx = prod.amax(dim=(-2, -1), keepdim=True)
        pos = mx > 0.0
        safe_mx = torch.where(pos, mx, 1.0)
        prod = prod / safe_mx
        mx_2d = safe_mx[:, :, 0, 0]
        log_mx = torch.where(pos[:, :, 0, 0], torch.log(mx_2d), -math.inf)
        log_scale = log_scale + log_mx.sum(dim=-1)
        cur = torch.cat((prod, odd_tail), dim=1) if odd_tail is not None else prod

    v_final = (v0.unsqueeze(1) @ cur[:, 0]).squeeze(1)  # [B, H]
    sf = v_final.sum(dim=-1)
    return log_scale + torch.where(sf > 0.0, torch.log(sf.clamp(min=1e-300)), -math.inf)


def forward_filter(
    log_emiss: torch.Tensor,
    pi_z: torch.Tensor,
    P_z: torch.Tensor,
    pi_s: torch.Tensor,
    a_t: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal forward filter computing ``P(Z_t, S_t | x_{0:t})`` and log-likelihood."""
    B, K, S, T = log_emiss.shape
    if S != 2:
        raise ValueError(f"Expected 2 synchrony states, got {S}")
    H = 2 * K
    log_e = log_emiss.to(dtype=torch.float64).reshape(B, H, T)
    e_scaled, log_max = _scale_emissions(log_e)
    pi_h = (pi_z.view(K, 1) * pi_s.view(1, 2)).reshape(H)
    P_h = _build_joint_transition(P_z, a_t, b, T)
    alpha_flat, ll, _ = _forward_scan_flat(e_scaled, log_max, pi_h, P_h, return_mats=False)
    return alpha_flat.reshape(B, K, 2, T), ll


def forward_backward_smoother(
    log_emiss: torch.Tensor,
    pi_z: torch.Tensor,
    P_z: torch.Tensor,
    pi_s: torch.Tensor,
    a_t: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact forward-backward smoother computing ``P(Z_t, S_t | x_{0:T-1})``."""
    B, K, S, T = log_emiss.shape
    if S != 2:
        raise ValueError(f"Expected 2 synchrony states, got {S}")
    H = 2 * K
    log_e = log_emiss.to(dtype=torch.float64).reshape(B, H, T)
    e_scaled, log_max = _scale_emissions(log_e)
    pi_h = (pi_z.view(K, 1) * pi_s.view(1, 2)).reshape(H)
    P_h = _build_joint_transition(P_z, a_t, b, T)

    alpha_flat, ll, mats = _forward_scan_flat(e_scaled, log_max, pi_h, P_h, return_mats=True)
    if T == 1 or mats is None:
        return alpha_flat.reshape(B, K, 2, T), ll

    beta_flat = _backward_scan_flat(mats)
    gamma_unnorm = alpha_flat * beta_flat
    norm_g = gamma_unnorm.sum(dim=1, keepdim=True)
    gamma = torch.where(norm_g > 0.0, gamma_unnorm / norm_g.clamp(min=1e-300), alpha_flat)
    return gamma.reshape(B, K, 2, T), ll


def fixed_lag_smoother(
    log_emiss: torch.Tensor,
    pi_z: torch.Tensor,
    P_z: torch.Tensor,
    pi_s: torch.Tensor,
    a_t: torch.Tensor,
    b: torch.Tensor,
    lag_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fixed-lag smoother computing ``P(Z_t, S_t | x_{0:min(T-1, t + lag_steps)})``."""
    if lag_steps < 0:
        raise ValueError(f"lag_steps must be >= 0, got {lag_steps}")
    T = int(log_emiss.shape[-1])
    if lag_steps == 0:
        return forward_filter(log_emiss, pi_z, P_z, pi_s, a_t, b)
    if lag_steps >= T - 1:
        return forward_backward_smoother(log_emiss, pi_z, P_z, pi_s, a_t, b)

    alpha, ll = forward_filter(log_emiss, pi_z, P_z, pi_s, a_t, b)
    B, K, _, _ = alpha.shape
    H = 2 * K
    log_e = log_emiss.to(dtype=torch.float64).reshape(B, H, T)
    e_scaled, _ = _scale_emissions(log_e)
    P_h = _build_joint_transition(P_z, a_t, b, T)
    is_homog = P_h.ndim == 2

    beta_win = torch.ones((B, H, T), dtype=torch.float64, device=log_emiss.device)
    for delta in range(lag_steps, 0, -1):
        u_len = T - delta
        weighted = e_scaled[:, :, delta:] * beta_win[:, :, :u_len]
        if is_homog:
            msg = torch.einsum("ij,bjt->bit", P_h, weighted)
        else:
            msg = torch.einsum("tij,bjt->bit", P_h[delta - 1 :], weighted)
        norm = msg.sum(dim=1, keepdim=True)
        beta_win[:, :, :u_len] = torch.where(norm > 0.0, msg / norm.clamp(min=1e-300), 0.0)

    alpha_flat = alpha.reshape(B, H, T)
    gamma_unnorm = alpha_flat * beta_win
    norm_g = gamma_unnorm.sum(dim=1, keepdim=True)
    gamma = torch.where(norm_g > 0.0, gamma_unnorm / norm_g.clamp(min=1e-300), alpha_flat)
    return gamma.reshape(B, K, 2, T), ll


def oracle_rate_filter(
    x: torch.Tensor,
    params: HMMParams,
    *,
    Z: torch.Tensor | None = None,
    p_bg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact two-state causal filter given known gain states ``Z`` or background probs ``p_bg``."""
    if (Z is None) == (p_bg is None):
        raise ValueError("Provide exactly one of `Z` or `p_bg` to oracle_rate_filter")

    p = params if x.device == params.p_bg.device else params.to(x.device)
    B, N, T = x.shape
    if p.n_neurons != N:
        raise ValueError(f"Spike tensor has {N} neurons, expected {p.n_neurons}")

    if Z is not None:
        if Z.shape != (B, T):
            raise ValueError(f"Expected Z shape {(B, T)}, got {tuple(Z.shape)}")
        log_emiss_full = compute_emission_log_probs(x, p)  # [B, K, 2, T]
        z_idx = Z.to(device=x.device, dtype=torch.long).view(B, 1, 1, T).expand(B, 1, 2, T)
        log_e_s = log_emiss_full.gather(dim=1, index=z_idx).squeeze(1)  # [B, 2, T]
    else:
        assert p_bg is not None
        if p_bg.shape != (B, N, T):
            raise ValueError(f"Expected p_bg shape {(B, N, T)}, got {tuple(p_bg.shape)}")
        x_f = x.to(dtype=torch.float64)
        p_bg_f = torch.clamp(p_bg.to(device=x.device, dtype=torch.float64), 0.0, 1.0)
        p_prime, p_event = _compensate_probs(p_bg_f, p.q, p.phi, p.rate_compensation)
        ll_s0 = _bernoulli_log_prob_sum_per_step(x_f, p_bg_f)
        ll_e0 = _bernoulli_log_prob_sum_per_step(x_f, p_prime) if p.rate_compensation else ll_s0
        ll_e1 = _bernoulli_log_prob_sum_per_step(x_f, p_event)
        ll_s1 = _mix_s1_log_probs(ll_e0, ll_e1, p.q)
        log_e_s = torch.stack((ll_s0, ll_s1), dim=1)  # [B, 2, T]

    e_scaled, log_max = _scale_emissions(log_e_s)
    P_s = _build_s_transition(p.a_t, p.b, T)
    alpha_s, _, _ = _forward_scan_flat(e_scaled, log_max, p.pi_s, P_s, return_mats=False)
    log_odds = torch.log(alpha_s[:, 1, :]) - torch.log(alpha_s[:, 0, :])
    return alpha_s, log_odds


def _posterior_to_scores(
    posterior: torch.Tensor,
    score_type: ScoreType,
) -> torch.Tensor:
    """Extract ``P(S_t = 1 | ...)`` or its log-odds from ``[trials, K, 2, T]`` posterior."""
    p_s1 = posterior[:, :, 1, :].sum(dim=1)  # [trials, T]
    if score_type == "prob":
        return p_s1
    if score_type == "log_odds":
        p_s0 = posterior[:, :, 0, :].sum(dim=1)
        return torch.log(p_s1) - torch.log(p_s0)
    raise ValueError(f"Unknown score_type {score_type!r}; expected 'prob' or 'log_odds'")


def _resolve_hmm_params(
    model: HMMParams | GenParams | Condition,
    *,
    onset_rate_hz: float = 0.5,
) -> HMMParams:
    if isinstance(model, HMMParams):
        return model
    if isinstance(model, Condition):
        return HMMParams.from_condition(model)
    if isinstance(model, GenParams):
        return HMMParams.from_gen_params(model, onset_rate_hz=onset_rate_hz)
    raise TypeError(f"Unsupported model type {type(model).__name__}")


def _validate_batch_for_params(batch: SpikeBatch, params: HMMParams) -> None:
    if batch.n_neurons != params.n_neurons:
        raise ValueError(
            f"SpikeBatch has n_neurons={batch.n_neurons}, expected {params.n_neurons}"
        )
    if not math.isclose(batch.dt, params.dt, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"SpikeBatch has dt={batch.dt}, expected {params.dt}")


class _BaseHMMObserver:
    """Shared scaffolding for HMM-based observers."""

    name: str
    causal: bool

    def __init__(
        self,
        params: HMMParams | None,
        *,
        score_type: ScoreType = "prob",
        lag_s: float = 0.0,
    ) -> None:
        if score_type not in ("prob", "log_odds"):
            raise ValueError(f"score_type must be 'prob' or 'log_odds', got {score_type!r}")
        self.params = params
        self.score_type: ScoreType = score_type
        self.lag_s = float(lag_s)

    def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None:
        return None

    def _require_params(self) -> HMMParams:
        if self.params is None:
            raise RuntimeError(f"Observer {self.name!r} has not been initialized or fitted.")
        return self.params

    def _compute_posterior(self, batch: SpikeBatch) -> torch.Tensor:
        raise NotImplementedError

    def score(self, batch: SpikeBatch) -> torch.Tensor:
        """Return score time series of shape ``[trials, T]`` in ``torch.float64``."""
        params = self._require_params()
        _validate_batch_for_params(batch, params)
        with torch.no_grad():
            posterior = self._compute_posterior(batch)
            return _posterior_to_scores(posterior, self.score_type)

    def score_output(self, batch: SpikeBatch) -> ObserverOutput:
        """Score ``batch`` and wrap the result in an ``ObserverOutput``."""
        return ObserverOutput(
            scores=self.score(batch),
            observer_name=self.name,
            causal=self.causal,
            lag_s=self.lag_s,
        )


class O1Observer(_BaseHMMObserver):
    """Ideal offline HMM smoother (O1) computing ``P(S_t = 1 | x_{0:T-1})``."""

    name = "O1"
    causal = False

    def __init__(
        self,
        model: HMMParams | GenParams | Condition,
        *,
        onset_rate_hz: float = 0.5,
        score_type: ScoreType = "prob",
    ) -> None:
        resolved = _resolve_hmm_params(model, onset_rate_hz=onset_rate_hz)
        super().__init__(resolved, score_type=score_type)

    @classmethod
    def from_condition(
        cls,
        condition: Condition,
        *,
        score_type: ScoreType = "prob",
    ) -> O1Observer:
        return cls(condition, score_type=score_type)

    def _compute_posterior(self, batch: SpikeBatch) -> torch.Tensor:
        p = self._require_params().to(batch.x.device)
        log_emiss = compute_emission_log_probs(batch.x, p)
        gamma, _ = forward_backward_smoother(log_emiss, p.pi_z, p.P_z, p.pi_s, p.a_t, p.b)
        return gamma


class O2Observer(_BaseHMMObserver):
    """Ideal online causal HMM forward filter (O2) computing ``P(S_t = 1 | x_{0:t})``."""

    name = "O2"
    causal = True

    def __init__(
        self,
        model: HMMParams | GenParams | Condition,
        *,
        onset_rate_hz: float = 0.5,
        score_type: ScoreType = "prob",
    ) -> None:
        resolved = _resolve_hmm_params(model, onset_rate_hz=onset_rate_hz)
        super().__init__(resolved, score_type=score_type)

    @classmethod
    def from_condition(
        cls,
        condition: Condition,
        *,
        score_type: ScoreType = "prob",
    ) -> O2Observer:
        return cls(condition, score_type=score_type)

    def _compute_posterior(self, batch: SpikeBatch) -> torch.Tensor:
        p = self._require_params().to(batch.x.device)
        log_emiss = compute_emission_log_probs(batch.x, p)
        alpha, _ = forward_filter(log_emiss, p.pi_z, p.P_z, p.pi_s, p.a_t, p.b)
        return alpha


class O2LagObserver(_BaseHMMObserver):
    """Ideal fixed-lag HMM smoother (O2-L) computing ``P(S_t = 1 | x_{0:min(T-1, t+L)})``."""

    causal = True

    def __init__(
        self,
        model: HMMParams | GenParams | Condition,
        *,
        lag_s: float,
        onset_rate_hz: float = 0.5,
        score_type: ScoreType = "prob",
        name: str | None = None,
    ) -> None:
        if lag_s < 0.0:
            raise ValueError(f"lag_s must be >= 0, got {lag_s}")
        params = _resolve_hmm_params(model, onset_rate_hz=onset_rate_hz)
        super().__init__(params, score_type=score_type, lag_s=lag_s)
        self.name = name if name is not None else f"O2-L({lag_s * 1000.0:g}ms)"

    @classmethod
    def from_condition(
        cls,
        condition: Condition,
        *,
        lag_s: float,
        score_type: ScoreType = "prob",
        name: str | None = None,
    ) -> O2LagObserver:
        return cls(condition, lag_s=lag_s, score_type=score_type, name=name)

    @property
    def lag_steps(self) -> int:
        p = self._require_params()
        return int(round(self.lag_s / p.dt))

    def _compute_posterior(self, batch: SpikeBatch) -> torch.Tensor:
        p = self._require_params().to(batch.x.device)
        log_emiss = compute_emission_log_probs(batch.x, p)
        gamma_lag, _ = fixed_lag_smoother(
            log_emiss, p.pi_z, p.P_z, p.pi_s, p.a_t, p.b, self.lag_steps
        )
        return gamma_lag


class O2StarObserver:
    """Oracle-rate causal online observer (O2*) given known gain states ``Z_t`` (or ``p_bg``)."""

    name = "O2*"
    causal = True

    def __init__(
        self,
        model: HMMParams | GenParams | Condition,
        *,
        onset_rate_hz: float = 0.5,
        score_type: ScoreType = "prob",
    ) -> None:
        if score_type not in ("prob", "log_odds"):
            raise ValueError(f"score_type must be 'prob' or 'log_odds', got {score_type!r}")
        self.params = _resolve_hmm_params(model, onset_rate_hz=onset_rate_hz)
        self.score_type: ScoreType = score_type
        self._pending_Z: torch.Tensor | None = None
        self._pending_p_bg: torch.Tensor | None = None

    @classmethod
    def from_condition(
        cls,
        condition: Condition,
        *,
        score_type: ScoreType = "prob",
    ) -> O2StarObserver:
        return cls(condition, score_type=score_type)

    def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None:
        return None

    def set_truth(self, truth: Truth) -> None:
        self._pending_Z = truth.Z
        self._pending_p_bg = None

    def set_gain_states(self, Z: torch.Tensor) -> None:
        self._pending_Z = Z
        self._pending_p_bg = None

    def set_background_probs(self, p_bg: torch.Tensor) -> None:
        self._pending_p_bg = p_bg
        self._pending_Z = None

    def score(
        self,
        batch: SpikeBatch,
        *,
        truth: Truth | None = None,
        Z: torch.Tensor | None = None,
        p_bg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute causal oracle-rate score ``P(S_t = 1 | x_{0:t}, Z_{0:t})`` (or log-odds)."""
        _validate_batch_for_params(batch, self.params)
        if truth is not None:
            if Z is not None or p_bg is not None:
                raise ValueError("Pass at most one of `truth`, `Z`, or `p_bg`")
            Z = truth.Z
        elif Z is None and p_bg is None:
            Z = self._pending_Z
            p_bg = self._pending_p_bg

        if Z is None and p_bg is None:
            raise ValueError(
                "O2StarObserver requires `truth`, `Z`, or `p_bg` passed to score() or set via "
                "set_truth() / set_gain_states()."
            )

        with torch.no_grad():
            alpha_s, log_odds = oracle_rate_filter(batch.x, self.params, Z=Z, p_bg=p_bg)
            return alpha_s[:, 1, :] if self.score_type == "prob" else log_odds

    def score_output(
        self,
        batch: SpikeBatch,
        *,
        truth: Truth | None = None,
        Z: torch.Tensor | None = None,
        p_bg: torch.Tensor | None = None,
    ) -> ObserverOutput:
        return ObserverOutput(
            scores=self.score(batch, truth=truth, Z=Z, p_bg=p_bg),
            observer_name=self.name,
            causal=self.causal,
            lag_s=0.0,
        )


@dataclass(frozen=True)
class FittedHMMResult:
    """Result of maximum-likelihood HMM parameter estimation."""

    params: HMMParams
    log_likelihood: float
    restart_log_likelihoods: tuple[float, ...]
    phi_fixed: bool
    include_synchrony: bool = True
    lock_window_s: tuple[float, float] | None = None

    def summary_dict(self) -> dict[str, object]:
        """Return interpretable scalar/list parameter estimates for diagnostics."""
        p = self.params
        pi_z = p.pi_z.detach().cpu().numpy()
        P_z = p.P_z.detach().cpu().numpy()
        gains = (
            p.gains.detach().cpu().numpy()
            if p.gains is not None
            else np.ones(p.n_gain_states, dtype=np.float64)
        )
        lam = (
            p.lambda_bar.detach().cpu().tolist()
            if p.lambda_bar is not None
            else (p.p_bg[0] / p.dt).detach().cpu().tolist()
        )
        cv_g = float(np.sqrt(np.sum(pi_z * ((gains - 1.0) ** 2))))
        tau_g = (
            float(p.dt / (float(P_z[0, 1]) + float(P_z[1, 0])))
            if p.n_gain_states == 2
            else math.nan
        )
        tau_s = float(p.dt / float(p.b.item())) if float(p.b.item()) > 0.0 else math.nan
        a_arr = p.a_t.detach().cpu()
        onset_base_hz = float((a_arr if a_arr.ndim == 0 else a_arr.min()).item() / p.dt)
        return {
            "log_likelihood": self.log_likelihood,
            "include_synchrony": self.include_synchrony,
            "lambda_bar_hz": lam,
            "gains": gains.tolist(),
            "gain_state_probs": pi_z.tolist(),
            "cv_g": cv_g,
            "tau_g_s": tau_g,
            "tau_s_s": tau_s,
            "onset_base_hz": onset_base_hz,
            "nu_hz": float(p.q.item() / p.dt),
            "phi": float(p.phi.item()),
        }


def _logit(p: float) -> float:
    p_c = min(1.0 - 1e-9, max(1e-9, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _inv_softplus(y: float) -> float:
    y_c = max(1e-8, float(y))
    if y_c > 30.0:
        return y_c
    return math.log(math.expm1(y_c))


def _moment_init_estimates(train: SpikeBatch) -> dict[str, object]:
    """Compute fast moment-based initial parameter guesses from spike data."""
    x_f = train.x.to(dtype=torch.float64)
    dt = train.dt
    r_emp = torch.clamp(x_f.mean(dim=(0, 2)) / dt, min=0.2)

    w_bins = max(1, min(train.n_steps, round(0.05 / dt)))
    n_blocks = train.n_steps // w_bins
    if n_blocks >= 4:
        counts = x_f[:, :, : n_blocks * w_bins].reshape(
            train.n_trials, train.n_neurons, n_blocks, w_bins
        ).sum(dim=(1, 3))
        mean_c = float(counts.mean().item())
        var_c = float(counts.var(unbiased=True).item()) if counts.numel() > 1 else mean_c
        cv2_est = max(0.02, (var_c - mean_c) / max(mean_c * mean_c, 1.0))
        cv_g_est = min(0.75, max(0.12, math.sqrt(cv2_est)))
    else:
        cv_g_est = 0.3

    k = x_f.sum(dim=1)
    emp_pair_hz = float((k * (k - 1.0) * 0.5).mean().item()) / dt
    r_np = r_emp.detach().cpu().numpy()
    pair_sum = 0.5 * (float(r_np.sum()) ** 2 - float(np.sum(r_np**2)))
    chance_pair_hz = dt * pair_sum * (1.0 + cv_g_est**2)
    excess_hz = max(0.0, emp_pair_hz - chance_pair_hz)
    n_pairs = max(1, train.n_neurons * (train.n_neurons - 1) // 2)
    nu_est = min(20.0, max(1.5, excess_hz / (n_pairs * 0.15 * 0.36)))

    return {
        "lambda_bar": r_emp,
        "cv_g": cv_g_est,
        "nu_hz": nu_est,
    }


def _build_restart_configs(
    n_restarts: int,
    moments: dict[str, object],
    n_neurons: int,
    lock_window_s: tuple[float, float] | None,
    rng: np.random.Generator | None,
) -> list[dict[str, float]]:
    """Build deterministic diverse restart initializations (plus optional extra random ones)."""
    cv_m = float(moments["cv_g"])  # type: ignore[arg-type]
    nu_m = float(moments["nu_hz"])  # type: ignore[arg-type]
    a_lock_default = 0.03 if lock_window_s is not None else 0.0

    templates: list[dict[str, float]] = [
        {
            "cv_g": cv_m,
            "pi1": 0.22,
            "tau_g_s": 0.10,
            "tau_s_s": 0.25,
            "onset_hz": 0.6,
            "a_lock": a_lock_default,
            "nu_hz": nu_m,
            "phi": 0.6 if n_neurons > 2 else 1.0,
        },
        {
            "cv_g": 0.35,
            "pi1": 0.20,
            "tau_g_s": 0.04,
            "tau_s_s": 0.15,
            "onset_hz": 1.0,
            "a_lock": 0.05 if lock_window_s is not None else 0.0,
            "nu_hz": 3.0,
            "phi": 0.85 if n_neurons > 2 else 1.0,
        },
        {
            "cv_g": 0.55,
            "pi1": 0.30,
            "tau_g_s": 0.25,
            "tau_s_s": 0.30,
            "onset_hz": 0.4,
            "a_lock": 0.02 if lock_window_s is not None else 0.0,
            "nu_hz": 8.0,
            "phi": 0.35 if n_neurons > 2 else 1.0,
        },
        {
            "cv_g": 0.10,
            "pi1": 0.20,
            "tau_g_s": 0.12,
            "tau_s_s": 0.20,
            "onset_hz": 0.8,
            "a_lock": 0.04 if lock_window_s is not None else 0.0,
            "nu_hz": 2.0,
            "phi": 0.50 if n_neurons > 2 else 1.0,
        },
        {
            "cv_g": 0.65,
            "pi1": 0.15,
            "tau_g_s": 0.15,
            "tau_s_s": 0.10,
            "onset_hz": 1.5,
            "a_lock": 0.06 if lock_window_s is not None else 0.0,
            "nu_hz": 6.0,
            "phi": 0.75 if n_neurons > 2 else 1.0,
        },
    ]

    if n_restarts <= len(templates):
        return templates[:n_restarts]

    local_rng = rng if rng is not None else np.random.default_rng(0)
    configs = list(templates)
    for _ in range(n_restarts - len(templates)):
        configs.append(
            {
                "cv_g": float(local_rng.uniform(0.08, 0.7)),
                "pi1": float(local_rng.uniform(0.12, 0.4)),
                "tau_g_s": float(np.exp(local_rng.uniform(math.log(0.02), math.log(0.4)))),
                "tau_s_s": float(np.exp(local_rng.uniform(math.log(0.05), math.log(0.5)))),
                "onset_hz": float(np.exp(local_rng.uniform(math.log(0.2), math.log(2.0)))),
                "a_lock": float(local_rng.uniform(0.01, 0.08)) if lock_window_s else 0.0,
                "nu_hz": float(np.exp(local_rng.uniform(math.log(1.0), math.log(12.0)))),
                "phi": float(local_rng.uniform(0.25, 0.9)) if n_neurons > 2 else 1.0,
            }
        )
    return configs


def _gain_only_log_likelihood(
    log_emiss_s0: torch.Tensor,
    pi_z: torch.Tensor,
    P_z: torch.Tensor,
) -> torch.Tensor:
    """Exact marginal log-likelihood of a K-state gain-only HMM (S == 0)."""
    B, K, T = log_emiss_s0.shape
    e_scaled, log_max = _scale_emissions(log_emiss_s0)
    v0 = pi_z.view(1, K) * e_scaled[:, :, 0]
    if T == 1:
        s0 = v0.sum(dim=-1)
        return log_max[:, 0] + torch.where(s0 > 0.0, torch.log(s0.clamp(min=1e-300)), -math.inf)

    mats = P_z.view(1, 1, K, K) * e_scaled[:, :, 1:].permute(0, 2, 1).unsqueeze(2)
    log_scale = log_max.sum(dim=-1)
    cur = mats
    while cur.shape[1] > 1:
        n = cur.shape[1]
        odd_tail = cur[:, -1:] if (n % 2 == 1) else None
        if odd_tail is not None:
            cur = cur[:, :-1]
        prod = cur[:, 0::2] @ cur[:, 1::2]
        mx = prod.amax(dim=(-2, -1), keepdim=True)
        pos = mx > 0.0
        safe_mx = torch.where(pos, mx, 1.0)
        prod = prod / safe_mx
        log_mx = torch.where(pos[:, :, 0, 0], torch.log(safe_mx[:, :, 0, 0]), -math.inf)
        log_scale = log_scale + log_mx.sum(dim=-1)
        cur = torch.cat((prod, odd_tail), dim=1) if odd_tail is not None else prod

    v_final = (v0.unsqueeze(1) @ cur[:, 0]).squeeze(1)
    sf = v_final.sum(dim=-1)
    return log_scale + torch.where(sf > 0.0, torch.log(sf.clamp(min=1e-300)), -math.inf)


def fit_hmm_ml(
    train: SpikeBatch,
    *,
    n_restarts: int = 5,
    max_iter: int = 60,
    rate_compensation: bool = True,
    include_synchrony: bool = True,
    fix_phi: float | None = None,
    lock_window_s: tuple[float, float] | None = None,
    init_gain_params: HMMParams | None = None,
    rng: np.random.Generator | None = None,
) -> FittedHMMResult:
    """Fit a two-gain-state HMM-MIP (or gain-only null HMM) by exact marginal maximum likelihood.

    Optimizes the exact log-likelihood ``log P(x | theta)`` via L-BFGS with smooth unconstrained
    reparameterizations in ``torch.float64``. When ``rate_compensation=True``, the feasibility
    bound ``q * phi < min(p_bg)`` is enforced smoothly inside the parameterization. For ``N == 2``,
    ``phi`` is fixed to ``1.0`` automatically unless ``fix_phi`` is provided explicitly.
    """
    if n_restarts < 1:
        raise ValueError(f"n_restarts must be >= 1, got {n_restarts}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    device = train.x.device
    dt = train.dt
    n_neurons = train.n_neurons
    n_steps = train.n_steps
    x_f = train.x.to(dtype=torch.float64)

    phi_fixed_val: float | None
    if not include_synchrony:
        phi_fixed_val = 1.0
    elif fix_phi is not None:
        if not (0.0 < fix_phi <= 1.0):
            raise ValueError(f"fix_phi must be in (0, 1], got {fix_phi}")
        phi_fixed_val = float(fix_phi)
    elif n_neurons == 2:
        phi_fixed_val = 1.0
    else:
        phi_fixed_val = None

    lock_slice: tuple[int, int] | None = None
    if include_synchrony and lock_window_s is not None:
        s0, s1 = lock_window_s
        duration_s = n_steps * dt
        if not (0.0 <= s0 < s1 <= duration_s + 1e-12):
            raise ValueError(
                f"lock_window_s={lock_window_s} must lie within [0, {duration_s}]"
            )
        i0 = max(0, min(n_steps, round(s0 / dt)))
        i1 = max(i0 + 1, min(n_steps, round(s1 / dt)))
        lock_slice = (i0, i1)

    moments = _moment_init_estimates(train)
    lam_emp = moments["lambda_bar"]
    assert isinstance(lam_emp, torch.Tensor)
    lam_min_emp = float(lam_emp.min().item())
    restart_cfgs = _build_restart_configs(n_restarts, moments, n_neurons, lock_window_s, rng)

    best_ll = -math.inf
    best_params: HMMParams | None = None
    restart_lls: list[float] = []

    if init_gain_params is not None and include_synchrony:
        null_a = (
            torch.zeros(n_steps, dtype=torch.float64, device=device)
            if lock_slice is not None
            else torch.tensor(0.0, dtype=torch.float64, device=device)
        )
        null_candidate = HMMParams(
            p_bg=init_gain_params.p_bg.detach().to(device=device, dtype=torch.float64),
            pi_z=init_gain_params.pi_z.detach().to(device=device, dtype=torch.float64),
            P_z=init_gain_params.P_z.detach().to(device=device, dtype=torch.float64),
            pi_s=torch.tensor([1.0, 0.0], dtype=torch.float64, device=device),
            a_t=null_a,
            b=torch.tensor(1.0, dtype=torch.float64, device=device),
            q=torch.tensor(0.0, dtype=torch.float64, device=device),
            phi=torch.tensor(
                phi_fixed_val if phi_fixed_val is not None else 1.0,
                dtype=torch.float64,
                device=device,
            ),
            dt=dt,
            rate_compensation=rate_compensation,
            lambda_bar=(
                init_gain_params.lambda_bar.detach().to(device=device, dtype=torch.float64)
                if init_gain_params.lambda_bar is not None
                else None
            ),
            gains=(
                init_gain_params.gains.detach().to(device=device, dtype=torch.float64)
                if init_gain_params.gains is not None
                else None
            ),
        )
        with torch.no_grad():
            null_log_emiss = compute_emission_log_probs(x_f, null_candidate, clamp_eps=1e-12)
            null_ll = float(
                forward_log_likelihood(
                    null_log_emiss,
                    null_candidate.pi_z,
                    null_candidate.P_z,
                    null_candidate.pi_s,
                    null_candidate.a_t,
                    null_candidate.b,
                )
                .sum()
                .item()
            )
        if math.isfinite(null_ll):
            best_ll = null_ll
            best_params = null_candidate

    restart_plan: list[tuple[bool, dict[str, float]]] = [
        (False, cfg) for cfg in restart_cfgs
    ]
    if init_gain_params is not None and include_synchrony:
        restart_plan.insert(0, (True, restart_cfgs[0]))

    for use_warm, cfg in restart_plan:
        if use_warm:
            assert init_gain_params is not None
            lam_init = (
                init_gain_params.lambda_bar.detach().to(device=device, dtype=torch.float64)
                if init_gain_params.lambda_bar is not None
                else lam_emp.clone().to(device=device)
            )
            p01_0 = min(0.999999, max(1e-9, float(init_gain_params.P_z[0, 1].item())))
            p10_0 = min(0.999999, max(1e-9, float(init_gain_params.P_z[1, 0].item())))
            if init_gain_params.gains is not None:
                g0_0 = max(1e-6, float(init_gain_params.gains[0].item()))
                g1_0 = max(g0_0, float(init_gain_params.gains[1].item()))
                dg_0 = max(1e-6, g1_0 / g0_0 - 1.0)
            else:
                g0_0 = 0.8
                dg_0 = 0.25
        else:
            lam_init = lam_emp.clone().to(device=device)
            pi1_0 = min(0.49, max(0.05, cfg["pi1"]))
            pi0_0 = 1.0 - pi1_0
            cv_0 = min(0.95, max(0.05, cfg["cv_g"]))
            g0_0 = max(0.05, 1.0 - cv_0 * math.sqrt(pi1_0 / pi0_0))
            g1_0 = 1.0 + cv_0 * math.sqrt(pi0_0 / pi1_0)
            dg_0 = max(0.05, g1_0 / g0_0 - 1.0)
            p01_0 = min(0.45, max(1e-5, dt * pi1_0 / cfg["tau_g_s"]))
            p10_0 = min(0.45, max(1e-5, dt * pi0_0 / cfg["tau_g_s"]))

        u_lam = torch.nn.Parameter(torch.log(torch.clamp(lam_init, min=1e-6)))
        u_p01 = torch.nn.Parameter(torch.tensor(_logit(p01_0), dtype=torch.float64, device=device))
        u_p10 = torch.nn.Parameter(torch.tensor(_logit(p10_0), dtype=torch.float64, device=device))
        u_dg = torch.nn.Parameter(
            torch.tensor(_inv_softplus(dg_0), dtype=torch.float64, device=device)
        )
        opt_params: list[torch.nn.Parameter] = [u_lam, u_p01, u_p10, u_dg]

        if include_synchrony:
            if use_warm:
                a_0 = 2e-3
                b_0 = min(0.45, max(1e-4, dt / 0.10))
                q_frac_0 = 0.05
            else:
                a_0 = min(0.45, max(1e-6, cfg["onset_hz"] * dt))
                b_0 = min(0.45, max(1e-5, dt / cfg["tau_s_s"]))
                phi_0 = phi_fixed_val if phi_fixed_val is not None else cfg["phi"]
                q_0 = min(0.45, max(1e-5, cfg["nu_hz"] * dt))
                if rate_compensation:
                    q_max_0 = min(0.999, 0.999 * (lam_min_emp * g0_0 * dt) / max(1e-6, phi_0))
                    q_frac_0 = min(0.92, max(1e-4, q_0 / max(1e-9, q_max_0)))
                else:
                    q_frac_0 = q_0

            u_a: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.tensor(_logit(a_0), dtype=torch.float64, device=device)
            )
            u_b: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.tensor(_logit(b_0), dtype=torch.float64, device=device)
            )
            u_q: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.tensor(_logit(q_frac_0), dtype=torch.float64, device=device)
            )
            opt_params.extend([u_a, u_b, u_q])

            if lock_slice is not None:
                a_lock_0 = 2e-3 if use_warm else max(1e-4, cfg["a_lock"])
                u_a_lock: torch.nn.Parameter | None = torch.nn.Parameter(
                    torch.tensor(_logit(a_lock_0), dtype=torch.float64, device=device)
                )
                opt_params.append(u_a_lock)
            else:
                u_a_lock = None

            if phi_fixed_val is None:
                u_phi: torch.nn.Parameter | None = torch.nn.Parameter(
                    torch.tensor(_logit(cfg["phi"]), dtype=torch.float64, device=device)
                )
                opt_params.append(u_phi)
            else:
                u_phi = None
        else:
            u_a = u_b = u_q = u_a_lock = u_phi = None

        def unpack_model(
            *,
            _u_lam: torch.nn.Parameter = u_lam,
            _u_p01: torch.nn.Parameter = u_p01,
            _u_p10: torch.nn.Parameter = u_p10,
            _u_dg: torch.nn.Parameter = u_dg,
            _u_a: torch.nn.Parameter | None = u_a,
            _u_b: torch.nn.Parameter | None = u_b,
            _u_q: torch.nn.Parameter | None = u_q,
            _u_a_lock: torch.nn.Parameter | None = u_a_lock,
            _u_phi: torch.nn.Parameter | None = u_phi,
        ) -> HMMParams:
            p01 = torch.sigmoid(_u_p01)
            p10 = torch.sigmoid(_u_p10)
            pi1 = p01 / (p01 + p10)
            pi0 = 1.0 - pi1
            pi_z = torch.stack((pi0, pi1))
            P_z = torch.stack((torch.stack((1.0 - p01, p01)), torch.stack((p10, 1.0 - p10))))

            dg = torch.nn.functional.softplus(_u_dg)
            norm_g = pi0 + pi1 * (1.0 + dg)
            g0 = 1.0 / norm_g
            g1 = (1.0 + dg) / norm_g
            gains = torch.stack((g0, g1))

            max_lam = 0.999 / (g1 * dt)
            lam = torch.minimum(torch.exp(_u_lam), max_lam)
            p_bg = gains.unsqueeze(1) * lam.unsqueeze(0) * dt

            if not include_synchrony:
                return HMMParams(
                    p_bg=p_bg,
                    pi_z=pi_z,
                    P_z=P_z,
                    pi_s=torch.tensor([1.0, 0.0], dtype=torch.float64, device=device),
                    a_t=torch.tensor(0.0, dtype=torch.float64, device=device),
                    b=torch.tensor(1.0, dtype=torch.float64, device=device),
                    q=torch.tensor(0.0, dtype=torch.float64, device=device),
                    phi=torch.tensor(1.0, dtype=torch.float64, device=device),
                    dt=dt,
                    rate_compensation=rate_compensation,
                    lambda_bar=lam,
                    gains=gains,
                )

            assert _u_a is not None and _u_b is not None and _u_q is not None
            a_base = torch.sigmoid(_u_a)
            b_val = torch.sigmoid(_u_b)
            p_s0 = a_base / (a_base + b_val)
            pi_s = torch.stack((1.0 - p_s0, p_s0))

            if lock_slice is not None and _u_a_lock is not None:
                a_lock = a_base + (1.0 - a_base) * torch.sigmoid(_u_a_lock)
                a_seq = a_base.expand(n_steps).clone()
                a_seq[lock_slice[0] : lock_slice[1]] = a_lock
                a_tensor = a_seq
            else:
                a_tensor = a_base

            if phi_fixed_val is not None:
                phi_val = torch.tensor(phi_fixed_val, dtype=torch.float64, device=device)
            else:
                assert _u_phi is not None
                phi_val = torch.sigmoid(_u_phi)

            if rate_compensation:
                q_max = torch.clamp(0.999 * p_bg.min() / torch.clamp(phi_val, min=1e-6), max=0.999)
                q_val = q_max * torch.sigmoid(_u_q)
            else:
                q_val = torch.sigmoid(_u_q)

            return HMMParams(
                p_bg=p_bg,
                pi_z=pi_z,
                P_z=P_z,
                pi_s=pi_s,
                a_t=a_tensor,
                b=b_val,
                q=q_val,
                phi=phi_val,
                dt=dt,
                rate_compensation=rate_compensation,
                lambda_bar=lam,
                gains=gains,
            )

        def eval_total_ll(_unpack: object = unpack_model) -> torch.Tensor:
            m = _unpack()  # type: ignore[operator]
            if not include_synchrony:
                p_bg_c = torch.clamp(m.p_bg, 1e-12, 1.0 - 1e-12)
                ll_s0 = _bernoulli_log_prob_sum(x_f, p_bg_c)
                return _gain_only_log_likelihood(ll_s0, m.pi_z, m.P_z).sum()
            log_emiss = compute_emission_log_probs(x_f, m, clamp_eps=1e-12)
            return forward_log_likelihood(log_emiss, m.pi_z, m.P_z, m.pi_s, m.a_t, m.b).sum()

        optimizer = torch.optim.LBFGS(
            opt_params,
            lr=1.0,
            max_iter=max_iter,
            history_size=20,
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        with torch.no_grad():
            init_ll = float(eval_total_ll().item())
            init_state = [p.detach().clone() for p in opt_params]

        def closure(
            _opt: torch.optim.LBFGS = optimizer,
            _eval: object = eval_total_ll,
        ) -> torch.Tensor:
            _opt.zero_grad()
            loss = -_eval()  # type: ignore[operator]
            loss.backward()
            return loss

        try:
            optimizer.step(closure)
            with torch.no_grad():
                final_ll = float(eval_total_ll().item())
        except RuntimeError:
            final_ll = -math.inf

        if not math.isfinite(final_ll) or final_ll < init_ll:
            with torch.no_grad():
                for p_var, p_init in zip(opt_params, init_state, strict=True):
                    p_var.copy_(p_init)
                final_ll = init_ll

        restart_lls.append(final_ll)
        if final_ll > best_ll:
            best_ll = final_ll
            with torch.no_grad():
                m_best = unpack_model()
                lam_best = (
                    None if m_best.lambda_bar is None else m_best.lambda_bar.detach().clone()
                )
                gains_best = None if m_best.gains is None else m_best.gains.detach().clone()
                best_params = HMMParams(
                    p_bg=m_best.p_bg.detach().clone(),
                    pi_z=m_best.pi_z.detach().clone(),
                    P_z=m_best.P_z.detach().clone(),
                    pi_s=m_best.pi_s.detach().clone(),
                    a_t=m_best.a_t.detach().clone(),
                    b=m_best.b.detach().clone(),
                    q=m_best.q.detach().clone(),
                    phi=m_best.phi.detach().clone(),
                    dt=m_best.dt,
                    rate_compensation=m_best.rate_compensation,
                    lambda_bar=lam_best,
                    gains=gains_best,
                )

    assert best_params is not None
    return FittedHMMResult(
        params=best_params,
        log_likelihood=best_ll,
        restart_log_likelihoods=tuple(restart_lls),
        phi_fixed=phi_fixed_val is not None,
        include_synchrony=include_synchrony,
        lock_window_s=lock_window_s if include_synchrony else None,
    )


class _BaseFittedHMMObserver(_BaseHMMObserver):
    """Shared ML-fitting logic for O1f and O2f."""

    def __init__(
        self,
        *,
        n_restarts: int = 5,
        max_iter: int = 60,
        rate_compensation: bool = True,
        fix_phi: float | None = None,
        lock_window_s: tuple[float, float] | None = None,
        score_type: ScoreType = "prob",
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(params=None, score_type=score_type)
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.rate_compensation = rate_compensation
        self.fix_phi = fix_phi
        self.lock_window_s = lock_window_s
        self.rng = rng
        self.fit_result_: FittedHMMResult | None = None

    @classmethod
    def from_fitted(
        cls,
        result: FittedHMMResult,
        *,
        score_type: ScoreType = "prob",
    ) -> _BaseFittedHMMObserver:
        """Construct an observer directly from a pre-fitted ``FittedHMMResult``."""
        obs = cls(
            rate_compensation=result.params.rate_compensation,
            lock_window_s=result.lock_window_s,
            score_type=score_type,
        )
        obs.fit_result_ = result
        obs.params = result.params
        return obs

    def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None:
        """Fit HMM parameters by maximum likelihood on ``train`` (ignoring ``truth``)."""
        del truth
        result = fit_hmm_ml(
            train,
            n_restarts=self.n_restarts,
            max_iter=self.max_iter,
            rate_compensation=self.rate_compensation,
            include_synchrony=True,
            fix_phi=self.fix_phi,
            lock_window_s=self.lock_window_s,
            rng=self.rng,
        )
        self.fit_result_ = result
        self.params = result.params


class O1fObserver(_BaseFittedHMMObserver):
    """Maximum-likelihood fitted offline HMM smoother (O1f)."""

    name = "O1f"
    causal = False

    def _compute_posterior(self, batch: SpikeBatch) -> torch.Tensor:
        p = self._require_params().to(batch.x.device)
        log_emiss = compute_emission_log_probs(batch.x, p)
        gamma, _ = forward_backward_smoother(log_emiss, p.pi_z, p.P_z, p.pi_s, p.a_t, p.b)
        return gamma


class O2fObserver(_BaseFittedHMMObserver):
    """Maximum-likelihood fitted causal forward filter (O2f)."""

    name = "O2f"
    causal = True

    def _compute_posterior(self, batch: SpikeBatch) -> torch.Tensor:
        p = self._require_params().to(batch.x.device)
        log_emiss = compute_emission_log_probs(batch.x, p)
        alpha, _ = forward_filter(log_emiss, p.pi_z, p.P_z, p.pi_s, p.a_t, p.b)
        return alpha


HMMOfflineSmoother = O1Observer
HMMForwardFilter = O2Observer
HMMFixedLagSmoother = O2LagObserver
OracleRateObserver = O2StarObserver
HMMFittedSmoother = O1fObserver
HMMFittedForwardFilter = O2fObserver

__all__ = [
    "FittedHMMResult",
    "HMMFittedForwardFilter",
    "HMMFittedSmoother",
    "HMMFixedLagSmoother",
    "HMMForwardFilter",
    "HMMOfflineSmoother",
    "HMMParams",
    "O1Observer",
    "O1fObserver",
    "O2LagObserver",
    "O2Observer",
    "O2StarObserver",
    "O2fObserver",
    "OracleRateObserver",
    "ScoreType",
    "compute_emission_log_probs",
    "fit_hmm_ml",
    "fixed_lag_smoother",
    "forward_backward_smoother",
    "forward_filter",
    "forward_log_likelihood",
    "oracle_rate_filter",
]
