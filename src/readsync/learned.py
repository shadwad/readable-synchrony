"""Trained causal observers (L-SNN and L-GRU), delay inspection, and training harness."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from readsync.generate import generate_batch
from readsync.seeds import make_rngs
from readsync.types import (
    Condition,
    GenParams,
    GridConfig,
    ObserverOutput,
    ObserversConfig,
    Phase,
    SpikeBatch,
    Truth,
    load_observers_config,
)


@dataclass(frozen=True)
class LearnedTrainingConfig:
    """Training, annealing, and compute-budget settings for learned causal observers."""

    role: str = "secondary"
    dtype: str = "float32"
    batch_size: int = 32
    max_epochs: int = 30
    early_stopping_patience: int = 5
    max_wall_minutes: float = 60.0
    learning_rate: float = 1e-3
    delay_lr_mult: float = 10.0
    max_pos_weight: float = 15.0
    rate_reg_weight: float = 0.05
    sigma_start_ms: float = 8.0
    sigma_end_ms: float = 0.5
    tbptt_steps: int = 250
    curriculum_frac: float = 0.30
    anneal_end_frac: float = 0.65

    @classmethod
    def from_observers_config(cls, obs_cfg: ObserversConfig) -> LearnedTrainingConfig:
        """Construct training budget settings directly from validated ``ObserversConfig``."""
        spec = obs_cfg.learned
        return cls(
            role=spec.role,
            dtype=spec.dtype,
            batch_size=spec.batch_size,
            max_epochs=spec.max_epochs,
            early_stopping_patience=spec.early_stopping_patience,
            max_wall_minutes=spec.max_wall_minutes,
        )


def load_learned_training_config(path: str | Path) -> LearnedTrainingConfig:
    """Load validated training budget settings from an observers YAML file."""
    return LearnedTrainingConfig.from_observers_config(load_observers_config(path))


def _fast_sigmoid_spike(u: torch.Tensor, beta: float = 10.0) -> torch.Tensor:
    """Heaviside step forward with unit-peak SuperSpike surrogate gradient backward.

    The surrogate ``soft(u) = u / (1 + beta * |u|)`` has derivative
    ``1 / (1 + beta * |u|)^2`` which peaks at ``1.0`` at threshold ``u = 0``.
    """
    soft = u / (1.0 + beta * torch.abs(u))
    return (u >= 0.0).to(dtype=u.dtype) - soft.detach() + soft


def _lif_eval_loop(
    inp_drive: torch.Tensor,
    w_rec_eff_t: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    alpha_m: float,
    alpha_r: float,
    v_reset: float,
    *,
    return_on_cpu: bool = False,
) -> torch.Tensor:
    """Fast CPU-NumPy evaluation loop for recurrent LIF + leaky readout.

    Runs on CPU regardless of the model device to avoid thousands of tiny
    per-timestep GPU kernel launches while keeping exact parity with training.
    """
    bsz, n_steps, hidden_sz = inp_drive.shape
    inp_np = inp_drive.detach().to(device="cpu", dtype=torch.float32).numpy()
    w_rec_np = w_rec_eff_t.detach().to(device="cpu", dtype=torch.float32).numpy()
    w_out_np = w_out.squeeze(0).detach().to(device="cpu", dtype=torch.float32).numpy()
    b_val = float(b_out.squeeze(0).detach().to(device="cpu").item())

    v_np = np.zeros((bsz, hidden_sz), dtype=np.float32)
    z_np = np.zeros((bsz, hidden_sz), dtype=np.float32)
    r_np = np.zeros((bsz,), dtype=np.float32)
    logits_np = np.empty((bsz, n_steps), dtype=np.float32)

    for t in range(n_steps):
        v_np = alpha_m * v_np + inp_np[:, t, :] + z_np @ w_rec_np - v_reset * z_np
        z_np = (v_np >= 1.0).astype(np.float32)
        r_np = alpha_r * r_np + z_np @ w_out_np
        logits_np[:, t] = r_np + b_val

    out = torch.from_numpy(logits_np)
    if return_on_cpu or inp_drive.device.type == "cpu":
        return out
    return out.to(device=inp_drive.device, dtype=inp_drive.dtype)


def build_lagged_target(truth_s: torch.Tensor, lag_steps: int) -> torch.Tensor:
    """Shift binary episode state ``S`` forward by ``lag_steps`` for causal ``S_{t-L}`` targets."""
    tgt = torch.zeros(truth_s.shape, dtype=torch.float32, device=truth_s.device)
    if lag_steps <= 0:
        tgt.copy_(truth_s.to(dtype=torch.float32))
    elif lag_steps < truth_s.shape[1]:
        tgt[:, lag_steps:] = truth_s[:, :-lag_steps].to(dtype=torch.float32)
    return tgt


class LearnableCausalDelayConv(nn.Module):
    """Depthwise causal delay layer using DCLS Gaussian kernels during training.

    Delays are initialized symmetrically around ``0.5 * max_delay_steps`` with
    small zero-mean perturbations so any learned branch offset or inter-neuron
    stagger arises from training rather than initialization bias.
    """

    def __init__(
        self,
        in_channels: int,
        *,
        n_branches: int = 2,
        max_delay_steps: int = 50,
        dt_s: float = 0.001,
        init_sigma_steps: float = 6.0,
    ) -> None:
        super().__init__()
        if in_channels < 1 or n_branches < 1 or max_delay_steps < 0:
            raise ValueError("Invalid delay convolution dimensions")
        self.in_channels = int(in_channels)
        self.n_branches = int(n_branches)
        self.max_delay_steps = int(max_delay_steps)
        self.dt_s = float(dt_s)
        self.kernel_size = self.max_delay_steps + 1
        self.register_buffer(
            "sigma_steps", torch.tensor(float(init_sigma_steps), dtype=torch.float32)
        )
        # Reversed lag indices [K-1, ..., 0] align index (K-1-d) with causal delay d.
        lags = torch.arange(self.kernel_size - 1, -1, -1, dtype=torch.float32)
        self.register_buffer("lags", lags)

        # Symmetric centered initialization (raw ~ N(0, 0.08) -> delays ~ mid +/- 2%).
        raw_init = torch.randn((in_channels * n_branches,), dtype=torch.float32) * 0.08
        self.raw_delays = nn.Parameter(raw_init)
        self.register_buffer(
            "init_delays_steps", self.delays_steps(rounded=False).detach().clone()
        )

    def delays_steps(self, *, rounded: bool = False) -> torch.Tensor:
        """Return effective non-negative causal delays ``[in_channels, n_branches]``."""
        if self.max_delay_steps == 0:
            return torch.zeros(
                (self.in_channels, self.n_branches),
                dtype=torch.float32,
                device=self.raw_delays.device,
            )
        cont = float(self.max_delay_steps) * torch.sigmoid(self.raw_delays)
        out = torch.round(cont) if rounded else cont
        return out.view(self.in_channels, self.n_branches)

    def _kernels(self, *, hard: bool) -> torch.Tensor:
        total_out = self.in_channels * self.n_branches
        if self.kernel_size == 1:
            return torch.ones((total_out, 1, 1), dtype=torch.float32, device=self.raw_delays.device)
        d = self.delays_steps(rounded=hard).reshape(total_out, 1)
        if hard:
            idx = (self.kernel_size - 1) - d.to(dtype=torch.int64)
            kern = torch.zeros(
                (total_out, self.kernel_size), dtype=torch.float32, device=d.device
            )
            kern.scatter_(1, idx, 1.0)
            return kern.unsqueeze(1)
        sigma = torch.clamp(self.sigma_steps, min=0.25)
        diff = self.lags.unsqueeze(0) - d
        kern = torch.exp(-0.5 * (diff / sigma) ** 2)
        kern = kern / torch.clamp(kern.sum(dim=1, keepdim=True), min=1e-8)
        return kern.unsqueeze(1)

    def forward(self, x: torch.Tensor, *, hard_delays: bool | None = None) -> torch.Tensor:
        """Apply causal delay filtering ``[B, in_channels, T] -> [B, C*K, T]``."""
        use_hard = (not self.training) if hard_delays is None else hard_delays
        x_rep = x.repeat_interleave(self.n_branches, dim=1)
        padded = F.pad(x_rep, (self.kernel_size - 1, 0))
        kern = self._kernels(hard=use_hard)
        return F.conv1d(padded, kern, groups=self.in_channels * self.n_branches)


class _BaseLearnedObserver(nn.Module):
    """Shared causal padding, Observer protocol, and scoring interface."""

    causal: bool = True

    def __init__(self, *, in_channels: int, dt_s: float, train_lag_s: float, name: str) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.dt_s = float(dt_s)
        self.train_lag_s = float(train_lag_s)
        self.name = name

    def pad_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-pad neuron axis ``[B, N, T]`` to ``[B, in_channels, T]`` in ``float32``."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input [trials, N, T], got shape {tuple(x.shape)}")
        if x.shape[1] > self.in_channels:
            raise ValueError(
                f"Input has {x.shape[1]} neurons exceeding model in_channels={self.in_channels}"
            )
        param_dev = next(self.parameters()).device
        x_f = x.to(device=param_dev, dtype=torch.float32)
        if x_f.shape[1] == self.in_channels:
            return x_f
        pad_n = self.in_channels - x_f.shape[1]
        return F.pad(x_f, (0, 0, 0, pad_n))

    def forward_logits(
        self,
        x: torch.Tensor,
        *,
        hard_delays: bool | None = None,
        tbptt_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError

    def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None:
        """Fit or fine-tune observer weights on a labeled ``SpikeBatch``."""
        if truth is None:
            raise ValueError(f"{self.name}.fit() requires ground-truth Truth labels")
        if not math.isclose(train.dt, self.dt_s, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"SpikeBatch dt={train.dt} != model dt_s={self.dt_s}")
        param_dev = next(self.parameters()).device
        train_cfg = LearnedTrainingConfig(max_epochs=3, batch_size=min(16, train.n_trials))
        opt = _build_optimizer(self, train_cfg)
        self.train()
        x_t = train.x.to(device=param_dev, dtype=torch.float32)
        s_t = truth.S.to(device=param_dev)
        batch_sz = max(1, min(train_cfg.batch_size, train.n_trials))
        for _ in range(train_cfg.max_epochs):
            for start in range(0, train.n_trials, batch_sz):
                opt.zero_grad()
                loss, _, _ = _compute_training_loss(
                    self,
                    x_t[start : start + batch_sz],
                    s_t[start : start + batch_sz],
                    train_cfg=train_cfg,
                )
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
                    opt.step()
        self.eval()

    def score(self, batch: SpikeBatch, *, max_chunk_trials: int = 16) -> torch.Tensor:
        """Return causal probability scores ``[trials, T]`` in ``float64`` on CPU."""
        if not math.isclose(batch.dt, self.dt_s, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"SpikeBatch dt={batch.dt} != model dt_s={self.dt_s}")
        was_training = self.training
        self.eval()
        chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, batch.n_trials, max_chunk_trials):
                end = min(batch.n_trials, start + max_chunk_trials)
                logits, _ = self.forward_logits(batch.x[start:end], hard_delays=True)
                logits_f64 = logits.detach().to(device="cpu", dtype=torch.float64)
                chunks.append(torch.sigmoid(logits_f64))
        if was_training:
            self.train()
        return torch.cat(chunks, dim=0)

    def score_output(self, batch: SpikeBatch) -> ObserverOutput:
        """Return structured ``ObserverOutput`` compatible with downstream calibration/metrics."""
        return ObserverOutput(
            scores=self.score(batch),
            observer_name=self.name,
            causal=True,
            lag_s=0.0,
            metadata={"train_lag_s": self.train_lag_s, "in_channels": self.in_channels},
        )


class LSNNObserver(_BaseLearnedObserver):
    """Causal spiking observer with DCLS delays, recurrent LIF layer, and leaky readout."""

    def __init__(
        self,
        in_channels: int = 50,
        *,
        hidden_size: int = 64,
        max_delay_s: float = 0.050,
        dt_s: float = 0.001,
        n_branches: int = 2,
        target_rate_hz: tuple[float, float] = (1.0, 20.0),
        train_lag_s: float = 0.025,
        tau_mem_s: float = 0.015,
        tau_read_s: float = 0.015,
        name: str = "L-SNN",
    ) -> None:
        super().__init__(in_channels=in_channels, dt_s=dt_s, train_lag_s=train_lag_s, name=name)
        self.hidden_size = int(hidden_size)
        self.max_delay_s = float(max_delay_s)
        self.n_branches = int(n_branches)
        self.target_rate_hz = (float(target_rate_hz[0]), float(target_rate_hz[1]))
        self.alpha_m = math.exp(-dt_s / tau_mem_s)
        self.alpha_r = math.exp(-dt_s / tau_read_s)
        self.v_reset = 1.0

        max_steps = round(self.max_delay_s / dt_s)
        self.delay_conv = LearnableCausalDelayConv(
            in_channels, n_branches=n_branches, max_delay_steps=max_steps, dt_s=dt_s
        )
        self.w_in = nn.Linear(in_channels * n_branches, self.hidden_size)
        self.w_rec = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        nn.init.orthogonal_(self.w_rec.weight, gain=0.25)
        rec_mask = 1.0 - torch.eye(self.hidden_size, dtype=torch.float32)
        self.register_buffer("_rec_mask", rec_mask)
        with torch.no_grad():
            self.w_rec.weight.mul_(self._rec_mask)

        self.readout = nn.Linear(self.hidden_size, 1)
        # Initialize bias to a conservative negative logit (eliminating t=0 transient).
        nn.init.constant_(self.readout.bias, -2.5)

    def _effective_w_rec(self) -> torch.Tensor:
        return self.w_rec.weight * self._rec_mask

    def set_delay_sigma_ms(self, sigma_ms: float) -> None:
        """Update DCLS Gaussian smoothing width in milliseconds."""
        self.delay_conv.sigma_steps.fill_(max(0.25, float(sigma_ms) / (1000.0 * self.dt_s)))

    def learned_delays_ms(self, *, rounded: bool = True) -> np.ndarray:
        """Return learned causal delays in ms with shape ``[in_channels, n_branches]``."""
        with torch.no_grad():
            d_steps = self.delay_conv.delays_steps(rounded=rounded)
            return (d_steps * (1000.0 * self.dt_s)).detach().cpu().numpy()

    def init_delays_ms(self) -> np.ndarray:
        """Return initial causal delays in ms with shape ``[in_channels, n_branches]``."""
        with torch.no_grad():
            return (
                (self.delay_conv.init_delays_steps * (1000.0 * self.dt_s)).detach().cpu().numpy()
            )

    def forward_logits(
        self,
        x: torch.Tensor,
        *,
        hard_delays: bool | None = None,
        tbptt_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x_pad = self.pad_inputs(x)
        delayed = self.delay_conv(x_pad, hard_delays=hard_delays)  # [B, C*K, T]
        inp_drive = self.w_in(delayed.transpose(1, 2))  # [B, T, H]
        w_rec_eff = self._effective_w_rec()

        use_hard = (not self.training) if hard_delays is None else hard_delays
        if use_hard and not self.training and not x_pad.requires_grad:
            logits = _lif_eval_loop(
                inp_drive,
                w_rec_eff.t().contiguous(),
                self.readout.weight.contiguous(),
                self.readout.bias.contiguous(),
                self.alpha_m,
                self.alpha_r,
                self.v_reset,
            )
            return logits, {}

        bsz, n_steps, _ = inp_drive.shape
        v = torch.zeros((bsz, self.hidden_size), dtype=inp_drive.dtype, device=inp_drive.device)
        z = torch.zeros((bsz, self.hidden_size), dtype=inp_drive.dtype, device=inp_drive.device)
        r = torch.zeros((bsz,), dtype=inp_drive.dtype, device=inp_drive.device)
        spike_sum = torch.zeros((self.hidden_size,), dtype=inp_drive.dtype, device=inp_drive.device)
        w_rec_t = w_rec_eff.t()
        w_out_vec = self.readout.weight.squeeze(0)
        b_out = self.readout.bias.squeeze(0)

        step_logits: list[torch.Tensor] = []
        do_tbptt = self.training and tbptt_steps is not None and tbptt_steps > 0
        for t in range(n_steps):
            if do_tbptt and t > 0 and (t % tbptt_steps == 0):
                v = v.detach()
                z = z.detach()
                r = r.detach()
            # Detached reset guarantees contractive diagonal Jacobian alpha_m in (0, 1).
            v = self.alpha_m * v + inp_drive[:, t, :] + torch.matmul(z, w_rec_t) - (
                self.v_reset * z.detach()
            )
            z = _fast_sigmoid_spike(v - 1.0)
            spike_sum = spike_sum + z.mean(dim=0)
            r = self.alpha_r * r + torch.matmul(z, w_out_vec)
            step_logits.append(r + b_out)

        logits = torch.stack(step_logits, dim=1)
        mean_rate_hz = (spike_sum / max(1, n_steps)) / self.dt_s
        return logits, {"mean_rate_hz": mean_rate_hz}


class LGRUObserver(_BaseLearnedObserver):
    """Causal multi-layer GRU observer baseline in float32."""

    def __init__(
        self,
        in_channels: int = 50,
        *,
        num_layers: int = 2,
        hidden_size: int = 64,
        dt_s: float = 0.001,
        train_lag_s: float = 0.025,
        name: str = "L-GRU",
    ) -> None:
        super().__init__(in_channels=in_channels, dt_s=dt_s, train_lag_s=train_lag_s, name=name)
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.gru = nn.GRU(
            in_channels,
            self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(self.hidden_size, 1)
        nn.init.constant_(self.head.bias, -2.5)

    def forward_logits(
        self,
        x: torch.Tensor,
        *,
        hard_delays: bool | None = None,
        tbptt_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del hard_delays, tbptt_steps
        x_pad = self.pad_inputs(x)  # [B, C, T]
        out, _ = self.gru(x_pad.transpose(1, 2))  # [B, T, H]
        logits = self.head(out).squeeze(-1)  # [B, T]
        return logits, {}


def build_learned_observer(
    family: str,
    obs_cfg: ObserversConfig,
    *,
    in_channels: int = 50,
    dt_s: float = 0.001,
    init_seed: int | None = None,
) -> _BaseLearnedObserver:
    """Construct ``L-SNN`` or ``L-GRU`` from ``ObserversConfig.learned`` deterministically."""
    spec = obs_cfg.learned

    def _construct() -> _BaseLearnedObserver:
        if family == "L-SNN":
            return LSNNObserver(
                in_channels=in_channels,
                hidden_size=spec.lsnn_hidden_size,
                max_delay_s=spec.lsnn_max_delay_s,
                dt_s=dt_s,
                target_rate_hz=spec.lsnn_target_rate_hz,
                train_lag_s=spec.lsnn_train_lag_s,
            )
        if family == "L-GRU":
            return LGRUObserver(
                in_channels=in_channels,
                num_layers=spec.lgru_num_layers,
                hidden_size=spec.lgru_hidden_size,
                dt_s=dt_s,
                train_lag_s=spec.lgru_train_lag_s,
            )
        raise ValueError(f"Unknown learned observer family: {family!r}")

    if init_seed is None:
        return _construct()

    rng_pack = make_rngs("dev", f"init_{family}_{in_channels}", int(init_seed), stream="init")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(rng_pack.torch_seed)
        return _construct()


def _build_optimizer(
    model: _BaseLearnedObserver, train_cfg: LearnedTrainingConfig
) -> torch.optim.Optimizer:
    """Build Adam optimizer with dedicated learning-rate scaling on DCLS delay parameters."""
    if isinstance(model, LSNNObserver):
        delay_params = [model.delay_conv.raw_delays]
        delay_ids = {id(p) for p in delay_params}
        other_params = [p for p in model.parameters() if id(p) not in delay_ids]
        return torch.optim.Adam(
            [
                {"params": other_params, "lr": train_cfg.learning_rate},
                {
                    "params": delay_params,
                    "lr": train_cfg.learning_rate * train_cfg.delay_lr_mult,
                },
            ]
        )
    return torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)


def _rate_band_penalty(
    mean_rate_hz: torch.Tensor, rate_bounds_hz: tuple[float, float]
) -> torch.Tensor:
    """Symmetric quadratic penalty outside ``[lo, hi]`` Hz to prevent silent or bursting units."""
    lo, hi = rate_bounds_hz
    below = F.relu(lo - mean_rate_hz) / max(1.0, lo)
    above = F.relu(mean_rate_hz - hi) / max(1.0, hi - lo)
    return torch.mean(below**2 + above**2)


def _compute_training_loss(
    model: _BaseLearnedObserver,
    x: torch.Tensor,
    truth_s: torch.Tensor,
    *,
    train_cfg: LearnedTrainingConfig,
    hard_delays: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    lag_steps = round(model.train_lag_s / model.dt_s)
    target = build_lagged_target(truth_s.to(device=x.device), lag_steps)
    n_pos = float(target.sum().item())
    n_tot = float(target.numel())
    n_neg = max(1.0, n_tot - n_pos)
    pos_w = min(train_cfg.max_pos_weight, n_neg / max(1.0, n_pos))
    pos_tensor = torch.tensor(pos_w, dtype=torch.float32, device=x.device)

    tbptt = train_cfg.tbptt_steps if model.training else None
    logits, aux = model.forward_logits(x, hard_delays=hard_delays, tbptt_steps=tbptt)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_tensor)
    total = bce
    metrics: dict[str, float] = {}
    if isinstance(model, LSNNObserver) and "mean_rate_hz" in aux:
        rates = aux["mean_rate_hz"]
        total = total + train_cfg.rate_reg_weight * _rate_band_penalty(
            rates, model.target_rate_hz
        )
        metrics["hidden_rate_mean_hz"] = float(rates.detach().mean().item())
        metrics["hidden_rate_min_hz"] = float(rates.detach().min().item())
        metrics["hidden_rate_max_hz"] = float(rates.detach().max().item())
    return total, bce, metrics


def _max_feasible_nu(
    lam: float, cv_g: float, phi: float, gain_state_probs: tuple[float, float]
) -> float:
    p1, p2 = gain_state_probs
    g1 = 1.0 - cv_g * math.sqrt(p2 / p1)
    if g1 <= 0.0:
        return 0.0
    return 0.85 * g1 * lam / max(1e-6, phi)


def generate_e5_sequences(
    grid_cfg: GridConfig,
    *,
    seeds: Sequence[int],
    n_sequences: int,
    sequence_s: float,
    in_channels: int,
    seed_phase: Phase = "dev",
    stream: str = "train",
    curriculum_easy_only: bool = False,
    permute_channels: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate domain-randomized realistic sequences padded to ``in_channels``.

    Uses ``seed_phase`` (strictly ``"dev"`` by default) and ``make_rngs`` for
    reproducible parameter sampling and balanced random channel assignment.
    """
    if not seeds:
        raise ValueError("seeds must be non-empty")
    rng = make_rngs(seed_phase, f"e5_domrand_{stream}", int(seeds[0]), stream="sample").numpy_rng
    n_choices = [n for n in grid_cfg.n_neurons if n <= in_channels] or [min(in_channels, 5)]
    phi_choices = (
        [p for p in grid_cfg.phi if p >= 0.6] or list(grid_cfg.phi)
        if curriculum_easy_only
        else list(grid_cfg.phi)
    )
    nu_choices = (
        [v for v in grid_cfg.nu_hz if v >= 3.0] or list(grid_cfg.nu_hz)
        if curriculum_easy_only
        else list(grid_cfg.nu_hz)
    )
    cv_choices = [c for c in grid_cfg.cv_g if c <= 0.5 + 1e-12] or [min(grid_cfg.cv_g)]
    lam_choices = list(grid_cfg.lambda_bar_hz)
    tg_choices = list(grid_cfg.tau_g_s)
    ts_choices = list(grid_cfg.tau_s_s)

    n_steps = round(sequence_s / grid_cfg.dt_s)
    x_buf = torch.zeros((n_sequences, in_channels, n_steps), dtype=torch.float32)
    s_buf = torch.zeros((n_sequences, n_steps), dtype=torch.bool)

    for idx in range(n_sequences):
        n_neu = int(n_choices[0])
        phi = float(phi_choices[0])
        nu = float(nu_choices[0])
        lam = float(lam_choices[0])
        cv_g = float(cv_choices[0])
        tau_g = float(tg_choices[0])
        tau_s = float(ts_choices[0])
        for attempt in range(40):
            n_neu = int(rng.choice(n_choices))
            phi = float(rng.choice(phi_choices))
            nu = float(rng.choice(nu_choices))
            lam = float(rng.choice(lam_choices))
            cv_g = float(rng.choice(cv_choices))
            tau_g = float(rng.choice(tg_choices))
            tau_s = float(rng.choice(ts_choices))
            feasible = (
                not grid_cfg.rate_compensation
                or GenParams.is_rate_compensation_feasible(
                    lam, cv_g, nu, phi, grid_cfg.gain_state_probs
                )
            )
            if feasible:
                break
            if attempt == 39:
                nu_cap = _max_feasible_nu(lam, cv_g, phi, grid_cfg.gain_state_probs)
                if nu_cap > 0.0:
                    nu = min(nu, nu_cap)
                else:
                    cv_g = 0.0
                    nu = min(nu, 0.5 * lam / max(1e-6, phi))

        p = GenParams(
            n_neurons=n_neu,
            phi=phi,
            nu=nu,
            lambda_bar=lam,
            cv_g=cv_g,
            tau_g=tau_g,
            tau_s=tau_s,
            dt=grid_cfg.dt_s,
            rate_compensation=grid_cfg.rate_compensation,
            gain_state_probs=grid_cfg.gain_state_probs,
        )
        cond = Condition(
            name=f"e5_domrand_{stream}_{idx}",
            regime="ongoing",
            gen_params=p,
            duration_s=sequence_s,
            n_trials=1,
            onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
        )
        seed_val = int(seeds[idx % len(seeds)])
        rngs = make_rngs(seed_phase, cond.condition_hash(), seed_val, stream=f"{stream}_{idx}")
        b, tr = generate_batch(cond, rngs)
        spikes_f = b.x[0].to(dtype=torch.float32)
        if permute_channels and n_neu < in_channels:
            ch_idx = rng.choice(in_channels, size=n_neu, replace=False)
            x_buf[idx, torch.as_tensor(ch_idx, dtype=torch.int64), :] = spikes_f
        else:
            x_buf[idx, :n_neu, :] = spikes_f
        s_buf[idx, :] = tr.S[0]
    return x_buf, s_buf


def train_learned_observer(
    model: _BaseLearnedObserver,
    grid_cfg: GridConfig,
    *,
    train_cfg: LearnedTrainingConfig,
    device: str = "auto",
    n_train_sequences: int = 128,
    n_val_sequences: int = 32,
    sequence_s: float = 2.0,
    checkpoint_path: Path | None = None,
    use_curriculum: bool = True,
    train_phase: Phase = "dev",
    train_seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Train ``L-SNN`` or ``L-GRU`` strictly on development seeds under a fixed budget."""
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(dev_str)
    model.to(dev)

    if train_seeds is not None:
        all_tr_seeds = tuple(int(s) for s in train_seeds)
    elif train_phase == "dev" and grid_cfg.phase == "dev":
        all_tr_seeds = grid_cfg.seeds.train_seeds()
    elif train_phase == "dev":
        # Dedicated dev-only seed block disjoint from dev.yaml (0..299) and E4 tuning (2000..).
        all_tr_seeds = tuple(range(3000, 3064))
    else:
        all_tr_seeds = grid_cfg.seeds.train_seeds()

    n_split = max(1, (4 * len(all_tr_seeds)) // 5)
    tr_seeds = all_tr_seeds[:n_split]
    va_seeds = all_tr_seeds[n_split:] or all_tr_seeds[:1]

    x_val, s_val = generate_e5_sequences(
        grid_cfg,
        seeds=va_seeds,
        n_sequences=n_val_sequences,
        sequence_s=sequence_s,
        in_channels=model.in_channels,
        seed_phase=train_phase,
        stream="e5_val",
        curriculum_easy_only=False,
        permute_channels=False,
    )
    x_tr_easy, s_tr_easy = generate_e5_sequences(
        grid_cfg,
        seeds=tr_seeds,
        n_sequences=n_train_sequences,
        sequence_s=sequence_s,
        in_channels=model.in_channels,
        seed_phase=train_phase,
        stream="e5_tr_easy",
        curriculum_easy_only=use_curriculum,
        permute_channels=True,
    )
    x_tr_full, s_tr_full = (
        generate_e5_sequences(
            grid_cfg,
            seeds=tr_seeds,
            n_sequences=n_train_sequences,
            sequence_s=sequence_s,
            in_channels=model.in_channels,
            seed_phase=train_phase,
            stream="e5_tr_full",
            curriculum_easy_only=False,
            permute_channels=True,
        )
        if use_curriculum
        else (x_tr_easy, s_tr_easy)
    )

    opt = _build_optimizer(model, train_cfg)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    best_val = math.inf
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    wall_cap_s = train_cfg.max_wall_minutes * 60.0
    rng_perm = make_rngs(
        train_phase, f"e5_perm_{model.name}", int(tr_seeds[0]), stream="perm"
    ).numpy_rng
    batch_sz = max(1, min(train_cfg.batch_size, n_train_sequences))

    max_ep = train_cfg.max_epochs
    curriculum_end = int(round(train_cfg.curriculum_frac * max_ep)) if use_curriculum else 0
    anneal_end = (
        max(curriculum_end, int(round(train_cfg.anneal_end_frac * max(1, max_ep - 1))))
        if isinstance(model, LSNNObserver)
        else curriculum_end
    )
    # Gate early stopping until curriculum and delay-sigma annealing complete.
    min_es_epoch = anneal_end if max_ep >= 6 else curriculum_end

    for epoch in range(max_ep):
        if time.perf_counter() - t0 >= wall_cap_s:
            break
        if isinstance(model, LSNNObserver):
            anneal_frac = min(1.0, epoch / float(anneal_end)) if anneal_end > 0 else 1.0
            ratio = train_cfg.sigma_end_ms / train_cfg.sigma_start_ms
            sig_ms = train_cfg.sigma_start_ms * (ratio**anneal_frac)
            model.set_delay_sigma_ms(sig_ms)

        use_easy = use_curriculum and (epoch < curriculum_end)
        x_pool, s_pool = (x_tr_easy, s_tr_easy) if use_easy else (x_tr_full, s_tr_full)
        perm = rng_perm.permutation(x_pool.shape[0])

        model.train()
        tr_losses: list[float] = []
        tr_rates: list[float] = []
        for start in range(0, x_pool.shape[0], batch_sz):
            if time.perf_counter() - t0 >= wall_cap_s:
                break
            idx_b = torch.as_tensor(perm[start : start + batch_sz], dtype=torch.int64)
            xb = x_pool[idx_b].to(dev)
            sb = s_pool[idx_b].to(dev)
            opt.zero_grad()
            loss, _, step_metrics = _compute_training_loss(model, xb, sb, train_cfg=train_cfg)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            tr_losses.append(float(loss.item()))
            if "hidden_rate_mean_hz" in step_metrics:
                tr_rates.append(step_metrics["hidden_rate_mean_hz"])

        model.eval()
        with torch.no_grad():
            val_losses: list[float] = []
            for start in range(0, x_val.shape[0], batch_sz):
                xb = x_val[start : start + batch_sz].to(dev)
                sb = s_val[start : start + batch_sz].to(dev)
                _, val_bce, _ = _compute_training_loss(
                    model, xb, sb, train_cfg=train_cfg, hard_delays=True
                )
                val_losses.append(float(val_bce.item()))
            val_loss = float(np.mean(val_losses)) if val_losses else math.nan

        ep_rec: dict[str, float] = {
            "epoch": float(epoch + 1),
            "train_loss": float(np.mean(tr_losses)) if tr_losses else math.nan,
            "val_bce": val_loss,
        }
        if tr_rates:
            ep_rec["hidden_rate_mean_hz"] = float(np.mean(tr_rates))
        if isinstance(model, LSNNObserver):
            ep_rec["sigma_ms"] = float(model.delay_conv.sigma_steps.item() * 1000.0 * model.dt_s)
        history.append(ep_rec)

        if math.isfinite(val_loss) and val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        elif epoch >= min_es_epoch:
            no_improve += 1
            if no_improve >= train_cfg.early_stopping_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        if dev.type == "cuda"
        else 0.0
    )

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)

    return {
        "observer": model.name,
        "device": str(dev),
        "train_phase": train_phase,
        "n_train_seeds": len(tr_seeds),
        "n_val_seeds": len(va_seeds),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "epochs_run": len(history),
        "best_val_bce": float(best_val),
        "wall_s": float(wall_s),
        "peak_vram_mb": peak_vram_mb,
        "early_stopped": no_improve >= train_cfg.early_stopping_patience,
        "history": history,
    }


def inspect_delay_structure(
    model: LSNNObserver, *, active_channels: int | None = None
) -> dict[str, Any]:
    """Summarize L-SNN learned delays, shift from init, dispersion, and branch opposition."""
    n_use = (
        model.in_channels
        if active_channels is None
        else max(1, min(model.in_channels, int(active_channels)))
    )
    delays_ms = model.learned_delays_ms(rounded=True)[:n_use]  # [C_use, B]
    cont_ms = model.learned_delays_ms(rounded=False)[:n_use]
    init_ms = model.init_delays_ms()[:n_use]
    shift_ms = cont_ms - init_ms
    flat = delays_ms.reshape(-1)
    abs_shift = np.abs(shift_ms).reshape(-1)

    w_in_np = model.w_in.weight.detach().cpu().numpy()  # [H, C * B]
    w_per_branch = w_in_np.reshape(model.hidden_size, model.in_channels, model.n_branches)[
        :, :n_use, :
    ]
    branch_l2 = np.sqrt(np.mean(w_per_branch**2, axis=0))  # [C_use, B]
    branch_signed = np.mean(w_per_branch, axis=0)

    out: dict[str, Any] = {
        "delays_ms_rounded": delays_ms,
        "delays_ms_continuous": cont_ms,
        "init_delays_ms": init_ms,
        "delay_shift_ms": shift_ms,
        "branch_weight_l2": branch_l2,
        "branch_weight_signed": branch_signed,
        "n_channels_inspected": n_use,
        "mean_delay_ms": float(np.mean(flat)),
        "std_delay_ms": float(np.std(flat)),
        "median_delay_ms": float(np.median(flat)),
        "iqr_delay_ms": float(np.quantile(flat, 0.75) - np.quantile(flat, 0.25)),
        "mean_shift_from_init_ms": float(np.mean(abs_shift)),
        "median_shift_from_init_ms": float(np.median(abs_shift)),
        "max_shift_from_init_ms": float(np.max(abs_shift)),
        "frac_moved_ge_2ms": float(np.mean(abs_shift >= 2.0)),
        "mean_delay_by_branch_ms": [
            float(np.mean(delays_ms[:, b])) for b in range(model.n_branches)
        ],
        "inter_neuron_std_by_branch_ms": [
            float(np.std(delays_ms[:, b])) for b in range(model.n_branches)
        ],
        "inter_neuron_iqr_by_branch_ms": [
            float(np.quantile(delays_ms[:, b], 0.75) - np.quantile(delays_ms[:, b], 0.25))
            for b in range(model.n_branches)
        ],
        "mean_weight_l2_by_branch": [
            float(np.mean(branch_l2[:, b])) for b in range(model.n_branches)
        ],
        "mean_signed_by_branch": [
            float(np.mean(branch_signed[:, b])) for b in range(model.n_branches)
        ],
    }
    if model.n_branches >= 2:
        diffs = delays_ms[:, 1] - delays_ms[:, 0]
        abs_diffs = np.abs(diffs)
        out["mean_branch_offset_ms"] = float(np.mean(diffs))
        out["mean_abs_branch_offset_ms"] = float(np.mean(abs_diffs))
        out["frac_staggered_ge_2ms"] = float(np.mean(abs_diffs >= 2.0))

        # Branch weight opposition across hidden units (negative cosine = opposing E/I branches).
        w0 = w_per_branch[:, :, 0]  # [H, C_use]
        w1 = w_per_branch[:, :, 1]
        denom = np.linalg.norm(w0, axis=1) * np.linalg.norm(w1, axis=1)
        valid_h = denom > 1e-12
        cos_sim = (
            np.sum(w0[valid_h] * w1[valid_h], axis=1) / denom[valid_h]
            if np.any(valid_h)
            else np.array([0.0])
        )
        out["branch_weight_cosine_mean"] = float(np.mean(cos_sim))
        stag_mask = abs_diffs >= 2.0
        if np.any(stag_mask):
            prod = w0[:, stag_mask] * w1[:, stag_mask]
            out["frac_opposing_staggered"] = float(np.mean(prod < 0.0))
        else:
            out["frac_opposing_staggered"] = math.nan
    return out


__all__ = [
    "LGRUObserver",
    "LSNNObserver",
    "LearnableCausalDelayConv",
    "LearnedTrainingConfig",
    "build_lagged_target",
    "build_learned_observer",
    "generate_e5_sequences",
    "inspect_delay_structure",
    "load_learned_training_config",
    "train_learned_observer",
]
