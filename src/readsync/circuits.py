"""Hand-designed Spike Response Model (SRM) circuits C-S, C-G, and C-SG."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.optimize
import torch

from readsync.metrics import CalibrationResult, calibrate_threshold_by_bisection
from readsync.srm import (
    apply_causal_delays,
    bounded_leaky_integrator,
    causal_exponential_filter,
    draw_uniform_like,
    escape_probability,
    sample_escape_spikes,
)
from readsync.theory import (
    llr_threshold_k_star,
    log_odds_bounds,
    per_step_llr_exact,
)
from readsync.types import Condition, GenParams, ObserverOutput, SpikeBatch, Truth

CircuitMode = Literal["rate", "spiking"]
CircuitParamMode = Literal["derived", "tuned"]
StaggerGroupsSpec = int | Literal["auto"] | None


def build_stagger_delays(
    n_neurons: int,
    n_null_copies: int,
    delay_step_s: float,
    dt: float,
    *,
    stagger_groups: StaggerGroupsSpec = None,
    tau_g_s: float | None = None,
) -> torch.Tensor:
    """Construct non-negative causal delay matrix ``[M, N]`` in discrete steps of ``dt``.

    - ``stagger_groups=None`` (or ``>= n_neurons``): full stagger ``J = N``.
    - ``stagger_groups="auto"``: selects the largest ``J in [2, N]`` whose total delay span
      ``(J - 1) * delay_step_s`` stays within ``0.25 * tau_g_s`` (inside the T2 operating window).
    - integer ``J < n_neurons``: grouped stagger into ``J`` delay groups.
    """
    if n_neurons < 2:
        raise ValueError(f"n_neurons must be >= 2, got {n_neurons}")
    if n_null_copies < 1:
        raise ValueError(f"n_null_copies must be >= 1, got {n_null_copies}")
    if delay_step_s < 0.0:
        raise ValueError(f"delay_step_s must be >= 0, got {delay_step_s}")

    if stagger_groups == "auto":
        if tau_g_s is not None and delay_step_s > 0.0:
            max_j = int(math.floor(0.25 * tau_g_s / delay_step_s)) + 1
            n_groups = min(n_neurons, max(2, max_j))
        else:
            n_groups = n_neurons
    elif stagger_groups is None:
        n_groups = n_neurons
    else:
        n_groups = min(n_neurons, max(2, int(stagger_groups)))

    base_groups = np.array([(i * n_groups) // n_neurons for i in range(n_neurons)], dtype=np.int64)
    d_step = round(delay_step_s / dt)

    rng = np.random.default_rng(0)
    perms = np.empty((n_null_copies, n_neurons), dtype=np.int64)
    for m in range(n_null_copies):
        if m == 0:
            perms[m] = base_groups
        elif m == 1:
            perms[m] = base_groups[::-1]
        else:
            perms[m] = rng.permutation(base_groups)
    return torch.from_numpy(perms * d_step)


def _bernoulli_llr_per_step(
    x_f: torch.Tensor,
    p_bg: torch.Tensor,
    q: float,
    phi: float,
    rate_compensation: bool,
) -> torch.Tensor:
    """Evaluate exact heterogeneous per-step LLR ``log(P(x_t | S=1) / P(x_t | S=0))``."""
    p_c = torch.clamp(p_bg, 1e-7, 1.0 - 1e-7)
    if rate_compensation:
        q_phi = q * phi
        if q_phi >= 1.0:
            p_prime = torch.full_like(p_c, 1e-7)
        else:
            p_prime = torch.clamp((p_c - q_phi) / (1.0 - q_phi), 1e-7, 1.0 - 1e-7)
    else:
        p_prime = p_c

    ll_s0 = torch.where(x_f > 0.5, torch.log(p_c), torch.log1p(-p_c)).sum(dim=1)
    ll_e0 = (
        torch.where(x_f > 0.5, torch.log(p_prime), torch.log1p(-p_prime)).sum(dim=1)
        if rate_compensation
        else ll_s0
    )

    if q <= 0.0:
        return ll_e0 - ll_s0

    if phi >= 1.0:
        all_spiked = (x_f > 0.5).all(dim=1)
        ll_e1 = torch.where(all_spiked, 0.0, -1e9)
    else:
        p_ev = torch.clamp(phi + (1.0 - phi) * p_prime, 1e-7, 1.0 - 1e-7)
        ll_e1 = torch.where(x_f > 0.5, torch.log(p_ev), torch.log1p(-p_ev)).sum(dim=1)

    ll_s1 = ll_e1 if q >= 1.0 else torch.logaddexp(math.log1p(-q) + ll_e0, math.log(q) + ll_e1)
    return ll_s1 - ll_s0


@dataclass
class DerivedCircuitParams:
    """Analytical circuit parameters derived directly from ``GenParams`` and onset rate."""

    dt: float
    tau_O: float
    u_floor: float
    u_ceil: float
    u_rest: float
    theta_O: float
    delta_u_O: float
    rho0_O_hz: float
    eta_adapt: float
    refractory_s: float
    theta_D: float
    delta_u_D: float
    rho0_D_hz: float
    w_plus: float
    w_minus: float
    c0: float
    gain_scale: float = 1.0
    c0_bias: float = 0.0
    theta_D_offset: float = 0.0

    @classmethod
    def from_gen_params(
        cls,
        params: GenParams,
        *,
        onset_rate_hz: float = 0.5,
        tau_eps_s: float = 0.0015,
        target_far_hz: float = 0.1,
        refractory_s: float = 0.050,
    ) -> DerivedCircuitParams:
        dt = params.dt
        onset_eff = max(1e-3, float(onset_rate_hz))
        a = min(0.49, onset_eff * dt)
        b = min(0.49, dt / params.tau_s)

        u_floor, u_ceil = log_odds_bounds(a, b)
        u_rest = float(np.clip(math.log(a / b), u_floor, u_ceil))
        tau_O = 1.0 / (onset_eff + 1.0 / params.tau_s)

        rho0_O_hz = 10.0
        delta_u_O = 1.0
        theta_O = min(u_ceil - 0.25, u_rest + math.log(rho0_O_hz / max(1e-4, target_far_hz)))

        # Effective coincidence-window parameters (invariant as dt -> 0).
        mean_lam = float(np.mean(params.lambda_bar_tuple))
        alpha_eps = math.exp(-dt / tau_eps_s)
        mu_bg = float(sum(params.lambda_bar_tuple)) * dt / max(1e-12, 1.0 - alpha_eps)

        p_eff = min(0.95, max(1e-6, mean_lam * tau_eps_s))
        q_eff = min(0.95, max(1e-6, max(1e-3, params.nu) * tau_eps_s))
        phi_eff = max(0.05, params.phi)

        # Cap phi at 0.95 for threshold placement so a continuous-time detector separates
        # background from signal cleanly even for exact SIP (phi=1.0).
        phi_thresh = min(phi_eff, 0.95)
        k_star = float(llr_threshold_k_star(p_eff, q_eff, phi_thresh, params.n_neurons))

        # Moderate escape slope/rate avoids multi-bin saturation as dt -> 0 and preserves
        # coincidence magnitude separation above k*.
        theta_D = min(params.n_neurons - 0.5, max(1.5, k_star) + 0.5 * mu_bg)
        delta_u_D = max(0.4, min(0.8, 0.2 * max(k_star, 2.0)))
        rho0_D_hz = 250.0

        k_ev = min(params.n_neurons, max(2, int(round(max(k_star, params.n_neurons * phi_eff)))))
        llr_ev = float(
            per_step_llr_exact(
                k_ev,
                p_eff,
                q_eff,
                phi_eff,
                params.n_neurons,
                rate_compensation=params.rate_compensation,
            )
        )
        w_gain = max(2.0, min(10.0, llr_ev))
        c0 = max(0.0, params.nu * dt)

        return cls(
            dt=dt,
            tau_O=tau_O,
            u_floor=u_floor,
            u_ceil=u_ceil,
            u_rest=u_rest,
            theta_O=theta_O,
            delta_u_O=delta_u_O,
            rho0_O_hz=rho0_O_hz,
            eta_adapt=2.0,
            refractory_s=refractory_s,
            theta_D=theta_D,
            delta_u_D=delta_u_D,
            rho0_D_hz=rho0_D_hz,
            w_plus=w_gain,
            w_minus=w_gain,
            c0=c0,
            gain_scale=1.0,
            c0_bias=0.0,
            theta_D_offset=0.0,
        )


def _resolve_gen_params(
    model: GenParams | Condition,
    onset_rate_hz: float | None,
) -> tuple[GenParams, float]:
    if isinstance(model, Condition):
        eff_onset = float(model.onset_rate_hz or 0.5) if onset_rate_hz is None else onset_rate_hz
        return model.gen_params, eff_onset
    if isinstance(model, GenParams):
        return model, 0.5 if onset_rate_hz is None else float(onset_rate_hz)
    raise TypeError(f"Unsupported model type {type(model).__name__}")


class _BaseCircuitObserver:
    """Shared scaffolding for C-S, C-G, and C-SG observers in rate/spiking modes."""

    causal = True
    name: str

    def __init__(
        self,
        model: GenParams | Condition,
        *,
        mode: CircuitMode = "rate",
        parameterization: CircuitParamMode = "derived",
        onset_rate_hz: float | None = None,
        tau_eps_s: float = 0.0015,
        target_far_hz: float = 0.1,
        refractory_s: float = 0.050,
        rng: np.random.Generator | torch.Generator | None = None,
    ) -> None:
        if mode not in ("rate", "spiking"):
            raise ValueError(f"mode must be 'rate' or 'spiking', got {mode!r}")
        if parameterization not in ("derived", "tuned"):
            raise ValueError(
                f"parameterization must be 'derived' or 'tuned', got {parameterization!r}"
            )
        gen_params, eff_onset = _resolve_gen_params(model, onset_rate_hz)
        self.gen_params = gen_params
        self.onset_rate_hz = eff_onset
        self.mode: CircuitMode = mode
        self.parameterization: CircuitParamMode = parameterization
        self.tau_eps_s = float(tau_eps_s)
        self.rng = rng
        self.cfg = DerivedCircuitParams.from_gen_params(
            gen_params,
            onset_rate_hz=eff_onset,
            tau_eps_s=self.tau_eps_s,
            target_far_hz=target_far_hz,
            refractory_s=refractory_s,
        )
        self.last_u_o_: torch.Tensor | None = None

    def _validate_batch(self, batch: SpikeBatch) -> None:
        if batch.n_neurons != self.gen_params.n_neurons:
            raise ValueError(
                f"SpikeBatch has n_neurons={batch.n_neurons}, expected {self.gen_params.n_neurons}"
            )
        if not math.isclose(batch.dt, self.cfg.dt, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"SpikeBatch has dt={batch.dt}, expected {self.cfg.dt}")

    def _compute_drive(
        self,
        batch: SpikeBatch,
        *,
        cfg: DerivedCircuitParams,
        spiking_detectors: bool,
        rng_override: np.random.Generator | torch.Generator | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _run_output(
        self,
        batch: SpikeBatch,
        *,
        cfg: DerivedCircuitParams,
        force_rate: bool = False,
        drive_override: torch.Tensor | None = None,
        u_rand_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spiking = (self.mode == "spiking") and not force_rate
        drive = (
            drive_override
            if drive_override is not None
            else self._compute_drive(batch, cfg=cfg, spiking_detectors=spiking)
        )
        u_o, out_spikes = bounded_leaky_integrator(
            drive,
            tau_s=cfg.tau_O,
            dt=cfg.dt,
            u_floor=cfg.u_floor,
            u_ceil=cfg.u_ceil,
            u_rest=cfg.u_rest,
            spiking=spiking,
            threshold=cfg.theta_O,
            delta_u=cfg.delta_u_O,
            rho0_hz=cfg.rho0_O_hz,
            eta_adapt=cfg.eta_adapt,
            refractory_s=cfg.refractory_s,
            rng=self.rng,
            u_rand_override=u_rand_override,
            return_pre_clamp=True,
        )
        return u_o, out_spikes

    def _tune_vector_init(self) -> np.ndarray:
        raise NotImplementedError

    def _apply_tune_vector(
        self, base: DerivedCircuitParams, vec: np.ndarray
    ) -> DerivedCircuitParams:
        raise NotImplementedError

    def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None:
        """Fit tunable circuit parameters on development data when ``parameterization='tuned'``."""
        self._validate_batch(train)
        if self.parameterization == "derived":
            return None

        if truth is None:
            raise ValueError("Tuned circuit parameterization requires `truth` during fit()")
        if truth.S.shape != (train.n_trials, train.n_steps):
            raise ValueError(
                f"Truth.S shape {tuple(truth.S.shape)} does not match train "
                f"{(train.n_trials, train.n_steps)}"
            )

        y_true = truth.S.to(device=train.x.device, dtype=torch.float64)
        base = DerivedCircuitParams(**self.cfg.__dict__)
        x0 = self._tune_vector_init()

        def objective(theta_vec: np.ndarray) -> float:
            cand_cfg = self._apply_tune_vector(base, theta_vec)
            with torch.no_grad():
                u_o, _ = self._run_output(train, cfg=cand_cfg, force_rate=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(u_o, y_true)
                return float(loss.item())

        res = scipy.optimize.minimize(
            objective,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 60, "xatol": 1e-2, "fatol": 1e-4},
        )
        self.cfg = self._apply_tune_vector(base, res.x)
        return None

    def calibrate_spiking_threshold(
        self,
        calibration_items: Sequence[tuple[SpikeBatch, Truth | None]],
        *,
        target_far_hz: float = 0.1,
        refractory_s: float | None = None,
        latency_budget_s: float = 0.100,
        pre_window_s: float = 0.010,
        low: float = -10.0,
        high: float = 25.0,
        n_iter: int = 18,
        seed: int = 0,
        rng: np.random.Generator | None = None,
        include_initial_episode: bool = False,
    ) -> CalibrationResult:
        """Calibrate output neuron threshold ``cfg.theta_O`` in spiking mode to hit target FAR."""
        if not calibration_items:
            raise ValueError("calibration_items must be non-empty")
        refrac = self.cfg.refractory_s if refractory_s is None else float(refractory_s)
        cal_rng = rng if rng is not None else np.random.default_rng(seed)

        # Precompute detector drives and common uniform draws so FAR(theta_O) is monotone.
        precomputed_drives: list[torch.Tensor] = []
        precomputed_u_rand: list[torch.Tensor] = []
        truths: list[Truth | None] = []
        with torch.no_grad():
            for batch, truth in calibration_items:
                self._validate_batch(batch)
                drive = self._compute_drive(
                    batch,
                    cfg=self.cfg,
                    spiking_detectors=(self.mode == "spiking"),
                    rng_override=cal_rng,
                )
                u_rand = draw_uniform_like(
                    (batch.n_trials, batch.n_steps), device=batch.x.device, rng=cal_rng
                )
                precomputed_drives.append(drive)
                precomputed_u_rand.append(u_rand)
                truths.append(truth)

        def eval_spikes(theta_o: float) -> list[torch.Tensor]:
            cand_cfg = DerivedCircuitParams(**{**self.cfg.__dict__, "theta_O": float(theta_o)})
            outs: list[torch.Tensor] = []
            with torch.no_grad():
                for drv, ur in zip(precomputed_drives, precomputed_u_rand, strict=True):
                    _, sp = bounded_leaky_integrator(
                        drv,
                        tau_s=cand_cfg.tau_O,
                        dt=cand_cfg.dt,
                        u_floor=cand_cfg.u_floor,
                        u_ceil=cand_cfg.u_ceil,
                        u_rest=cand_cfg.u_rest,
                        spiking=True,
                        threshold=cand_cfg.theta_O,
                        delta_u=cand_cfg.delta_u_O,
                        rho0_hz=cand_cfg.rho0_O_hz,
                        eta_adapt=cand_cfg.eta_adapt,
                        refractory_s=refrac,
                        u_rand_override=ur,
                        return_pre_clamp=True,
                    )
                    outs.append(sp)
            return outs

        cal_res = calibrate_threshold_by_bisection(
            eval_spikes,
            truths,
            dt=self.cfg.dt,
            target_far_hz=target_far_hz,
            low=low,
            high=high,
            n_iter=n_iter,
            refractory_s=refrac,
            latency_budget_s=latency_budget_s,
            pre_window_s=pre_window_s,
            include_initial_episode=include_initial_episode,
        )
        self.cfg.theta_O = cal_res.threshold
        return cal_res

    def score(self, batch: SpikeBatch) -> torch.Tensor:
        """Return causal score ``[trials, T]`` in ``float64`` (posterior prob or spikes)."""
        self._validate_batch(batch)
        with torch.no_grad():
            u_o, out_spikes = self._run_output(batch, cfg=self.cfg, force_rate=False)
            self.last_u_o_ = u_o
            if self.mode == "spiking":
                return out_spikes
            return torch.sigmoid(u_o)

    def score_output(self, batch: SpikeBatch) -> ObserverOutput:
        return ObserverOutput(
            scores=self.score(batch),
            observer_name=self.name,
            causal=self.causal,
            lag_s=0.0,
        )


class CSCircuit(_BaseCircuitObserver):
    """Subtractive delay-line null circuit (C-S)."""

    def __init__(
        self,
        model: GenParams | Condition,
        *,
        mode: CircuitMode = "rate",
        parameterization: CircuitParamMode = "derived",
        onset_rate_hz: float | None = None,
        tau_eps_s: float = 0.0015,
        delay_step_s: float = 0.005,
        n_null_copies: int = 8,
        stagger_groups: StaggerGroupsSpec = "auto",
        target_far_hz: float = 0.1,
        refractory_s: float = 0.050,
        rng: np.random.Generator | torch.Generator | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            model,
            mode=mode,
            parameterization=parameterization,
            onset_rate_hz=onset_rate_hz,
            tau_eps_s=tau_eps_s,
            target_far_hz=target_far_hz,
            refractory_s=refractory_s,
            rng=rng,
        )
        self.delay_step_s = float(delay_step_s)
        self.n_null_copies = int(n_null_copies)
        self.stagger_groups: StaggerGroupsSpec = stagger_groups
        self.null_delays = build_stagger_delays(
            self.gen_params.n_neurons,
            self.n_null_copies,
            self.delay_step_s,
            self.cfg.dt,
            stagger_groups=self.stagger_groups,
            tau_g_s=self.gen_params.tau_g,
        )
        self.name = name if name is not None else f"C-S({parameterization},{mode})"
        self.last_detector_outputs_: tuple[torch.Tensor, torch.Tensor] | None = None

    def detector_responses(
        self,
        batch: SpikeBatch,
        *,
        theta_d: float | torch.Tensor,
        cfg: DerivedCircuitParams,
        spiking_detectors: bool,
        rng_override: np.random.Generator | torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute observed detector ``y_D [trials, T]`` and null ``y_null [trials, M, T]``."""
        x_f = batch.x.to(dtype=torch.float64)
        u_d = causal_exponential_filter(x_f, self.tau_eps_s, cfg.dt).sum(dim=1)

        delayed_x = apply_causal_delays(x_f, self.null_delays)  # [trials, M, N, T]
        u_null = causal_exponential_filter(delayed_x, self.tau_eps_s, cfg.dt).sum(dim=2)

        p_d = escape_probability(u_d, theta_d, cfg.delta_u_D, cfg.dt, rho0_hz=cfg.rho0_D_hz)
        theta_d_null = (
            theta_d.unsqueeze(1)
            if isinstance(theta_d, torch.Tensor) and theta_d.ndim == 2
            else theta_d
        )
        p_null = escape_probability(
            u_null, theta_d_null, cfg.delta_u_D, cfg.dt, rho0_hz=cfg.rho0_D_hz
        )

        if not spiking_detectors:
            return p_d, p_null

        # Single fixed-shape draw preserves strict causality under future perturbations.
        stacked = torch.cat((p_d.unsqueeze(1), p_null), dim=1)
        use_rng = self.rng if rng_override is None else rng_override
        spiked = sample_escape_spikes(stacked, rng=use_rng).to(dtype=torch.float64)
        return spiked[:, 0, :], spiked[:, 1:, :]

    def _compute_drive(
        self,
        batch: SpikeBatch,
        *,
        cfg: DerivedCircuitParams,
        spiking_detectors: bool,
        rng_override: np.random.Generator | torch.Generator | None = None,
    ) -> torch.Tensor:
        y_d, y_null = self.detector_responses(
            batch,
            theta_d=cfg.theta_D,
            cfg=cfg,
            spiking_detectors=spiking_detectors,
            rng_override=rng_override,
        )
        self.last_detector_outputs_ = (y_d, y_null)
        return cfg.w_plus * y_d - cfg.w_minus * y_null.mean(dim=1) - cfg.c0

    def _tune_vector_init(self) -> np.ndarray:
        return np.array(
            [
                math.log(max(0.1, self.cfg.w_plus)),
                math.log(max(0.1, self.cfg.w_minus)),
                self.cfg.theta_D,
                math.log(self.cfg.tau_O),
            ],
            dtype=np.float64,
        )

    def _apply_tune_vector(
        self, base: DerivedCircuitParams, vec: np.ndarray
    ) -> DerivedCircuitParams:
        return DerivedCircuitParams(
            **{
                **base.__dict__,
                "w_plus": math.exp(float(np.clip(vec[0], -3.0, 4.0))),
                "w_minus": math.exp(float(np.clip(vec[1], -3.0, 4.0))),
                "theta_D": float(np.clip(vec[2], 0.5, self.gen_params.n_neurons + 3.0)),
                "tau_O": math.exp(float(np.clip(vec[3], math.log(0.01), math.log(2.0)))),
            }
        )


class CGCircuit(_BaseCircuitObserver):
    """Gain-control plug-in evidence circuit (C-G)."""

    def __init__(
        self,
        model: GenParams | Condition,
        *,
        mode: CircuitMode = "rate",
        parameterization: CircuitParamMode = "derived",
        onset_rate_hz: float | None = None,
        tau_rate_trace_s: float = 0.050,
        target_far_hz: float = 0.1,
        refractory_s: float = 0.050,
        rng: np.random.Generator | torch.Generator | None = None,
        name: str | None = None,
    ) -> None:
        if tau_rate_trace_s <= 0.0:
            raise ValueError(f"tau_rate_trace_s must be > 0, got {tau_rate_trace_s}")
        super().__init__(
            model,
            mode=mode,
            parameterization=parameterization,
            onset_rate_hz=onset_rate_hz,
            target_far_hz=target_far_hz,
            refractory_s=refractory_s,
            rng=rng,
        )
        self.tau_rate_trace_s = float(tau_rate_trace_s)
        self.name = name if name is not None else f"C-G({parameterization},{mode})"

    def estimate_background_probs(
        self,
        batch: SpikeBatch,
        dt: float,
        *,
        tau_rate_trace_s: float | None = None,
    ) -> torch.Tensor:
        """Causal exponential moving average estimate ``hat_p_{r,i,t}`` of background spike prob."""
        tau_r = self.tau_rate_trace_s if tau_rate_trace_s is None else float(tau_rate_trace_s)
        x_f = batch.x.to(dtype=torch.float64)
        alpha_r = math.exp(-dt / tau_r)
        lam_init = torch.tensor(
            self.gen_params.lambda_bar_tuple, dtype=torch.float64, device=x_f.device
        ).view(1, -1)
        hat_lam = causal_exponential_filter(
            x_f / dt,
            tau_r,
            dt,
            init_value=lam_init,
            gain=1.0 - alpha_r,
        )
        return torch.clamp(hat_lam * dt, 1e-6, 1.0 - 1e-6)

    def _compute_drive(
        self,
        batch: SpikeBatch,
        *,
        cfg: DerivedCircuitParams,
        spiking_detectors: bool,
        rng_override: np.random.Generator | torch.Generator | None = None,
    ) -> torch.Tensor:
        del spiking_detectors, rng_override
        x_f = batch.x.to(dtype=torch.float64)
        hat_p = self.estimate_background_probs(batch, cfg.dt)
        q = self.gen_params.nu * cfg.dt
        llr = _bernoulli_llr_per_step(
            x_f, hat_p, q, self.gen_params.phi, self.gen_params.rate_compensation
        )
        return cfg.gain_scale * llr - cfg.c0_bias * cfg.dt

    def _tune_vector_init(self) -> np.ndarray:
        return np.array(
            [
                math.log(max(0.1, self.cfg.gain_scale)),
                self.cfg.c0_bias,
                math.log(self.cfg.tau_O),
            ],
            dtype=np.float64,
        )

    def _apply_tune_vector(
        self, base: DerivedCircuitParams, vec: np.ndarray
    ) -> DerivedCircuitParams:
        return DerivedCircuitParams(
            **{
                **base.__dict__,
                "gain_scale": math.exp(float(np.clip(vec[0], -2.0, 2.5))),
                "c0_bias": float(np.clip(vec[1], -20.0, 20.0)),
                "tau_O": math.exp(float(np.clip(vec[2], math.log(0.01), math.log(2.0)))),
            }
        )


class CSGCircuit(CSCircuit):
    """Combined delay-line null and gain-controlled adaptive threshold circuit (C-SG).

    Uses the exact same adaptive-threshold + delay-line null circuit equations in both ``rate``
    and ``spiking`` modes so the mode gap isolates spiking noise alone.
    """

    def __init__(
        self,
        model: GenParams | Condition,
        *,
        mode: CircuitMode = "rate",
        parameterization: CircuitParamMode = "derived",
        onset_rate_hz: float | None = None,
        tau_eps_s: float = 0.0015,
        delay_step_s: float = 0.005,
        n_null_copies: int = 8,
        stagger_groups: StaggerGroupsSpec = "auto",
        tau_rate_trace_s: float = 0.050,
        target_far_hz: float = 0.1,
        refractory_s: float = 0.050,
        rng: np.random.Generator | torch.Generator | None = None,
        name: str | None = None,
    ) -> None:
        if tau_rate_trace_s <= 0.0:
            raise ValueError(f"tau_rate_trace_s must be > 0, got {tau_rate_trace_s}")
        super().__init__(
            model,
            mode=mode,
            parameterization=parameterization,
            onset_rate_hz=onset_rate_hz,
            tau_eps_s=tau_eps_s,
            delay_step_s=delay_step_s,
            n_null_copies=n_null_copies,
            stagger_groups=stagger_groups,
            target_far_hz=target_far_hz,
            refractory_s=refractory_s,
            rng=rng,
            name=name if name is not None else f"C-SG({parameterization},{mode})",
        )
        self.tau_rate_trace_s = float(tau_rate_trace_s)

    def _adaptive_threshold(
        self,
        batch: SpikeBatch,
        cfg: DerivedCircuitParams,
    ) -> torch.Tensor:
        """Compute causal rate-adapted detector threshold ``theta_D(hat_p(t))`` via T3."""
        x_f = batch.x.to(dtype=torch.float64)
        dt = cfg.dt
        alpha_r = math.exp(-dt / self.tau_rate_trace_s)
        lam_init = torch.tensor(
            self.gen_params.lambda_bar_tuple, dtype=torch.float64, device=x_f.device
        ).view(1, -1)
        hat_lam = causal_exponential_filter(
            x_f / dt,
            self.tau_rate_trace_s,
            dt,
            init_value=lam_init,
            gain=1.0 - alpha_r,
        )
        alpha_eps = math.exp(-dt / self.tau_eps_s)
        mu_bg_t = hat_lam.sum(dim=1) * dt / max(1e-12, 1.0 - alpha_eps)

        phi_thresh = min(max(0.05, self.gen_params.phi), 0.95)
        n = self.gen_params.n_neurons
        hat_p_eff = torch.clamp(hat_lam.mean(dim=1) * self.tau_eps_s, 1e-5, 0.90)
        q_eff = min(0.95, max(1e-6, max(1e-3, self.gen_params.nu) * self.tau_eps_s))
        a_rat = (phi_thresh + (1.0 - phi_thresh) * hat_p_eff) / hat_p_eff
        k_star_t = -(math.log(q_eff) + n * math.log1p(-phi_thresh)) / torch.log(
            a_rat / (1.0 - phi_thresh)
        )
        k_star_t = torch.clamp(k_star_t, 1.5, float(n) - 0.5)
        base_th = torch.clamp(k_star_t + 0.5 * mu_bg_t, max=float(n) - 0.5)
        return base_th + cfg.theta_D_offset

    def _compute_drive(
        self,
        batch: SpikeBatch,
        *,
        cfg: DerivedCircuitParams,
        spiking_detectors: bool,
        rng_override: np.random.Generator | torch.Generator | None = None,
    ) -> torch.Tensor:
        theta_d_t = self._adaptive_threshold(batch, cfg)
        y_d, y_null = self.detector_responses(
            batch,
            theta_d=theta_d_t,
            cfg=cfg,
            spiking_detectors=spiking_detectors,
            rng_override=rng_override,
        )
        self.last_detector_outputs_ = (y_d, y_null)
        return cfg.w_plus * y_d - cfg.w_minus * y_null.mean(dim=1) - cfg.c0

    def _tune_vector_init(self) -> np.ndarray:
        return np.array(
            [
                math.log(max(0.1, self.cfg.w_plus)),
                math.log(max(0.1, self.cfg.w_minus)),
                self.cfg.theta_D_offset,
                math.log(self.cfg.tau_O),
            ],
            dtype=np.float64,
        )

    def _apply_tune_vector(
        self, base: DerivedCircuitParams, vec: np.ndarray
    ) -> DerivedCircuitParams:
        return DerivedCircuitParams(
            **{
                **base.__dict__,
                "w_plus": math.exp(float(np.clip(vec[0], -3.0, 4.0))),
                "w_minus": math.exp(float(np.clip(vec[1], -3.0, 4.0))),
                "theta_D_offset": float(np.clip(vec[2], -3.0, 3.0)),
                "tau_O": math.exp(float(np.clip(vec[3], math.log(0.01), math.log(2.0)))),
            }
        )


__all__ = [
    "CGCircuit",
    "CSCircuit",
    "CSGCircuit",
    "CircuitMode",
    "CircuitParamMode",
    "DerivedCircuitParams",
    "StaggerGroupsSpec",
    "build_stagger_delays",
]
