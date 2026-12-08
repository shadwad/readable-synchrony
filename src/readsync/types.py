"""Core dataclasses, configuration validators, and observer protocol.

Time quantities are stored internally in seconds (`float`) and rates in Hz (`float`).
Configuration dictionaries use explicit unit suffixes (e.g., `tau_g_ms`, `nu_hz`).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

import torch
import yaml

from readsync.seeds import Phase, validate_seed_for_phase

Regime = Literal["ongoing", "trial_structured"]


@dataclass(frozen=True)
class GenParams:
    """Parameters of the Markov-modulated HMM-MIP generative model.

    All time constants and steps are in seconds; all rates are in Hz.
    """

    n_neurons: int
    phi: float
    nu: float
    lambda_bar: float | Sequence[float]
    cv_g: float
    tau_g: float
    tau_s: float
    dt: float = 0.001
    rate_compensation: bool = True
    gain_state_probs: tuple[float, float] = (0.8, 0.2)

    def __post_init__(self) -> None:
        if isinstance(self.lambda_bar, Sequence) and not isinstance(self.lambda_bar, (str, bytes)):
            object.__setattr__(self, "lambda_bar", tuple(float(v) for v in self.lambda_bar))
        else:
            object.__setattr__(self, "lambda_bar", float(self.lambda_bar))

        raw_probs = tuple(float(v) for v in self.gain_state_probs)
        if len(raw_probs) != 2:
            raise ValueError(f"gain_state_probs must have length 2, got {len(raw_probs)}")
        object.__setattr__(self, "gain_state_probs", raw_probs)

        if self.n_neurons < 2:
            raise ValueError(f"n_neurons must be >= 2, got {self.n_neurons}")
        if not (0.0 <= self.phi <= 1.0):
            raise ValueError(f"phi must be in [0, 1], got {self.phi}")
        if self.nu < 0.0:
            raise ValueError(f"nu must be >= 0, got {self.nu}")
        if self.nu > 0.0 and self.phi == 0.0:
            raise ValueError("phi must be > 0 when nu > 0")
        if self.cv_g < 0.0:
            raise ValueError(f"cv_g must be >= 0, got {self.cv_g}")
        if self.tau_g <= 0.0:
            raise ValueError(f"tau_g must be > 0, got {self.tau_g}")
        if self.tau_s <= 0.0:
            raise ValueError(f"tau_s must be > 0, got {self.tau_s}")
        if self.dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {self.dt}")

        rates = self.lambda_bar_tuple
        if len(rates) != self.n_neurons:
            raise ValueError(
                f"lambda_bar length ({len(rates)}) must match n_neurons ({self.n_neurons})"
            )
        if any(r <= 0.0 for r in rates):
            raise ValueError(f"All baseline firing rates must be > 0, got {rates}")

        pi_1, pi_2 = self.gain_state_probs
        if pi_1 <= 0.0 or pi_2 <= 0.0 or not math.isclose(pi_1 + pi_2, 1.0, rel_tol=1e-9):
            raise ValueError(
                f"gain_state_probs must be positive and sum to 1, got {self.gain_state_probs}"
            )

        p12 = self.dt * pi_2 / self.tau_g
        p21 = self.dt * pi_1 / self.tau_g
        if p12 >= 1.0 or p21 >= 1.0:
            raise ValueError(
                f"Gain transition probabilities must be < 1 (dt={self.dt}, tau_g={self.tau_g})"
            )
        if self.dt / self.tau_s >= 1.0:
            raise ValueError(
                f"Synchrony offset probability dt/tau_s must be < 1 (dt={self.dt}, "
                f"tau_s={self.tau_s})"
            )
        if self.nu * self.dt > 1.0:
            raise ValueError(
                f"Per-step event probability nu*dt must be <= 1 (nu={self.nu}, dt={self.dt})"
            )

        g_low, g_high = self.gain_levels
        if g_low < 0.0:
            raise ValueError(
                f"Low gain state g_1={g_low:.4f} < 0 for cv_g={self.cv_g} and "
                f"gain_state_probs={self.gain_state_probs}; increase pi_1 or lower cv_g"
            )
        max_p = max(rates) * g_high * self.dt
        if max_p > 1.0:
            raise ValueError(
                f"Max background spike probability per step is {max_p:.4f} > 1 "
                f"(max_lambda={max(rates)}, g_2={g_high:.4f}, dt={self.dt})"
            )
        if self.rate_compensation:
            min_rate_low = min(rates) * g_low
            excess_rate = self.nu * self.phi
            if min_rate_low < excess_rate - 1e-12:
                raise ValueError(
                    "Rate compensation requires min(lambda_bar) * g_1 >= nu * phi, "
                    f"got {min_rate_low:.4f} < {excess_rate:.4f}"
                )

    @staticmethod
    def is_rate_compensation_feasible(
        lambda_bar: float | Sequence[float],
        cv_g: float,
        nu: float,
        phi: float,
        gain_state_probs: tuple[float, float] = (0.8, 0.2),
    ) -> bool:
        """Check whether ``min(lambda_bar) * g_1 >= nu * phi`` holds."""
        pi_1, pi_2 = gain_state_probs
        g_1 = 1.0 - float(cv_g) * math.sqrt(pi_2 / pi_1)
        if g_1 < 0.0:
            return False
        min_rate = (
            min(float(v) for v in lambda_bar)
            if isinstance(lambda_bar, Sequence) and not isinstance(lambda_bar, (str, bytes))
            else float(lambda_bar)
        )
        return min_rate * g_1 >= float(nu) * float(phi) - 1e-12

    @property
    def lambda_bar_tuple(self) -> tuple[float, ...]:
        """Per-neuron baseline firing rates in Hz as a tuple of length `n_neurons`."""
        if isinstance(self.lambda_bar, tuple):
            return self.lambda_bar
        return (float(self.lambda_bar),) * self.n_neurons

    @property
    def gain_levels(self) -> tuple[float, float]:
        """Normalized two-state gains `(g_1, g_2)` satisfying E[g]=1 and Var(g)=cv_g^2."""
        pi_1, pi_2 = self.gain_state_probs
        g_1 = 1.0 - self.cv_g * math.sqrt(pi_2 / pi_1)
        g_2 = 1.0 + self.cv_g * math.sqrt(pi_1 / pi_2)
        return (g_1, g_2)

    @property
    def gain_transition_matrix(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Per-step 2x2 transition matrix `P^Z` with stationary distribution `gain_state_probs`."""
        pi_1, pi_2 = self.gain_state_probs
        p12 = self.dt * pi_2 / self.tau_g
        p21 = self.dt * pi_1 / self.tau_g
        return ((1.0 - p12, p12), (p21, 1.0 - p21))

    def to_canonical_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-canonical dictionary for hashing and provenance."""
        return {
            "n_neurons": self.n_neurons,
            "phi": self.phi,
            "nu": self.nu,
            "lambda_bar": list(self.lambda_bar_tuple),
            "cv_g": self.cv_g,
            "tau_g": self.tau_g,
            "tau_s": self.tau_s,
            "dt": self.dt,
            "rate_compensation": self.rate_compensation,
            "gain_state_probs": list(self.gain_state_probs),
        }

    @classmethod
    def from_config_dict(cls, cfg: Mapping[str, Any]) -> GenParams:
        """Construct `GenParams` from an explicit-unit config dictionary."""
        raw_lambda = cfg["lambda_bar_hz"]
        lambda_bar: float | tuple[float, ...]
        if isinstance(raw_lambda, (list, tuple)):
            lambda_bar = tuple(float(v) for v in raw_lambda)
        else:
            lambda_bar = float(raw_lambda)

        raw_probs = cfg.get("gain_state_probs", (0.8, 0.2))
        if len(raw_probs) != 2:
            raise ValueError(f"Expected 2 gain_state_probs, got {len(raw_probs)}")

        return cls(
            n_neurons=int(cfg["n_neurons"]),
            phi=float(cfg["phi"]),
            nu=float(cfg["nu_hz"]),
            lambda_bar=lambda_bar,
            cv_g=float(cfg["cv_g"]),
            tau_g=float(cfg["tau_g_ms"]) / 1000.0,
            tau_s=float(cfg["tau_s_ms"]) / 1000.0,
            dt=float(cfg.get("dt_ms", 1.0)) / 1000.0,
            rate_compensation=bool(cfg.get("rate_compensation", True)),
            gain_state_probs=(float(raw_probs[0]), float(raw_probs[1])),
        )


@dataclass(frozen=True)
class Condition:
    """A fully specified synthetic experiment condition with deterministic hashing."""

    name: str
    regime: Regime
    gen_params: GenParams
    duration_s: float
    n_trials: int = 1
    onset_rate_hz: float | None = None
    lock_window_s: tuple[float, float] | None = None
    p_lock: float | None = None
    tags: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.onset_rate_hz is None:
            default_onset = 0.5 if self.regime == "ongoing" else 0.0
            object.__setattr__(self, "onset_rate_hz", default_onset)
        if not isinstance(self.tags, MappingProxyType):
            object.__setattr__(self, "tags", MappingProxyType(dict(self.tags)))
        if self.lock_window_s is not None and not isinstance(self.lock_window_s, tuple):
            object.__setattr__(
                self, "lock_window_s", (float(self.lock_window_s[0]), float(self.lock_window_s[1]))
            )

        if self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {self.duration_s}")
        if round(self.duration_s / self.gen_params.dt) < 1:
            raise ValueError(
                f"duration_s ({self.duration_s}) is shorter than one time step dt "
                f"({self.gen_params.dt})"
            )
        if self.n_trials < 1:
            raise ValueError(f"n_trials must be >= 1, got {self.n_trials}")
        assert self.onset_rate_hz is not None
        if self.onset_rate_hz < 0.0:
            raise ValueError(f"onset_rate_hz must be >= 0, got {self.onset_rate_hz}")
        if self.onset_rate_hz * self.gen_params.dt > 1.0:
            raise ValueError(
                f"Per-step onset probability onset_rate_hz*dt must be <= 1 "
                f"(onset_rate_hz={self.onset_rate_hz}, dt={self.gen_params.dt})"
            )
        if self.regime == "trial_structured":
            if self.lock_window_s is None or self.p_lock is None:
                raise ValueError(
                    "trial_structured regime requires lock_window_s and p_lock"
                )
            start_s, end_s = self.lock_window_s
            if not (0.0 <= start_s < end_s <= self.duration_s):
                raise ValueError(
                    f"lock_window_s={self.lock_window_s} must lie within [0, {self.duration_s}]"
                )
            if not (0.0 <= self.p_lock <= 1.0):
                raise ValueError(f"p_lock must be in [0, 1], got {self.p_lock}")

    def __getstate__(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "regime": self.regime,
            "gen_params": self.gen_params,
            "duration_s": self.duration_s,
            "n_trials": self.n_trials,
            "onset_rate_hz": self.onset_rate_hz,
            "lock_window_s": self.lock_window_s,
            "p_lock": self.p_lock,
            "tags": dict(self.tags),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            if key == "tags":
                value = MappingProxyType(dict(value))
            object.__setattr__(self, key, value)

    @property
    def n_steps(self) -> int:
        """Number of discrete time steps per trial."""
        return round(self.duration_s / self.gen_params.dt)

    def condition_hash(self) -> str:
        """Return a stable SHA-256 hex digest identifying this condition."""
        payload = {
            "name": self.name,
            "regime": self.regime,
            "gen_params": self.gen_params.to_canonical_dict(),
            "duration_s": self.duration_s,
            "n_trials": self.n_trials,
            "onset_rate_hz": self.onset_rate_hz,
            "lock_window_s": list(self.lock_window_s) if self.lock_window_s else None,
            "p_lock": self.p_lock,
            "tags": dict(self.tags),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SeedBlock:
    """Validated, mutually disjoint seed ranges for eval, calibration, and training."""

    phase: Phase
    eval_start: int
    n_eval: int
    calibration_start: int
    n_calibration: int
    train_start: int
    n_train: int

    def __post_init__(self) -> None:
        blocks = [
            ("eval", self.eval_start, self.n_eval),
            ("calibration", self.calibration_start, self.n_calibration),
            ("train", self.train_start, self.n_train),
        ]
        intervals: list[tuple[str, int, int]] = []
        for label, start, count in blocks:
            if count < 1:
                raise ValueError(f"n_{label} must be >= 1, got {count}")
            end = start + count - 1
            validate_seed_for_phase(self.phase, start)
            validate_seed_for_phase(self.phase, end)
            intervals.append((label, start, end))

        for i in range(len(intervals)):
            for j in range(i + 1, len(intervals)):
                la, sa, ea = intervals[i]
                lb, sb, eb = intervals[j]
                if sa <= eb and sb <= ea:
                    raise ValueError(
                        f"Seed blocks {la} [{sa}, {ea}] and {lb} [{sb}, {eb}] overlap"
                    )

    def eval_seeds(self) -> tuple[int, ...]:
        return tuple(range(self.eval_start, self.eval_start + self.n_eval))

    def calibration_seeds(self) -> tuple[int, ...]:
        return tuple(range(self.calibration_start, self.calibration_start + self.n_calibration))

    def train_seeds(self) -> tuple[int, ...]:
        return tuple(range(self.train_start, self.train_start + self.n_train))


@dataclass(frozen=True)
class EvaluationConfig:
    """Operating-point and statistical settings in internal SI units (seconds, Hz)."""

    target_far_hz: float
    latency_budget_s: float
    pre_window_s: float
    refractory_s: float
    lag_grid_s: tuple[float, ...]
    sesoi_pd: float
    uea_power_threshold: float | None = None
    unreadable_pd_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.target_far_hz <= 0.0:
            raise ValueError(f"target_far_hz must be > 0, got {self.target_far_hz}")
        if self.latency_budget_s < 0.0:
            raise ValueError(f"latency_budget_s must be >= 0, got {self.latency_budget_s}")
        if self.pre_window_s < 0.0:
            raise ValueError(f"pre_window_s must be >= 0, got {self.pre_window_s}")
        if self.refractory_s < 0.0:
            raise ValueError(f"refractory_s must be >= 0, got {self.refractory_s}")
        if self.sesoi_pd <= 0.0:
            raise ValueError(f"sesoi_pd must be > 0, got {self.sesoi_pd}")
        if any(lag < 0.0 for lag in self.lag_grid_s):
            raise ValueError(f"All lag_grid_s values must be >= 0, got {self.lag_grid_s}")


@dataclass(frozen=True)
class GridConfig:
    """Validated experiment grid YAML configuration."""

    phase: Phase
    status: str
    seeds: SeedBlock
    ongoing_duration_s: float
    ongoing_n_trials: int
    ongoing_onset_rate_hz: float
    trial_duration_s: float
    trial_n_trials: int
    lock_window_s: tuple[float, float]
    p_lock: float
    n_neurons: tuple[int, ...]
    phi: tuple[float, ...]
    nu_hz: tuple[float, ...]
    lambda_bar_hz: tuple[float, ...]
    cv_g: tuple[float, ...]
    tau_g_s: tuple[float, ...]
    tau_s_s: tuple[float, ...]
    dt_s: float
    rate_compensation: bool
    gain_state_probs: tuple[float, float]
    evaluation: EvaluationConfig
    dt_convergence_s: tuple[float, ...] = ()

    def config_hash(self) -> str:
        """Stable SHA-256 digest of the canonical grid configuration."""
        payload = {
            "phase": self.phase,
            "status": self.status,
            "seeds": {
                "eval_start": self.seeds.eval_start,
                "n_eval": self.seeds.n_eval,
                "calibration_start": self.seeds.calibration_start,
                "n_calibration": self.seeds.n_calibration,
                "train_start": self.seeds.train_start,
                "n_train": self.seeds.n_train,
            },
            "ongoing": {
                "duration_s": self.ongoing_duration_s,
                "n_trials": self.ongoing_n_trials,
                "onset_rate_hz": self.ongoing_onset_rate_hz,
            },
            "trial_structured": {
                "duration_s": self.trial_duration_s,
                "n_trials": self.trial_n_trials,
                "lock_window_s": list(self.lock_window_s),
                "p_lock": self.p_lock,
            },
            "grid": {
                "n_neurons": list(self.n_neurons),
                "phi": list(self.phi),
                "nu_hz": list(self.nu_hz),
                "lambda_bar_hz": list(self.lambda_bar_hz),
                "cv_g": list(self.cv_g),
                "tau_g_s": list(self.tau_g_s),
                "tau_s_s": list(self.tau_s_s),
                "dt_s": self.dt_s,
                "dt_convergence_s": list(self.dt_convergence_s),
                "rate_compensation": self.rate_compensation,
                "gain_state_probs": list(self.gain_state_probs),
            },
            "evaluation": {
                "target_far_hz": self.evaluation.target_far_hz,
                "latency_budget_s": self.evaluation.latency_budget_s,
                "pre_window_s": self.evaluation.pre_window_s,
                "refractory_s": self.evaluation.refractory_s,
                "lag_grid_s": list(self.evaluation.lag_grid_s),
                "sesoi_pd": self.evaluation.sesoi_pd,
                "uea_power_threshold": self.evaluation.uea_power_threshold,
                "unreadable_pd_threshold": self.evaluation.unreadable_pd_threshold,
            },
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_grid_config(path: str | Path) -> GridConfig:
    """Parse and validate a phase grid YAML file into a ``GridConfig``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {path}")

    phase: Phase = raw["phase"]
    seeds_raw = raw["seeds"]
    seeds = SeedBlock(
        phase=phase,
        eval_start=int(seeds_raw["eval_start"]),
        n_eval=int(seeds_raw["n_eval"]),
        calibration_start=int(seeds_raw["calibration_start"]),
        n_calibration=int(seeds_raw["n_calibration"]),
        train_start=int(seeds_raw["train_start"]),
        n_train=int(seeds_raw["n_train"]),
    )

    ong = raw["regime"]["ongoing"]
    trs = raw["regime"]["trial_structured"]
    g = raw["grid"]
    ev = raw["evaluation"]

    eval_cfg = EvaluationConfig(
        target_far_hz=float(ev["target_far_hz"]),
        latency_budget_s=float(ev["latency_budget_ms"]) / 1000.0,
        pre_window_s=float(ev["pre_window_ms"]) / 1000.0,
        refractory_s=float(ev["refractory_ms"]) / 1000.0,
        lag_grid_s=tuple(float(v) / 1000.0 for v in ev["lag_grid_ms"]),
        sesoi_pd=float(ev["sesoi_pd"]),
        uea_power_threshold=(
            None if ev.get("uea_power_threshold") is None else float(ev["uea_power_threshold"])
        ),
        unreadable_pd_threshold=(
            None
            if ev.get("unreadable_pd_threshold") is None
            else float(ev["unreadable_pd_threshold"])
        ),
    )

    probs = tuple(float(v) for v in g.get("gain_state_probs", (0.8, 0.2)))
    if len(probs) != 2:
        raise ValueError(f"Expected 2 gain_state_probs in {path}, got {len(probs)}")

    return GridConfig(
        phase=phase,
        status=str(raw.get("status", "provisional")),
        seeds=seeds,
        ongoing_duration_s=float(ong["duration_s"]),
        ongoing_n_trials=int(ong["n_trials"]),
        ongoing_onset_rate_hz=float(ong["onset_rate_hz"]),
        trial_duration_s=float(trs["duration_s"]),
        trial_n_trials=int(trs["n_trials"]),
        lock_window_s=(float(trs["lock_window_s"][0]), float(trs["lock_window_s"][1])),
        p_lock=float(trs["p_lock"]),
        n_neurons=tuple(int(v) for v in g["n_neurons"]),
        phi=tuple(float(v) for v in g["phi"]),
        nu_hz=tuple(float(v) for v in g["nu_hz"]),
        lambda_bar_hz=tuple(float(v) for v in g["lambda_bar_hz"]),
        cv_g=tuple(float(v) for v in g["cv_g"]),
        tau_g_s=tuple(float(v) / 1000.0 for v in g["tau_g_ms"]),
        tau_s_s=tuple(float(v) / 1000.0 for v in g["tau_s_ms"]),
        dt_s=float(g.get("dt_ms", 1.0)) / 1000.0,
        dt_convergence_s=tuple(float(v) / 1000.0 for v in g.get("dt_convergence_ms", ())),
        rate_compensation=bool(g.get("rate_compensation", True)),
        gain_state_probs=(probs[0], probs[1]),
        evaluation=eval_cfg,
    )


def expand_grid_conditions(
    cfg: GridConfig,
    *,
    regime: Regime = "ongoing",
    skip_infeasible: bool = True,
) -> tuple[list[Condition], int]:
    """Expand a ``GridConfig`` into validated ``Condition`` instances.

    Returns ``(conditions, n_skipped)`` where ``n_skipped`` counts Cartesian combinations
    excluded because ``rate_compensation=True`` requires ``min(lambda_bar) * g_1 >= nu * phi``.
    """
    conditions: list[Condition] = []
    n_skipped = 0

    axes = itertools.product(
        cfg.n_neurons,
        cfg.phi,
        cfg.nu_hz,
        cfg.lambda_bar_hz,
        cfg.cv_g,
        cfg.tau_g_s,
        cfg.tau_s_s,
    )
    for n, phi, nu, lam, cv_g, tau_g, tau_s in axes:
        if (
            skip_infeasible
            and cfg.rate_compensation
            and not GenParams.is_rate_compensation_feasible(
                lam, cv_g, nu, phi, cfg.gain_state_probs
            )
        ):
            n_skipped += 1
            continue
        params = GenParams(
            n_neurons=n,
            phi=phi,
            nu=nu,
            lambda_bar=lam,
            cv_g=cv_g,
            tau_g=tau_g,
            tau_s=tau_s,
            dt=cfg.dt_s,
            rate_compensation=cfg.rate_compensation,
            gain_state_probs=cfg.gain_state_probs,
        )
        name = (
            f"{cfg.phase}_{regime}_N{n}_phi{phi:g}_nu{nu:g}_lam{lam:g}"
            f"_cv{cv_g:g}_tg{tau_g * 1000.0:g}_ts{tau_s * 1000.0:g}"
        )
        if regime == "ongoing":
            cond = Condition(
                name=name,
                regime="ongoing",
                gen_params=params,
                duration_s=cfg.ongoing_duration_s,
                n_trials=cfg.ongoing_n_trials,
                onset_rate_hz=cfg.ongoing_onset_rate_hz,
            )
        else:
            cond = Condition(
                name=name,
                regime="trial_structured",
                gen_params=params,
                duration_s=cfg.trial_duration_s,
                n_trials=cfg.trial_n_trials,
                lock_window_s=cfg.lock_window_s,
                p_lock=cfg.p_lock,
            )
        conditions.append(cond)

    return conditions, n_skipped


@dataclass(frozen=True)
class SpikeBatch:
    """Dense boolean spike tensor with bin width `dt` and start time `t0`."""

    x: torch.Tensor  # bool, shape [trials, N, T]
    dt: float  # seconds
    t0: float = 0.0  # seconds

    def __post_init__(self) -> None:
        if self.x.ndim != 3:
            raise ValueError(
                f"SpikeBatch.x must be 3D [trials, N, T], got shape {tuple(self.x.shape)}"
            )
        if self.x.dtype != torch.bool:
            raise TypeError(f"SpikeBatch.x must have dtype torch.bool, got {self.x.dtype}")
        if self.dt <= 0.0:
            raise ValueError(f"SpikeBatch.dt must be > 0, got {self.dt}")

    @property
    def n_trials(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_neurons(self) -> int:
        return int(self.x.shape[1])

    @property
    def n_steps(self) -> int:
        return int(self.x.shape[2])


@dataclass(frozen=True)
class Truth:
    """Latent ground-truth sequences (`S`, `Z`, and `event_mask`)."""

    S: torch.Tensor  # bool, [trials, T]
    Z: torch.Tensor  # int8, [trials, T]
    event_mask: torch.Tensor  # bool, [trials, T]

    def __post_init__(self) -> None:
        if self.S.ndim != 2 or self.Z.ndim != 2 or self.event_mask.ndim != 2:
            raise ValueError("Truth tensors S, Z, and event_mask must all be 2D [trials, T]")
        if not (self.S.shape == self.Z.shape == self.event_mask.shape):
            raise ValueError(
                f"Truth tensor shapes must match: S={tuple(self.S.shape)}, "
                f"Z={tuple(self.Z.shape)}, event_mask={tuple(self.event_mask.shape)}"
            )
        if self.S.dtype != torch.bool:
            raise TypeError(f"Truth.S must have dtype torch.bool, got {self.S.dtype}")
        if self.Z.dtype != torch.int8:
            raise TypeError(f"Truth.Z must have dtype torch.int8, got {self.Z.dtype}")
        if self.event_mask.dtype != torch.bool:
            raise TypeError(
                f"Truth.event_mask must have dtype torch.bool, got {self.event_mask.dtype}"
            )


@dataclass(frozen=True)
class ObserverOutput:
    """Structured score time series produced by an observer."""

    scores: torch.Tensor  # float, [trials, T]
    observer_name: str
    causal: bool
    lag_s: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, MappingProxyType):
            object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if self.scores.ndim != 2:
            shape = tuple(self.scores.shape)
            raise ValueError(
                f"ObserverOutput.scores must be 2D [trials, T], got shape {shape}"
            )
        if not self.scores.is_floating_point():
            raise TypeError(
                f"ObserverOutput.scores must be floating point, got {self.scores.dtype}"
            )
        if not math.isfinite(self.lag_s) or self.lag_s < 0.0:
            raise ValueError(f"ObserverOutput.lag_s must be finite and >= 0, got {self.lag_s}")

    def __getstate__(self) -> dict[str, Any]:
        return {
            "scores": self.scores,
            "observer_name": self.observer_name,
            "causal": self.causal,
            "lag_s": self.lag_s,
            "metadata": dict(self.metadata),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            if key == "metadata":
                value = MappingProxyType(dict(value))
            object.__setattr__(self, key, value)


@runtime_checkable
class Observer(Protocol):
    """Protocol shared by all observers on the evaluation ladder."""

    name: str
    causal: bool

    def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None: ...

    def score(self, batch: SpikeBatch) -> torch.Tensor: ...  # float, [trials, T]


VALID_UEA_METHODS: tuple[str, ...] = ("analytic_trial_by_trial", "analytic_trial_average")


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


class PartBLockedError(RuntimeError):
    """Raised when code attempts to fetch, load, or analyze a locked Part B session."""


@dataclass(frozen=True)
class SessionFileSpec:
    """File names and subject metadata for one real-data recording session."""

    session_id: str
    subject: str
    nev_file: str
    odml_file: str

    def __post_init__(self) -> None:
        for attr in ("session_id", "subject", "nev_file", "odml_file"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"SessionFileSpec.{attr} must be a non-empty string")


@dataclass(frozen=True)
class RealDataDatasetConfig:
    """Validated dataset source, licensing, format, and per-session file catalog."""

    primary: str
    source: str
    repo: str
    doi: str
    license: str
    format: str
    base_url: str
    data_dir: str
    sessions: Mapping[str, SessionFileSpec]

    def __post_init__(self) -> None:
        sessions_dict = dict(self.sessions)
        for key, spec in sessions_dict.items():
            if not isinstance(spec, SessionFileSpec):
                raise TypeError(
                    f"RealDataDatasetConfig.sessions[{key!r}] must be SessionFileSpec, "
                    f"got {type(spec).__name__}"
                )
            if key != spec.session_id:
                raise ValueError(
                    f"Session key {key!r} does not match spec.session_id {spec.session_id!r}"
                )
        if not isinstance(self.sessions, MappingProxyType):
            object.__setattr__(self, "sessions", MappingProxyType(sessions_dict))
        for attr in (
            "primary",
            "source",
            "repo",
            "doi",
            "license",
            "format",
            "base_url",
            "data_dir",
        ):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip() or val.strip().upper() == "TBD":
                raise ValueError(f"RealDataDatasetConfig.{attr} must be configured, got {val!r}")
        if not self.sessions:
            raise ValueError("RealDataDatasetConfig.sessions must be non-empty")

    def __getstate__(self) -> dict[str, Any]:
        return {
            "primary": self.primary,
            "source": self.source,
            "repo": self.repo,
            "doi": self.doi,
            "license": self.license,
            "format": self.format,
            "base_url": self.base_url,
            "data_dir": self.data_dir,
            "sessions": dict(self.sessions),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            if key == "sessions":
                value = MappingProxyType(dict(value))
            object.__setattr__(self, key, value)


@dataclass(frozen=True)
class DriftCriterionConfig:
    """Unit firing-rate stationarity and block-presence drift-exclusion criteria."""

    max_half_session_rel_drift: float
    min_block_presence_frac: float
    presence_block_trials: int

    def __post_init__(self) -> None:
        _require_finite(self.max_half_session_rel_drift, "max_half_session_rel_drift")
        _require_finite(self.min_block_presence_frac, "min_block_presence_frac")
        if self.max_half_session_rel_drift < 0.0:
            raise ValueError(
                "max_half_session_rel_drift must be >= 0, "
                f"got {self.max_half_session_rel_drift}"
            )
        if not (0.0 <= self.min_block_presence_frac <= 1.0):
            raise ValueError(
                f"min_block_presence_frac must be in [0, 1], got {self.min_block_presence_frac}"
            )
        if self.presence_block_trials < 1:
            raise ValueError(
                f"presence_block_trials must be >= 1, got {self.presence_block_trials}"
            )


@dataclass(frozen=True)
class RealDataSelectionConfig:
    """Unit and pair quality, firing-rate, drift, and electrode-exclusion criteria."""

    require_sua: bool
    min_firing_rate_hz: float
    isi_refractory_s: float
    max_isi_violation_frac: float
    exclude_same_electrode_pairs: bool
    drift_criterion: DriftCriterionConfig

    def __post_init__(self) -> None:
        _require_finite(self.min_firing_rate_hz, "min_firing_rate_hz")
        _require_finite(self.isi_refractory_s, "isi_refractory_s")
        _require_finite(self.max_isi_violation_frac, "max_isi_violation_frac")
        if self.min_firing_rate_hz < 0.0:
            raise ValueError(
                f"min_firing_rate_hz must be >= 0, got {self.min_firing_rate_hz}"
            )
        if self.isi_refractory_s <= 0.0:
            raise ValueError(f"isi_refractory_s must be > 0, got {self.isi_refractory_s}")
        if not (0.0 <= self.max_isi_violation_frac <= 1.0):
            raise ValueError(
                f"max_isi_violation_frac must be in [0, 1], got {self.max_isi_violation_frac}"
            )


@dataclass(frozen=True)
class RealDataExtractionConfig:
    """Trial alignment window, discretization step, and condition stratification."""

    align_event: str
    window_start_s: float
    window_end_s: float
    dt_s: float
    correct_trials_only: bool
    performance_code: int
    stratify_by: str
    strata: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "strata", tuple(str(s) for s in self.strata))
        _require_finite(self.window_start_s, "window_start_s")
        _require_finite(self.window_end_s, "window_end_s")
        _require_finite(self.dt_s, "dt_s")
        if not self.align_event.strip():
            raise ValueError("align_event must be a non-empty string")
        if not self.stratify_by.strip():
            raise ValueError("stratify_by must be a non-empty string")
        if self.window_end_s <= self.window_start_s:
            raise ValueError(
                f"window_end_s ({self.window_end_s}) must exceed "
                f"window_start_s ({self.window_start_s})"
            )
        if self.dt_s <= 0.0:
            raise ValueError(f"dt_s must be > 0, got {self.dt_s}")
        if round((self.window_end_s - self.window_start_s) / self.dt_s) < 1:
            raise ValueError("Extraction window is shorter than one time bin dt_s")
        if not self.strata or any(not s.strip() for s in self.strata):
            raise ValueError("strata must contain non-empty strings")
        if len(set(self.strata)) != len(self.strata):
            raise ValueError(f"strata contains duplicates: {self.strata}")

    @property
    def duration_s(self) -> float:
        return self.window_end_s - self.window_start_s

    @property
    def n_steps(self) -> int:
        return round(self.duration_s / self.dt_s)


@dataclass(frozen=True)
class RealDataSurrogateConfig:
    """Spike-dither surrogate settings in internal SI units (seconds)."""

    dither_half_width_s: float
    n_surrogates: int

    def __post_init__(self) -> None:
        _require_finite(self.dither_half_width_s, "dither_half_width_s")
        if self.dither_half_width_s <= 0.0:
            raise ValueError(
                f"dither_half_width_s must be > 0, got {self.dither_half_width_s}"
            )
        if self.n_surrogates < 1:
            raise ValueError(f"n_surrogates must be >= 1, got {self.n_surrogates}")


@dataclass(frozen=True)
class RealDataSplitsConfig:
    """Disjoint Part A (calibration) and Part B (confirmatory) session splits."""

    part_a_sessions: tuple[str, ...]
    part_b_sessions: tuple[str, ...]
    part_b_locked: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "part_a_sessions", tuple(str(s) for s in self.part_a_sessions))
        object.__setattr__(self, "part_b_sessions", tuple(str(s) for s in self.part_b_sessions))
        if not self.part_a_sessions:
            raise ValueError("part_a_sessions must be non-empty")
        if len(set(self.part_a_sessions)) != len(self.part_a_sessions):
            raise ValueError("part_a_sessions contains duplicate session IDs")
        if len(set(self.part_b_sessions)) != len(self.part_b_sessions):
            raise ValueError("part_b_sessions contains duplicate session IDs")
        overlap = set(self.part_a_sessions) & set(self.part_b_sessions)
        if overlap:
            raise ValueError(f"part_a_sessions and part_b_sessions overlap: {sorted(overlap)}")


@dataclass(frozen=True)
class RealDataAnalysisConfig:
    """HMM fitting, UEA characterization, and posterior predictive check settings."""

    seed_phase: Phase
    seed: int
    hmm_n_restarts: int
    hmm_max_iter: int
    hmm_n_random_pairs: int | None
    hmm_n_top_uea_pairs: int
    n_workers: int
    uea_methods: tuple[str, ...]
    uea_bin_widths_s: tuple[float, ...]
    uea_window_s: float
    uea_step_s: float
    uea_alpha: float
    ppc_n_simulations: int
    ppc_ccg_max_lag_s: float
    ppc_window_s: float
    part_b_seed_phase: Phase = "confirmatory"
    part_b_seed: int = 100101

    def __post_init__(self) -> None:
        object.__setattr__(self, "uea_methods", tuple(str(m) for m in self.uea_methods))
        object.__setattr__(
            self, "uea_bin_widths_s", tuple(float(w) for w in self.uea_bin_widths_s)
        )
        validate_seed_for_phase(self.seed_phase, self.seed)
        validate_seed_for_phase(self.part_b_seed_phase, self.part_b_seed)
        if self.hmm_n_restarts < 1:
            raise ValueError(f"hmm_n_restarts must be >= 1, got {self.hmm_n_restarts}")
        if self.hmm_max_iter < 1:
            raise ValueError(f"hmm_max_iter must be >= 1, got {self.hmm_max_iter}")
        if self.hmm_n_random_pairs is not None and self.hmm_n_random_pairs < 1:
            raise ValueError(
                f"hmm_n_random_pairs must be >= 1 or None, got {self.hmm_n_random_pairs}"
            )
        if self.hmm_n_top_uea_pairs < 0:
            raise ValueError(
                f"hmm_n_top_uea_pairs must be >= 0, got {self.hmm_n_top_uea_pairs}"
            )
        if self.n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {self.n_workers}")
        if not self.uea_methods:
            raise ValueError("uea_methods must be non-empty")
        invalid_m = [m for m in self.uea_methods if m not in VALID_UEA_METHODS]
        if invalid_m:
            raise ValueError(
                f"Invalid uea_methods {invalid_m}; expected subset of {VALID_UEA_METHODS}"
            )
        if not self.uea_bin_widths_s or any(
            not math.isfinite(w) or w <= 0.0 for w in self.uea_bin_widths_s
        ):
            raise ValueError("uea_bin_widths_s must contain finite positive durations")
        _require_finite(self.uea_window_s, "uea_window_s")
        _require_finite(self.uea_step_s, "uea_step_s")
        _require_finite(self.uea_alpha, "uea_alpha")
        _require_finite(self.ppc_ccg_max_lag_s, "ppc_ccg_max_lag_s")
        _require_finite(self.ppc_window_s, "ppc_window_s")
        if self.uea_window_s <= 0.0 or self.uea_step_s <= 0.0:
            raise ValueError("uea_window_s and uea_step_s must be > 0")
        if not (0.0 < self.uea_alpha < 1.0):
            raise ValueError(f"uea_alpha must be in (0, 1), got {self.uea_alpha}")
        if self.ppc_n_simulations < 1:
            raise ValueError(f"ppc_n_simulations must be >= 1, got {self.ppc_n_simulations}")
        if self.ppc_ccg_max_lag_s <= 0.0 or self.ppc_window_s <= 0.0:
            raise ValueError("ppc_ccg_max_lag_s and ppc_window_s must be > 0")


@dataclass(frozen=True)
class RealDataConfig:
    """Validated real-data YAML configuration with Part B access guard."""

    status: str
    dataset: RealDataDatasetConfig
    selection: RealDataSelectionConfig
    extraction: RealDataExtractionConfig
    surrogates: RealDataSurrogateConfig
    splits: RealDataSplitsConfig
    analysis: RealDataAnalysisConfig

    def __post_init__(self) -> None:
        known = set(self.dataset.sessions)
        unknown_a = set(self.splits.part_a_sessions) - known
        unknown_b = set(self.splits.part_b_sessions) - known
        if unknown_a:
            raise ValueError(f"part_a_sessions not in dataset.sessions: {sorted(unknown_a)}")
        if unknown_b:
            raise ValueError(f"part_b_sessions not in dataset.sessions: {sorted(unknown_b)}")
        # Enforce disjoint subjects between Part A and Part B.
        subj_a = {self.dataset.sessions[s].subject for s in self.splits.part_a_sessions}
        subj_b = {self.dataset.sessions[s].subject for s in self.splits.part_b_sessions}
        if subj_a & subj_b:
            raise ValueError(
                f"Part A and Part B share subjects: {sorted(subj_a & subj_b)}"
            )

    def assert_session_allowed(self, session_id: str, *, allow_part_b: bool = False) -> None:
        """Refuse unknown sessions and strictly block Part B sessions while locked."""
        if session_id not in self.dataset.sessions:
            raise ValueError(
                f"Unknown session {session_id!r}; configured sessions: "
                f"{sorted(self.dataset.sessions)}"
            )
        if session_id in self.splits.part_b_sessions:
            if self.splits.part_b_locked:
                raise PartBLockedError(
                    f"Session {session_id!r} belongs to Part B and cannot be accessed while "
                    "part_b_locked=true"
                )
            if not allow_part_b:
                raise PartBLockedError(
                    f"Session {session_id!r} belongs to Part B; explicit allow_part_b=True "
                    "is required"
                )
            return
        if session_id not in self.splits.part_a_sessions:
            raise ValueError(
                f"Session {session_id!r} is not assigned to part_a_sessions or part_b_sessions"
            )

    def config_hash(self) -> str:
        """Stable SHA-256 digest of scientific real-data settings (excludes n_workers)."""
        payload = {
            "status": self.status,
            "dataset": {
                "primary": self.dataset.primary,
                "source": self.dataset.source,
                "repo": self.dataset.repo,
                "doi": self.dataset.doi,
                "license": self.dataset.license,
                "format": self.dataset.format,
                "base_url": self.dataset.base_url,
                "data_dir": self.dataset.data_dir,
                "sessions": {
                    sid: {
                        "subject": spec.subject,
                        "nev_file": spec.nev_file,
                        "odml_file": spec.odml_file,
                    }
                    for sid, spec in sorted(self.dataset.sessions.items())
                },
            },
            "selection": {
                "require_sua": self.selection.require_sua,
                "min_firing_rate_hz": self.selection.min_firing_rate_hz,
                "isi_refractory_s": self.selection.isi_refractory_s,
                "max_isi_violation_frac": self.selection.max_isi_violation_frac,
                "exclude_same_electrode_pairs": self.selection.exclude_same_electrode_pairs,
                "max_drift_criterion": {
                    "max_half_session_rel_drift": (
                        self.selection.drift_criterion.max_half_session_rel_drift
                    ),
                    "min_block_presence_frac": (
                        self.selection.drift_criterion.min_block_presence_frac
                    ),
                    "presence_block_trials": self.selection.drift_criterion.presence_block_trials,
                },
            },
            "extraction": {
                "align_event": self.extraction.align_event,
                "window_start_s": self.extraction.window_start_s,
                "window_end_s": self.extraction.window_end_s,
                "dt_s": self.extraction.dt_s,
                "correct_trials_only": self.extraction.correct_trials_only,
                "performance_code": self.extraction.performance_code,
                "stratify_by": self.extraction.stratify_by,
                "strata": list(self.extraction.strata),
            },
            "surrogates": {
                "dither_half_width_s": self.surrogates.dither_half_width_s,
                "n_surrogates": self.surrogates.n_surrogates,
            },
            "splits": {
                "part_a_sessions": list(self.splits.part_a_sessions),
                "part_b_sessions": list(self.splits.part_b_sessions),
                "part_b_locked": self.splits.part_b_locked,
            },
            "analysis": {
                "seed_phase": self.analysis.seed_phase,
                "seed": self.analysis.seed,
                "part_b_seed_phase": self.analysis.part_b_seed_phase,
                "part_b_seed": self.analysis.part_b_seed,
                "hmm_n_restarts": self.analysis.hmm_n_restarts,
                "hmm_max_iter": self.analysis.hmm_max_iter,
                "hmm_n_random_pairs": self.analysis.hmm_n_random_pairs,
                "hmm_n_top_uea_pairs": self.analysis.hmm_n_top_uea_pairs,
                "uea_methods": list(self.analysis.uea_methods),
                "uea_bin_widths_s": list(self.analysis.uea_bin_widths_s),
                "uea_window_s": self.analysis.uea_window_s,
                "uea_step_s": self.analysis.uea_step_s,
                "uea_alpha": self.analysis.uea_alpha,
                "ppc_n_simulations": self.analysis.ppc_n_simulations,
                "ppc_ccg_max_lag_s": self.analysis.ppc_ccg_max_lag_s,
                "ppc_window_s": self.analysis.ppc_window_s,
            },
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_realdata_config(path: str | Path) -> RealDataConfig:
    """Parse and validate a real-data YAML configuration into a ``RealDataConfig``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {path}")

    ds_raw = raw["dataset"]
    sessions_raw = ds_raw["sessions"]
    if not isinstance(sessions_raw, Mapping):
        raise ValueError(f"dataset.sessions must be a mapping in {path}")
    sessions = {
        str(sid): SessionFileSpec(
            session_id=str(sid),
            subject=str(spec["subject"]),
            nev_file=str(spec["nev_file"]),
            odml_file=str(spec["odml_file"]),
        )
        for sid, spec in sessions_raw.items()
    }
    dataset = RealDataDatasetConfig(
        primary=str(ds_raw["primary"]),
        source=str(ds_raw["source"]),
        repo=str(ds_raw["repo"]),
        doi=str(ds_raw["doi"]),
        license=str(ds_raw["license"]),
        format=str(ds_raw["format"]),
        base_url=str(ds_raw["base_url"]),
        data_dir=str(ds_raw["data_dir"]),
        sessions=sessions,
    )

    sel_raw = raw["selection"]
    drift_raw = sel_raw["max_drift_criterion"]
    if not isinstance(drift_raw, Mapping):
        raise ValueError(
            f"selection.max_drift_criterion must be a mapping in {path}, got {drift_raw!r}"
        )
    drift_cfg = DriftCriterionConfig(
        max_half_session_rel_drift=float(drift_raw["max_half_session_rel_drift"]),
        min_block_presence_frac=float(drift_raw["min_block_presence_frac"]),
        presence_block_trials=int(drift_raw["presence_block_trials"]),
    )
    selection = RealDataSelectionConfig(
        require_sua=bool(sel_raw.get("require_sua", True)),
        min_firing_rate_hz=float(sel_raw["min_firing_rate_hz"]),
        isi_refractory_s=float(sel_raw["isi_refractory_ms"]) / 1000.0,
        max_isi_violation_frac=float(sel_raw["max_isi_violation_frac"]),
        exclude_same_electrode_pairs=bool(sel_raw["exclude_same_electrode_pairs"]),
        drift_criterion=drift_cfg,
    )

    ext_raw = raw["extraction"]
    extraction = RealDataExtractionConfig(
        align_event=str(ext_raw["align_event"]),
        window_start_s=float(ext_raw["window_start_s"]),
        window_end_s=float(ext_raw["window_end_s"]),
        dt_s=float(ext_raw["dt_ms"]) / 1000.0,
        correct_trials_only=bool(ext_raw.get("correct_trials_only", True)),
        performance_code=int(ext_raw.get("performance_code", 255)),
        stratify_by=str(ext_raw["stratify_by"]),
        strata=tuple(str(s) for s in ext_raw["strata"]),
    )

    sur_raw = raw["surrogates"]
    surrogates = RealDataSurrogateConfig(
        dither_half_width_s=float(sur_raw["dither_half_width_ms"]) / 1000.0,
        n_surrogates=int(sur_raw["n_surrogates"]),
    )

    spl_raw = raw["splits"]
    splits = RealDataSplitsConfig(
        part_a_sessions=tuple(str(s) for s in spl_raw["part_a_sessions"]),
        part_b_sessions=tuple(str(s) for s in spl_raw["part_b_sessions"]),
        part_b_locked=bool(spl_raw["part_b_locked"]),
    )

    an_raw = raw["analysis"]
    raw_n_rand = an_raw.get("hmm_n_random_pairs")
    analysis = RealDataAnalysisConfig(
        seed_phase=an_raw["seed_phase"],
        seed=int(an_raw["seed"]),
        part_b_seed_phase=an_raw.get("part_b_seed_phase", "confirmatory"),
        part_b_seed=int(an_raw.get("part_b_seed", 100101)),
        hmm_n_restarts=int(an_raw["hmm_n_restarts"]),
        hmm_max_iter=int(an_raw["hmm_max_iter"]),
        hmm_n_random_pairs=None if raw_n_rand is None else int(raw_n_rand),
        hmm_n_top_uea_pairs=int(an_raw.get("hmm_n_top_uea_pairs", 40)),
        n_workers=int(an_raw.get("n_workers", 1)),
        uea_methods=tuple(str(m) for m in an_raw["uea_methods"]),
        uea_bin_widths_s=tuple(float(w) / 1000.0 for w in an_raw["uea_bin_widths_ms"]),
        uea_window_s=float(an_raw["uea_window_ms"]) / 1000.0,
        uea_step_s=float(an_raw["uea_step_ms"]) / 1000.0,
        uea_alpha=float(an_raw["uea_alpha"]),
        ppc_n_simulations=int(an_raw["ppc_n_simulations"]),
        ppc_ccg_max_lag_s=float(an_raw["ppc_ccg_max_lag_ms"]) / 1000.0,
        ppc_window_s=float(an_raw["ppc_window_ms"]) / 1000.0,
    )

    return RealDataConfig(
        status=str(raw.get("status", "provisional")),
        dataset=dataset,
        selection=selection,
        extraction=extraction,
        surrogates=surrogates,
        splits=splits,
        analysis=analysis,
    )
