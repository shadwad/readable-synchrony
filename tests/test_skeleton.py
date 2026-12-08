"""Skeleton verification tests: imports, core interfaces, config validation, and seeding."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import readsync
from readsync.seeds import (
    PHASE_SEED_RANGES,
    derive_seed_sequence,
    make_rngs,
    validate_seed_for_phase,
)
from readsync.types import (
    Condition,
    GenParams,
    Observer,
    ObserverOutput,
    SeedBlock,
    SpikeBatch,
    Truth,
    expand_grid_conditions,
    load_grid_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module_name",
    [
        "readsync",
        "readsync.types",
        "readsync.seeds",
        "readsync.generate",
        "readsync.theory",
        "readsync.oracle",
        "readsync.hmm",
        "readsync.uea",
        "readsync.srm",
        "readsync.circuits",
        "readsync.learned",
        "readsync.metrics",
        "readsync.realdata",
        "readsync.io",
    ],
)
def test_package_modules_import(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None


@pytest.mark.parametrize(
    "dependency",
    [
        "torch",
        "numpy",
        "scipy",
        "elephant",
        "elephant.unitary_event_analysis",
        "neo",
        "quantities",
        "pynwb",
        "dandi",
        "xarray",
        "zarr",
        "snakemake",
        "yaml",
        "matplotlib",
    ],
)
def test_stack_dependencies_import(dependency: str) -> None:
    mod = importlib.import_module(dependency)
    assert mod is not None


def test_elephant_uea_entrypoint_present() -> None:
    from elephant import unitary_event_analysis

    assert hasattr(unitary_event_analysis, "jointJ_window_analysis")


def test_gen_params_gain_moments_and_stationarity() -> None:
    params = GenParams(
        n_neurons=5,
        phi=0.6,
        nu=3.0,
        lambda_bar=20.0,
        cv_g=0.5,
        tau_g=0.1,
        tau_s=0.3,
        dt=0.001,
        gain_state_probs=(0.8, 0.2),
    )
    pi = np.array(params.gain_state_probs)
    g = np.array(params.gain_levels)
    p_mat = np.array(params.gain_transition_matrix)

    assert math.isclose(float(pi @ g), 1.0, rel_tol=1e-12)
    var_g = float(pi @ ((g - 1.0) ** 2))
    assert math.isclose(var_g, params.cv_g**2, rel_tol=1e-12)
    np.testing.assert_allclose(p_mat.sum(axis=1), np.ones(2), atol=1e-12)
    np.testing.assert_allclose(pi @ p_mat, pi, atol=1e-12)

    eigvals = np.sort(np.linalg.eigvals(p_mat).real)
    assert math.isclose(eigvals[0], 1.0 - params.dt / params.tau_g, rel_tol=1e-12)


def test_gen_params_sequence_coercion_and_rate_compensation_constraint() -> None:
    # Lists passed to lambda_bar are coerced to tuples cleanly.
    p_list = GenParams(
        n_neurons=3,
        phi=0.6,
        nu=2.0,
        lambda_bar=[10.0, 15.0, 20.0],
        cv_g=0.25,
        tau_g=0.1,
        tau_s=0.3,
    )
    assert p_list.lambda_bar_tuple == (10.0, 15.0, 20.0)

    # With pi=(0.8, 0.2) and cv_g=1.0 -> g_1 = 0.5; lambda_bar * g_1 = 2.5 < nu * phi = 3.0.
    assert not GenParams.is_rate_compensation_feasible(5.0, 1.0, 3.0, 1.0, (0.8, 0.2))
    with pytest.raises(ValueError, match="Rate compensation"):
        GenParams(
            n_neurons=2,
            phi=1.0,
            nu=3.0,
            lambda_bar=5.0,
            cv_g=1.0,
            tau_g=0.1,
            tau_s=0.3,
            rate_compensation=True,
            gain_state_probs=(0.8, 0.2),
        )

    uncomp = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=3.0,
        lambda_bar=5.0,
        cv_g=1.0,
        tau_g=0.1,
        tau_s=0.3,
        rate_compensation=False,
        gain_state_probs=(0.8, 0.2),
    )
    assert not uncomp.rate_compensation


def test_gen_params_from_config_dict_units() -> None:
    params = GenParams.from_config_dict(
        {
            "n_neurons": 3,
            "phi": 0.6,
            "nu_hz": 3.0,
            "lambda_bar_hz": 20.0,
            "cv_g": 0.25,
            "tau_g_ms": 100.0,
            "tau_s_ms": 300.0,
            "dt_ms": 1.0,
            "rate_compensation": True,
            "gain_state_probs": [0.8, 0.2],
        }
    )
    assert math.isclose(params.tau_g, 0.1)
    assert math.isclose(params.tau_s, 0.3)
    assert math.isclose(params.dt, 0.001)
    assert params.lambda_bar_tuple == (20.0, 20.0, 20.0)


def test_core_dataclasses_and_observer_protocol() -> None:
    x = torch.zeros((2, 3, 10), dtype=torch.bool)
    batch = SpikeBatch(x=x, dt=0.001)
    assert (batch.n_trials, batch.n_neurons, batch.n_steps) == (2, 3, 10)

    truth = Truth(
        S=torch.zeros((2, 10), dtype=torch.bool),
        Z=torch.zeros((2, 10), dtype=torch.int8),
        event_mask=torch.zeros((2, 10), dtype=torch.bool),
    )
    assert truth.S.shape == (2, 10)

    class ZeroObserver:
        name = "zero"
        causal = True

        def fit(self, train: SpikeBatch, truth: Truth | None = None) -> None:
            return None

        def score(self, batch: SpikeBatch) -> torch.Tensor:
            return torch.zeros((batch.n_trials, batch.n_steps), dtype=torch.float32)

    obs = ZeroObserver()
    assert isinstance(obs, Observer)
    scores = obs.score(batch)
    out = ObserverOutput(scores=scores, observer_name=obs.name, causal=obs.causal)
    assert out.scores.shape == (2, 10)

    with pytest.raises(TypeError, match="torch.bool"):
        SpikeBatch(x=torch.zeros((2, 3, 10), dtype=torch.float32), dt=0.001)


def test_condition_hash_determinism_and_immutability() -> None:
    params = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=3.0,
        lambda_bar=20.0,
        cv_g=0.25,
        tau_g=0.1,
        tau_s=0.3,
    )
    c1 = Condition(
        name="demo", regime="ongoing", gen_params=params, duration_s=10.0, tags={"a": 1}
    )
    c2 = Condition(
        name="demo", regime="ongoing", gen_params=params, duration_s=10.0, tags={"a": 1}
    )
    c3 = Condition(name="demo", regime="ongoing", gen_params=params, duration_s=20.0)
    assert c1.condition_hash() == c2.condition_hash()
    assert c1.condition_hash() != c3.condition_hash()
    assert c1.n_steps == 10_000
    with pytest.raises(TypeError):
        c1.tags["a"] = 2  # type: ignore[index]


def test_phase_seed_validation_and_determinism() -> None:
    validate_seed_for_phase("dev", 0)
    validate_seed_for_phase("dev", 9_999)
    validate_seed_for_phase("pilot", 10_000)
    validate_seed_for_phase("pilot", 19_999)
    validate_seed_for_phase("confirmatory", 100_000)

    with pytest.raises(ValueError):
        validate_seed_for_phase("dev", 10_000)
    with pytest.raises(ValueError):
        validate_seed_for_phase("pilot", 9_999)
    with pytest.raises(ValueError):
        validate_seed_for_phase("pilot", 20_000)
    with pytest.raises(ValueError):
        validate_seed_for_phase("confirmatory", 99_999)

    with pytest.raises(ValueError, match="overlap"):
        SeedBlock(
            phase="dev",
            eval_start=0,
            n_eval=10,
            calibration_start=5,
            n_calibration=5,
            train_start=100,
            n_train=5,
        )

    cond_hash = "a" * 64
    r1 = make_rngs("dev", cond_hash, 42, stream="eval")
    r2 = make_rngs("dev", cond_hash, 42, stream="eval")
    r_cal = make_rngs("dev", cond_hash, 42, stream="calibration")

    np.testing.assert_array_equal(r1.numpy_rng.random(8), r2.numpy_rng.random(8))
    assert torch.equal(
        torch.rand(8, generator=r1.torch_generator),
        torch.rand(8, generator=r2.torch_generator),
    )
    assert r1.torch_seed != r_cal.torch_seed
    assert derive_seed_sequence("dev", cond_hash, 1).entropy != derive_seed_sequence(
        "dev", cond_hash, 2
    ).entropy


@pytest.mark.parametrize(
    "rel_path",
    [
        "config/grids/dev.yaml",
        "config/grids/pilot.yaml",
        "config/grids/confirmatory.yaml",
    ],
)
def test_grid_configs_validate_into_dataclasses(rel_path: str) -> None:
    cfg = load_grid_config(REPO_ROOT / rel_path)
    assert cfg.phase in PHASE_SEED_RANGES
    assert len(cfg.config_hash()) == 64

    conds, n_skipped = expand_grid_conditions(cfg, regime="ongoing", skip_infeasible=True)
    assert len(conds) > 0
    if cfg.phase == "dev":
        assert n_skipped == 0
    else:
        assert n_skipped > 0

    conds_ts, _ = expand_grid_conditions(cfg, regime="trial_structured", skip_infeasible=True)
    assert len(conds_ts) == len(conds)


@pytest.mark.parametrize("rel_path", ["config/observers.yaml", "config/realdata.yaml"])
def test_auxiliary_yaml_configs_parse(rel_path: str) -> None:
    data = yaml.safe_load((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["status"] in ("provisional", "frozen")


def test_version_exposed() -> None:
    assert isinstance(readsync.__version__, str)
    assert readsync.__version__ == "0.1.0"
