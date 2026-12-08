"""Tests for observer configs, synthetic experiment pipeline, PC1-PC4 gates, and power analysis."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from readsync.generate import generate_batch
from readsync.io import load_results_zarr
from readsync.pipeline import (
    _ensure_phase_execution_allowed,
    _eval_observer_on_pair,
    _score_observer_raw,
    _select_stratified_realistic_subset,
    _shift_lag_scores,
    aggregate_results,
    compute_bootstrap_tost_power_analysis,
    evaluate_pc_checks,
    run_e1_theory,
    run_e2_readability,
    run_e3_confound_and_lags,
    run_e4_circuits,
    run_e6_robustness,
)
from readsync.plots import (
    plot_f1_schematic,
    plot_f2_theory_vs_simulation,
    plot_f3_readability_map,
    plot_f4_gap_decomposition,
    plot_f5_circuit_tradeoff,
)
from readsync.seeds import make_rngs
from readsync.types import (
    Condition,
    EvaluationConfig,
    GenParams,
    GridConfig,
    SeedBlock,
    load_grid_config,
    load_observers_config,
    load_realdata_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_observers_config_and_hash_includes_training_budget() -> None:
    cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    assert cfg.o2_lags_s == (0.0, 0.01, 0.025, 0.05, 0.1, 0.2)
    assert cfg.uea.methods == ("analytic_trial_by_trial", "analytic_trial_average")
    assert cfg.uea.bin_widths_s == (0.001, 0.005)
    assert cfg.circuits.modes == ("rate", "spiking")
    assert cfg.circuits.parameterizations == ("derived", "tuned")
    assert cfg.learned.role == "secondary"
    assert cfg.learned.batch_size == 32
    assert cfg.learned.max_epochs == 30
    base_hash = cfg.config_hash()
    assert len(base_hash) == 64

    # Changing E5 training budget must change ObserversConfig.config_hash().
    alt_learned = dataclasses.replace(cfg.learned, max_epochs=15)
    alt_cfg = dataclasses.replace(cfg, learned=alt_learned)
    assert alt_cfg.config_hash() != base_hash


def test_causal_o2_lag_shift_and_exceedance_o1_beats_o2() -> None:
    grid_cfg = load_grid_config(REPO_ROOT / "config" / "grids" / "dev.yaml")
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    p = GenParams(
        n_neurons=10, phi=0.6, nu=10.0, lambda_bar=20.0, cv_g=0.5, tau_g=0.1, tau_s=0.3, dt=0.001
    )
    cond = Condition(
        "o1_o2_lag_check", "ongoing", p, duration_s=15.0, n_trials=2, onset_rate_hz=0.5
    )
    cal_b, cal_t = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 1000, stream="cal"))
    ev_b, ev_t = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 0, stream="eval"))

    # _shift_lag_scores moves scores strictly forward in time (causal decision at t + L).
    sample = torch.arange(10, dtype=torch.float64).unsqueeze(0)
    shifted = _shift_lag_scores(sample, 3)
    assert torch.isneginf(shifted[0, :3]).all()
    assert torch.equal(shifted[0, 3:], sample[0, :7])

    # With alarm_mode='exceedance', O1 (hindsight) achieves P_D >= O2 - small sampling jitter,
    # and shifted O2-L(100ms) has strictly longer latency than O2 (no acausal cheating).
    dev_grid = dataclasses.replace(
        grid_cfg,
        seeds=SeedBlock("dev", 0, 1, 1000, 1, 2000, 1),
    )
    res_o1 = _eval_observer_on_pair(
        "O1", cond, cal_b, cal_t, ev_b, ev_t, grid_cfg=dev_grid, obs_cfg=obs_cfg
    )
    res_o2 = _eval_observer_on_pair(
        "O2", cond, cal_b, cal_t, ev_b, ev_t, grid_cfg=dev_grid, obs_cfg=obs_cfg
    )
    res_l50 = _eval_observer_on_pair(
        "O2-L(50ms)", cond, cal_b, cal_t, ev_b, ev_t, grid_cfg=dev_grid, obs_cfg=obs_cfg
    )
    assert float(res_o1["auc_binwise"][0]) > float(res_o2["auc_binwise"][0])
    assert float(res_l50["auc_binwise"][0]) >= float(res_o2["auc_binwise"][0]) - 0.01
    assert float(res_o1["p_d"][0]) >= float(res_o2["p_d"][0]) - 0.05
    if np.isfinite(res_l50["latency_median_s"][0]) and np.isfinite(res_o2["latency_median_s"][0]):
        assert float(res_l50["latency_median_s"][0]) > float(res_o2["latency_median_s"][0])


def test_stratified_agnostic_subset_covers_all_signal_axes() -> None:
    conf_cfg = load_grid_config(REPO_ROOT / "config" / "grids" / "confirmatory.yaml")
    sub_cfg = dataclasses.replace(conf_cfg, tau_g_s=(0.100,), tau_s_s=(0.300,))
    conds, _ = load_grid_config(REPO_ROOT / "config" / "grids" / "confirmatory.yaml"), 0
    del conds
    from readsync.types import expand_grid_conditions

    all_conds, _ = expand_grid_conditions(sub_cfg, regime="ongoing", skip_infeasible=True)
    real_idx = [i for i, c in enumerate(all_conds) if c.gen_params.cv_g <= 0.5 + 1e-12]
    chosen = _select_stratified_realistic_subset(
        all_conds,
        real_idx,
        max_conditions=24,
        seed_phase="confirmatory",
        config_hash=conf_cfg.config_hash(),
        seed=110000,
    )
    assert len(chosen) == 24
    phis = {c.gen_params.phi for c in chosen}
    nus = {c.gen_params.nu for c in chosen}
    assert phis == {0.3, 0.6, 1.0}
    assert nus == {1.0, 3.0, 10.0}


def test_pipeline_end_to_end_smoke_and_aggregation(tmp_path: Path) -> None:
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    smoke_grid = GridConfig(
        phase="dev",
        status="provisional",
        seeds=SeedBlock(
            phase="dev",
            eval_start=0,
            n_eval=2,
            calibration_start=100,
            n_calibration=2,
            train_start=200,
            n_train=2,
        ),
        ongoing_duration_s=2.0,
        ongoing_n_trials=1,
        ongoing_onset_rate_hz=0.8,
        trial_duration_s=0.6,
        trial_n_trials=6,
        lock_window_s=(0.25, 0.30),
        p_lock=0.8,
        n_neurons=(3,),
        phi=(0.6,),
        nu_hz=(10.0,),
        lambda_bar_hz=(20.0,),
        cv_g=(0.0, 0.5),
        tau_g_s=(0.100,),
        tau_s_s=(0.300,),
        dt_s=0.001,
        rate_compensation=True,
        gain_state_probs=(0.8, 0.2),
        evaluation=EvaluationConfig(
            target_far_hz=0.5,
            latency_budget_s=0.100,
            pre_window_s=0.010,
            refractory_s=0.050,
            lag_grid_s=(0.0, 0.025),
            sesoi_pd=0.05,
            uea_power_threshold=0.8,
            unreadable_pd_threshold=0.5,
            alarm_mode="exceedance",
        ),
    )

    e1_p = run_e1_theory(smoke_grid, obs_cfg, tmp_path / "e1.zarr")
    e2_p = run_e2_readability(smoke_grid, obs_cfg, tmp_path / "e2.zarr", workers=1)
    e3_p = run_e3_confound_and_lags(smoke_grid, obs_cfg, tmp_path / "e3.zarr", workers=1)
    e4_p = run_e4_circuits(smoke_grid, obs_cfg, tmp_path / "e4.zarr", workers=1)
    e6_p = run_e6_robustness(smoke_grid, obs_cfg, tmp_path / "e6.zarr", workers=1)

    report_path = tmp_path / "report.json"
    summary_p = aggregate_results(
        smoke_grid,
        obs_cfg,
        e1_path=e1_p,
        e2_path=e2_p,
        e3_path=e3_p,
        e4_path=e4_p,
        e6_path=e6_p,
        output_path=tmp_path / "summary.zarr",
        report_json_path=report_path,
        run_benchmark=False,
    )

    e1_ds = load_results_zarr(e1_p)
    e2_ds = load_results_zarr(e2_p)
    e4_ds = load_results_zarr(e4_p)
    sum_ds = load_results_zarr(summary_p)
    assert "pc1_strong_p_d" in e1_ds
    assert "stagger_t2_contam" in e4_ds
    assert e2_ds.attrs["phase"] == "dev"
    assert sum_ds.attrs["phase"] == "dev"
    assert sum_ds.attrs["alarm_mode"] == "exceedance"
    assert "gap_p_subst_holm" in sum_ds
    assert "gap_outcome_unadjusted" in sum_ds
    assert set(sum_ds["gap"].values.tolist()) == {
        "delta_H",
        "delta_K",
        "delta_I_CS_rate",
        "delta_I_CG_rate",
        "delta_I_CSG_rate",
    }
    assert np.all(np.isfinite(sum_ds["o2_pd_mean"].values))

    # Holm-adjusted gap_outcome must stay consistent with gap_p_tost_holm and gap_p_subst_holm.
    for ci in range(sum_ds.sizes["condition"]):
        for gi in range(sum_ds.sizes["gap"]):
            out_lbl = str(sum_ds["gap_outcome"].values[ci, gi])
            p_eq = float(sum_ds["gap_p_tost_holm"].values[ci, gi])
            p_sub = float(sum_ds["gap_p_subst_holm"].values[ci, gi])
            if out_lbl == "negligible":
                assert p_eq < 0.05
            elif out_lbl == "substantial":
                assert p_sub < 0.05

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["alarm_mode"] == "exceedance"
    assert "e1_summary" in report
    assert "gap_outcomes_holm" in report["e2_summary"]
    assert "pc_checks" in report
    assert set(report["pc_checks"].keys()) == {"pc1", "pc2", "pc3", "pc4", "all_passed"}
    assert len(report["e2_summary"]["dbu_sensitivity"]) == 9

    power = compute_bootstrap_tost_power_analysis(
        e2_ds,
        e4_ds,
        grid_cfg=smoke_grid,
        sesoi_grid=(0.05,),
        n_eval_grid=(10, 20),
        n_cal_grid=(10, 20),
    )
    assert len(power["calibration_precision"]) == 2
    assert (
        power["calibration_precision"][0]["effective_non_episode_time_s"]
        < power["calibration_precision"][0]["total_cal_time_s"]
    )

    # Smoke-test publication figures F1-F5 from smoke Zarr outputs.
    plot_f1_schematic(tmp_path / "f1.pdf", output_png=tmp_path / "f1.png")
    plot_f2_theory_vs_simulation(e1_p, e2_p, tmp_path / "f2.pdf", output_png=tmp_path / "f2.png")
    plot_f3_readability_map(e2_p, tmp_path / "f3.pdf", output_png=tmp_path / "f3.png")
    plot_f4_gap_decomposition(e2_p, e3_p, tmp_path / "f4.pdf", output_png=tmp_path / "f4.png")
    plot_f5_circuit_tradeoff(e4_p, tmp_path / "f5.pdf", output_png=tmp_path / "f5.png")
    for tag in ("f1", "f2", "f3", "f4", "f5"):
        assert (tmp_path / f"{tag}.pdf").stat().st_size > 1000
        assert (tmp_path / f"{tag}.png").stat().st_size > 1000


def test_snakemake_pilot_and_confirmatory_dry_run() -> None:
    for target in (
        "all",
        "pilot",
        "confirmatory",
        "confirmatory_with_e5",
        "realdata_partA",
        "realdata_partB",
    ):
        proc = subprocess.run(
            ["snakemake", "--snakefile", "workflow/Snakefile", "--dry-run", "--cores", "1", target],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"target={target}:\n{proc.stdout}\n{proc.stderr}"


def test_chunked_observer_scoring_matches_exact() -> None:
    grid_cfg = load_grid_config(REPO_ROOT / "config" / "grids" / "dev.yaml")
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    p = GenParams(
        n_neurons=4, phi=0.8, nu=5.0, lambda_bar=20.0, cv_g=0.25, tau_g=0.1, tau_s=0.2, dt=0.001
    )
    cond = Condition("chunk_test", "ongoing", p, duration_s=1.0, n_trials=4, onset_rate_hz=0.5)
    batch, truth = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 0, stream="eval"))

    for obs_name in (
        "O1",
        "O2",
        "O2*",
        "O2-L(25ms)",
        "C-S(derived,rate)",
        "C-G(derived,rate)",
        "C-SG(derived,rate)",
    ):
        full = _score_observer_raw(
            obs_name, cond, batch, grid_cfg=grid_cfg, obs_cfg=obs_cfg,
            truth=truth, max_chunk_elements=10**9,
        )
        chunked = _score_observer_raw(
            obs_name, cond, batch, grid_cfg=grid_cfg, obs_cfg=obs_cfg,
            truth=truth, max_chunk_elements=1,
        )
        torch.testing.assert_close(full, chunked, atol=1e-14, rtol=1e-14)


def test_confirmatory_status_guard_and_strict_pc_gate() -> None:
    conf_cfg = load_grid_config(REPO_ROOT / "config" / "grids" / "confirmatory.yaml")
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    _ensure_phase_execution_allowed(conf_cfg)

    unfrozen = dataclasses.replace(conf_cfg, status="provisional_unfrozen")
    with pytest.raises(RuntimeError, match="status='frozen'"):
        _ensure_phase_execution_allowed(unfrozen)
    _ensure_phase_execution_allowed(unfrozen, allow_unfrozen=True)

    n_seed = 20
    e1_pass = xr.Dataset(
        data_vars={
            "pc1_p_d": (("pc_observer", "seed"), np.full((2, n_seed), 0.52)),
            "pc1_strong_p_d": (("pc_observer", "seed"), np.full((2, n_seed), 0.94)),
            "pc2_far_hz": (("pc_observer", "seed"), np.full((2, n_seed), 0.10)),
            "pc2_uea_fpr": (("uea_method", "seed"), np.full((2, n_seed), 0.045)),
            "pc3_uea_fpr": (
                ("uea_method", "seed"),
                np.vstack([np.full(n_seed, 0.045), np.full(n_seed, 0.25)]),
            ),
            "pc3_emp_inflation": (("seed",), np.full(n_seed, 1.94)),
        },
        coords={
            "pc_observer": ["O2", "C-S(derived,rate)"],
            "uea_method": ["analytic_trial_by_trial", "analytic_trial_average"],
        },
        attrs={
            "pc1_arrival_ceiling": 0.5523,
            "pc2_eval_duration_s": 60.0,
            "pc3_t1_pred_inflation": 1.9375,
        },
    )
    e2_pass = xr.Dataset(
        data_vars={"p_d": (("condition", "observer", "seed"), np.full((1, 2, n_seed), 0.5))},
        coords={"condition": ["c0"], "observer": ["O2", "C-S(derived,rate)"]},
    )
    gate_ok = evaluate_pc_checks(e1_pass, e2_pass, e2_pass, grid_cfg=conf_cfg, obs_cfg=obs_cfg)
    assert gate_ok["all_passed"] is True

    # Degenerate zero-FAR null observer must fail PC2.
    e1_zero_far = e1_pass.copy(deep=True)
    e1_zero_far["pc2_far_hz"].values[1, :] = 0.0
    gate_zero_far = evaluate_pc_checks(
        e1_zero_far, e2_pass, e2_pass, grid_cfg=conf_cfg, obs_cfg=obs_cfg
    )
    assert gate_zero_far["pc2"]["passed"] is False

    # PC2 uses a fixed +-30% tolerance around the target FAR.
    for far, ok in ((0.075, True), (0.125, True), (0.065, False), (0.135, False)):
        e1_far = e1_pass.copy(deep=True)
        e1_far["pc2_far_hz"].values[1, :] = far
        gate_far = evaluate_pc_checks(e1_far, e2_pass, e2_pass, grid_cfg=conf_cfg, obs_cfg=obs_cfg)
        assert gate_far["pc2"]["passed"] is ok

    def _pc4_ds(excess: float) -> xr.Dataset:
        rng = np.random.default_rng(0)
        o2 = np.full(n_seed, 0.50)
        other = o2 + excess + 0.002 * rng.standard_normal(n_seed)
        return xr.Dataset(
            data_vars={"p_d": (("condition", "observer", "seed"), np.array([[o2, other]]))},
            coords={"condition": ["c0"], "observer": ["O2", "C-G(tuned,rate)"]},
        )

    # PC4 tolerates a significant excess below the SESOI but flags one credibly above it.
    gate_small = evaluate_pc_checks(
        e1_pass, _pc4_ds(0.03), e2_pass, grid_cfg=conf_cfg, obs_cfg=obs_cfg
    )
    assert gate_small["pc4"]["passed"] is True
    gate_bug = evaluate_pc_checks(
        e1_pass, _pc4_ds(0.08), e2_pass, grid_cfg=conf_cfg, obs_cfg=obs_cfg
    )
    assert gate_bug["pc4"]["passed"] is False
    assert gate_bug["all_passed"] is False


def test_realdata_config_hash_ignores_part_b_lock() -> None:
    rd_cfg = load_realdata_config(REPO_ROOT / "config" / "realdata.yaml")
    unlocked = dataclasses.replace(
        rd_cfg, splits=dataclasses.replace(rd_cfg.splits, part_b_locked=False)
    )
    assert unlocked.config_hash() == rd_cfg.config_hash()
    reseeded = dataclasses.replace(
        rd_cfg, analysis=dataclasses.replace(rd_cfg.analysis, seed=rd_cfg.analysis.seed + 1)
    )
    assert reseeded.config_hash() != rd_cfg.config_hash()


def test_frozen_prereg_configs_invariant() -> None:
    conf_cfg = load_grid_config(REPO_ROOT / "config" / "grids" / "confirmatory.yaml")
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    rd_cfg = load_realdata_config(REPO_ROOT / "config" / "realdata.yaml")

    assert conf_cfg.phase == "confirmatory"
    assert conf_cfg.status == "frozen"
    assert conf_cfg.seeds.eval_start >= 100_000
    assert conf_cfg.seeds.n_eval == 20
    assert conf_cfg.seeds.n_calibration == 20
    assert conf_cfg.seeds.n_train == 40
    assert conf_cfg.tau_s_s == (0.1, 0.3)
    assert conf_cfg.evaluation.sesoi_pd == 0.05
    assert conf_cfg.evaluation.alarm_mode == "exceedance"
    assert conf_cfg.evaluation.uea_power_threshold == 0.8
    assert conf_cfg.evaluation.unreadable_pd_threshold == 0.5

    assert obs_cfg.status == "frozen"
    assert len(obs_cfg.config_hash()) == 64

    assert rd_cfg.status == "frozen"
    assert rd_cfg.splits.part_b_locked is True
    assert rd_cfg.analysis.part_b_seed_phase == "confirmatory"
    assert rd_cfg.analysis.part_b_seed >= 100_000
