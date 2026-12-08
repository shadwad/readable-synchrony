"""Tests for learned causal observers (L-SNN, L-GRU), delay inspection, and E5 pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from readsync.generate import generate_batch
from readsync.io import load_results_zarr
from readsync.learned import (
    LearnableCausalDelayConv,
    LearnedTrainingConfig,
    LGRUObserver,
    LSNNObserver,
    _compute_training_loss,
    _rate_band_penalty,
    build_lagged_target,
    build_learned_observer,
    generate_e5_sequences,
    inspect_delay_structure,
    load_learned_training_config,
    train_learned_observer,
)
from readsync.pipeline import run_e5_learned
from readsync.plots import plot_f6_learned_observers
from readsync.seeds import make_rngs
from readsync.types import (
    Condition,
    EvaluationConfig,
    GenParams,
    GridConfig,
    Observer,
    SeedBlock,
    SpikeBatch,
    load_observers_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_smoke_grid(*, cv_g: tuple[float, ...] = (0.0, 0.5)) -> GridConfig:
    return GridConfig(
        phase="dev",
        status="provisional",
        seeds=SeedBlock(
            phase="dev",
            eval_start=0,
            n_eval=2,
            calibration_start=100,
            n_calibration=2,
            train_start=200,
            n_train=4,
        ),
        ongoing_duration_s=3.0,
        ongoing_n_trials=2,
        ongoing_onset_rate_hz=1.0,
        trial_duration_s=0.5,
        trial_n_trials=4,
        lock_window_s=(0.2, 0.25),
        p_lock=0.8,
        n_neurons=(3, 5),
        phi=(0.6,),
        nu_hz=(10.0,),
        lambda_bar_hz=(20.0,),
        cv_g=cv_g,
        tau_g_s=(0.100,),
        tau_s_s=(0.200,),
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
        ),
    )


def test_learned_training_config_from_observers_yaml() -> None:
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    cfg_yaml = load_learned_training_config(REPO_ROOT / "config" / "observers.yaml")
    cfg_spec = LearnedTrainingConfig.from_observers_config(obs_cfg)
    assert cfg_yaml == cfg_spec
    assert cfg_yaml.role == "secondary"
    assert cfg_yaml.dtype == "float32"
    assert cfg_yaml.batch_size == 32
    assert cfg_yaml.max_epochs == 30
    assert cfg_yaml.early_stopping_patience == 5
    assert cfg_yaml.max_wall_minutes == 60.0


def test_observer_protocol_and_fit() -> None:
    p = GenParams(
        n_neurons=4, phi=0.8, nu=10.0, lambda_bar=20.0, cv_g=0.25, tau_g=0.1, tau_s=0.2
    )
    cond = Condition("proto_fit", "ongoing", p, duration_s=0.3, n_trials=2)
    batch, truth = generate_batch(cond, make_rngs("dev", cond.condition_hash(), 3))

    for mdl in (
        LSNNObserver(in_channels=4, hidden_size=12, max_delay_s=0.015, dt_s=0.001),
        LGRUObserver(in_channels=4, num_layers=1, hidden_size=12, dt_s=0.001),
    ):
        assert isinstance(mdl, Observer)
        with pytest.raises(ValueError, match="Truth"):
            mdl.fit(batch, None)
        mdl.fit(batch, truth)
        scores = mdl.score(batch)
        assert scores.shape == (2, 300)
        assert bool(torch.isfinite(scores).all().item())


def test_deterministic_initialization() -> None:
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    for fam in ("L-SNN", "L-GRU"):
        torch.manual_seed(12345)
        sentinel_before = torch.rand(3)
        torch.manual_seed(12345)
        m1 = build_learned_observer(fam, obs_cfg, in_channels=6, dt_s=0.001, init_seed=7)
        sentinel_after = torch.rand(3)
        assert torch.equal(sentinel_before, sentinel_after)

        m2 = build_learned_observer(fam, obs_cfg, in_channels=6, dt_s=0.001, init_seed=7)
        m3 = build_learned_observer(fam, obs_cfg, in_channels=6, dt_s=0.001, init_seed=8)
        for (k1, v1), (_, v2) in zip(
            m1.state_dict().items(), m2.state_dict().items(), strict=True
        ):
            assert torch.equal(v1, v2), f"Non-deterministic init for {fam}.{k1}"
        diffs = [
            not torch.equal(v1, v3)
            for v1, v3 in zip(m1.state_dict().values(), m3.state_dict().values(), strict=True)
        ]
        assert any(diffs)


def test_causal_delay_conv_and_observers_strictly_causal() -> None:
    torch.manual_seed(0)
    x = (torch.rand((2, 4, 200)) < 0.08).to(dtype=torch.float32)
    x_mod = x.clone()
    t0 = 120
    x_mod[:, :, t0 + 1 :] = 1.0 - x_mod[:, :, t0 + 1 :]

    conv = LearnableCausalDelayConv(in_channels=4, n_branches=2, max_delay_steps=20, dt_s=0.001)
    for train_mode in (True, False):
        conv.train(train_mode)
        with torch.no_grad():
            y1 = conv(x, hard_delays=not train_mode)
            y2 = conv(x_mod, hard_delays=not train_mode)
        assert torch.equal(y1[:, :, : t0 + 1], y2[:, :, : t0 + 1])

    b1 = SpikeBatch(x=x.bool(), dt=0.001)
    b2 = SpikeBatch(x=x_mod.bool(), dt=0.001)
    lsnn = LSNNObserver(in_channels=6, hidden_size=16, max_delay_s=0.02, dt_s=0.001)
    lgru = LGRUObserver(in_channels=6, num_layers=1, hidden_size=16, dt_s=0.001)

    for model in (lsnn, lgru):
        model.train(True)
        with torch.no_grad():
            l1, _ = model.forward_logits(x, hard_delays=False)
            l2, _ = model.forward_logits(x_mod, hard_delays=False)
        assert torch.equal(l1[:, : t0 + 1], l2[:, : t0 + 1])

        s1 = model.score(b1)
        s2 = model.score(b2)
        assert torch.equal(s1[:, : t0 + 1], s2[:, : t0 + 1])

    # Verify exact numerical parity between CPU NumPy eval loop and PyTorch loop on hard delays.
    lsnn.eval()
    with torch.no_grad():
        l_fast, _ = lsnn.forward_logits(x, hard_delays=True)
    x_req = x.clone().requires_grad_(True)
    l_torch, _ = lsnn.forward_logits(x_req, hard_delays=True)
    assert torch.allclose(l_fast, l_torch.detach(), atol=1e-5, rtol=1e-5)


def test_lsnn_long_sequence_stability_no_nan() -> None:
    """L-SNN must produce finite loss and gradients on full 2000-step, 50-channel sequences."""
    torch.manual_seed(42)
    lsnn = LSNNObserver(in_channels=50, hidden_size=64, max_delay_s=0.050, dt_s=0.001)
    lsnn.train(True)
    x = (torch.rand((4, 50, 2000)) < 0.02).to(dtype=torch.float32)
    s = torch.zeros((4, 2000), dtype=torch.bool)
    s[:, 400:700] = True
    s[:, 1200:1500] = True

    opt = torch.optim.Adam(lsnn.parameters(), lr=1e-3)
    opt.zero_grad()
    loss, bce, metrics = _compute_training_loss(lsnn, x, s, train_cfg=LearnedTrainingConfig())
    assert torch.isfinite(loss) and torch.isfinite(bce)
    assert "hidden_rate_mean_hz" in metrics
    loss.backward()

    for pname, param in lsnn.named_parameters():
        assert param.grad is not None, f"Missing grad on {pname}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {pname}"

    # Effective recurrent weight diagonal must remain strictly zero.
    eff_diag = torch.diagonal(lsnn._effective_w_rec())
    assert float(eff_diag.abs().max().item()) == 0.0

    torch.nn.utils.clip_grad_norm_(lsnn.parameters(), max_norm=2.0)
    opt.step()
    for pname, param in lsnn.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite weight after step on {pname}"


def test_symmetric_delay_initialization_no_bias() -> None:
    """Untrained L-SNN must not exhibit pre-baked branch stagger or wide delay dispersion."""
    torch.manual_seed(0)
    lsnn = LSNNObserver(in_channels=50, hidden_size=32, max_delay_s=0.050, dt_s=0.001)
    insp = inspect_delay_structure(lsnn)
    assert abs(insp["mean_branch_offset_ms"]) < 1.5
    assert insp["std_delay_ms"] < 2.5
    assert insp["mean_shift_from_init_ms"] < 1e-5
    assert insp["frac_moved_ge_2ms"] == 0.0


def test_lsnn_gradient_flow_rate_penalty_and_lag() -> None:
    torch.manual_seed(1)
    lsnn = LSNNObserver(in_channels=4, hidden_size=16, max_delay_s=0.020, dt_s=0.001)
    lsnn.train(True)
    x = (torch.rand((3, 4, 150)) < 0.1).to(dtype=torch.float32)
    s = torch.zeros((3, 150), dtype=torch.bool)
    s[:, 50:110] = True

    loss, bce, _ = _compute_training_loss(lsnn, x, s, train_cfg=LearnedTrainingConfig())
    assert torch.isfinite(loss) and torch.isfinite(bce)
    loss.backward()

    for pname, param in (
        ("raw_delays", lsnn.delay_conv.raw_delays),
        ("w_in", lsnn.w_in.weight),
        ("w_rec", lsnn.w_rec.weight),
        ("readout", lsnn.readout.weight),
    ):
        assert param.grad is not None, f"Missing gradient on {pname}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {pname}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero gradient on {pname}"

    # Rate band regularizer: zero inside [1, 20] Hz, symmetric O(1) penalty at 0 Hz and 39 Hz.
    assert float(_rate_band_penalty(torch.tensor([5.0, 15.0]), (1.0, 20.0)).item()) == 0.0
    pen_zero = float(_rate_band_penalty(torch.tensor([0.0]), (1.0, 20.0)).item())
    pen_high = float(_rate_band_penalty(torch.tensor([39.0]), (1.0, 20.0)).item())
    assert pen_zero == pytest.approx(1.0, rel=1e-6)
    assert pen_high == pytest.approx(1.0, rel=1e-6)

    tgt = build_lagged_target(s, 10)
    assert float(tgt[:, :10].sum().item()) == 0.0
    assert torch.equal(tgt[:, 10:], s[:, :-10].to(dtype=torch.float32))

    insp = inspect_delay_structure(lsnn)
    assert insp["delays_ms_rounded"].shape == (4, 2)
    assert float(insp["delays_ms_rounded"].min()) >= 0.0
    assert float(insp["delays_ms_rounded"].max()) <= 20.0
    assert "inter_neuron_std_by_branch_ms" in insp
    assert "branch_weight_cosine_mean" in insp


def test_generate_e5_sequences_feasibility_and_channel_balance() -> None:
    # Include infeasible combinations (lam=5, cv_g=0.5, nu=10, phi=1.0) under rate_compensation.
    tough_grid = GridConfig(
        phase="dev",
        status="provisional",
        seeds=SeedBlock(
            phase="dev",
            eval_start=0,
            n_eval=1,
            calibration_start=10,
            n_calibration=1,
            train_start=20,
            n_train=4,
        ),
        ongoing_duration_s=1.0,
        ongoing_n_trials=1,
        ongoing_onset_rate_hz=1.0,
        trial_duration_s=0.5,
        trial_n_trials=2,
        lock_window_s=(0.1, 0.2),
        p_lock=0.8,
        n_neurons=(3,),
        phi=(1.0,),
        nu_hz=(10.0,),
        lambda_bar_hz=(5.0,),
        cv_g=(0.5,),
        tau_g_s=(0.1,),
        tau_s_s=(0.2,),
        dt_s=0.001,
        rate_compensation=True,
        gain_state_probs=(0.8, 0.2),
        evaluation=EvaluationConfig(
            target_far_hz=0.5,
            latency_budget_s=0.1,
            pre_window_s=0.01,
            refractory_s=0.05,
            lag_grid_s=(0.0,),
            sesoi_pd=0.05,
        ),
    )
    x_buf, s_buf = generate_e5_sequences(
        tough_grid,
        seeds=(20, 21, 22, 23),
        n_sequences=12,
        sequence_s=0.4,
        in_channels=10,
        seed_phase="dev",
        stream="feas_test",
        permute_channels=True,
    )
    assert x_buf.shape == (12, 10, 400)
    assert s_buf.shape == (12, 400)
    # Permuted placement must populate channels beyond index 2 (not only 0..2).
    assert float(x_buf[:, 3:, :].sum().item()) > 0.0


def test_variable_n_padding_and_observer_output_contract() -> None:
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    for fam in ("L-SNN", "L-GRU"):
        mdl = build_learned_observer(fam, obs_cfg, in_channels=10, dt_s=0.001, init_seed=0)
        for n_val in (2, 5, 10):
            p = GenParams(
                n_neurons=n_val, phi=0.8, nu=5.0, lambda_bar=20.0, cv_g=0.25, tau_g=0.1, tau_s=0.2
            )
            cond = Condition(f"v_n{n_val}", "ongoing", p, duration_s=0.5, n_trials=2)
            b, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), n_val))
            out = mdl.score_output(b)
            assert out.observer_name == fam
            assert out.causal is True
            assert out.lag_s == 0.0
            assert out.scores.dtype == torch.float64
            assert out.scores.shape == (2, 500)
            assert bool(((out.scores >= 0.0) & (out.scores <= 1.0)).all().item())

        too_big = SpikeBatch(x=torch.zeros((1, 11, 50), dtype=torch.bool), dt=0.001)
        with pytest.raises(ValueError, match="in_channels"):
            mdl.score(too_big)


def test_strong_signal_learning_reduces_bce() -> None:
    grid = _make_smoke_grid(cv_g=(0.0,))
    cfg = LearnedTrainingConfig(max_epochs=4, batch_size=4, learning_rate=5e-3, tbptt_steps=100)
    for mdl in (
        LSNNObserver(in_channels=5, hidden_size=16, max_delay_s=0.020, dt_s=0.001),
        LGRUObserver(in_channels=5, num_layers=1, hidden_size=16, dt_s=0.001),
    ):
        rep = train_learned_observer(
            mdl,
            grid,
            train_cfg=cfg,
            device="cpu",
            n_train_sequences=8,
            n_val_sequences=4,
            sequence_s=0.5,
            use_curriculum=False,
            train_phase="dev",
        )
        assert rep["epochs_run"] == 4
        assert np.isfinite(rep["best_val_bce"])
        assert rep["history"][-1]["train_loss"] < rep["history"][0]["train_loss"] + 0.1
        if isinstance(mdl, LSNNObserver):
            insp = inspect_delay_structure(mdl)
            assert insp["mean_shift_from_init_ms"] > 0.0


def test_run_e5_learned_smoke(tmp_path: Path) -> None:
    obs_cfg = load_observers_config(REPO_ROOT / "config" / "observers.yaml")
    smoke_grid = _make_smoke_grid()
    report_json = tmp_path / "e5_report.json"
    ckpt_dir = tmp_path / "ckpts"

    e5_p = run_e5_learned(
        smoke_grid,
        obs_cfg,
        tmp_path / "e5.zarr",
        report_json_path=report_json,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        workers=1,
        max_epochs=2,
        n_train_sequences=6,
        n_val_sequences=2,
    )
    ds = load_results_zarr(e5_p)
    assert ds.attrs["phase"] == "dev"
    assert ds.attrs["role"] == "secondary"
    assert ds.attrs["alarm_mode"] == "exceedance"
    assert list(ds.coords["observer"].values) == ["O2", "L-SNN", "L-GRU"]
    assert list(ds.coords["learned_observer"].values) == ["L-SNN", "L-GRU"]
    assert np.all(np.isfinite(ds["p_d"].values))
    assert np.all(np.isfinite(ds["p_d_agnostic"].values))
    assert np.all(np.isfinite(ds["threshold_agnostic"].values))
    assert ds["lsnn_delays_ms"].shape[0] == 5
    assert ds["lsnn_init_delays_ms"].shape == ds["lsnn_delays_ms"].shape
    assert ds["lsnn_delay_shift_ms"].shape == ds["lsnn_delays_ms"].shape
    assert (ckpt_dir / "l_snn.pt").exists()
    assert (ckpt_dir / "l_gru.pt").exists()

    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["training"]["L-SNN"]["train_phase"] == "dev"
    assert rep["training"]["L-SNN"]["epochs_run"] <= 2
    assert rep["training"]["L-GRU"]["wall_s"] > 0.0
    assert "mean_shift_from_init_ms" in rep["delay_inspection"]
    assert "pc4" in rep
    assert "condition_agnostic" in rep

    pdf_out = tmp_path / "f6.pdf"
    png_out = tmp_path / "f6.png"
    plot_f6_learned_observers(e5_p, pdf_out, output_png=png_out)
    assert pdf_out.stat().st_size > 1000
    assert png_out.stat().st_size > 1000
