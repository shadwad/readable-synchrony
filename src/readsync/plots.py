"""Reproducible theory-vs-simulation verification figures for `readsync`."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch

from readsync.generate import generate_batch, generate_from_params
from readsync.hmm import O2Observer
from readsync.io import load_results_zarr
from readsync.metrics import bootstrap_ci, calibrate_threshold, evaluate_scores
from readsync.oracle import (
    count_batch_pairwise_coincidences,
    count_binned_coincidences,
)
from readsync.seeds import make_rngs
from readsync.theory import (
    delay_line_jitter_contamination,
    delay_line_operating_window,
    delay_line_pair_null_rate_hz,
    delay_line_stagger_moment,
    episode_pairwise_bin_rate_hz,
    episode_readability_pd,
    gain_moment,
    readability_boundary_n_star,
    uea_trial_by_trial_inflation_pair,
)
from readsync.types import Condition, GenParams

matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def _boot_mean_err95(values: np.ndarray, *, seed: int = 0) -> tuple[float, float, float]:
    """Return ``(mean, lower_err, upper_err)`` via 95% percentile bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan")
    if finite.size == 1 or float(np.std(finite)) == 0.0:
        val = float(finite[0])
        return val, 0.0, 0.0
    ci = bootstrap_ci(finite, confidence=0.95, n_resamples=2000, rng=np.random.default_rng(seed))
    return ci.estimate, max(0.0, ci.estimate - ci.ci_low), max(0.0, ci.ci_high - ci.estimate)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, output_pdf: Path, output_png: Path | None) -> None:
    fig.tight_layout(w_pad=2.0)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_t1_verification(
    output_pdf: Path,
    *,
    output_png: Path | None = None,
    n_seeds: int = 20,
    seed_start: int = 0,
) -> None:
    """Generate the T1 verification figure comparing theory and simulation."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=200)
    palette = ["#1f77b4", "#d95f02", "#2ca02c"]

    # Panel A: N-way chance-coincidence inflation I_N = E[g^N] vs CV_g
    ax = axes[0]
    cv_curve = np.linspace(0.0, 0.9, 100)
    cv_sim = np.array([0.0, 0.25, 0.5, 0.75, 0.9])
    panel_a_specs = [
        (2, 25.0, 0.001, 20.0),
        (3, 40.0, 0.002, 20.0),
        (4, 40.0, 0.003, 25.0),
    ]

    for idx, (n_neurons, lam_hz, dt_s, dur_s) in enumerate(panel_a_specs):
        color = palette[idx]
        theory_vals = [
            gain_moment(
                GenParams(
                    n_neurons=n_neurons,
                    phi=1.0,
                    nu=0.0,
                    lambda_bar=lam_hz,
                    cv_g=float(cv),
                    tau_g=0.05,
                    tau_s=0.3,
                    dt=dt_s,
                ),
                n_neurons,
            )
            for cv in cv_curve
        ]
        ax.plot(cv_curve, theory_vals, color=color, lw=1.8, label=f"$N={n_neurons}$ (T1)")

        sim_means: list[float] = []
        sim_lo: list[float] = []
        sim_hi: list[float] = []
        base_rate_per_bin = (lam_hz * dt_s) ** n_neurons
        for cv in cv_sim:
            p = GenParams(
                n_neurons=n_neurons,
                phi=1.0,
                nu=0.0,
                lambda_bar=lam_hz,
                cv_g=float(cv),
                tau_g=0.05,
                tau_s=0.3,
                dt=dt_s,
            )
            cond = Condition(
                name=f"fig_t1_a_n{n_neurons}_cv{cv}",
                regime="ongoing",
                gen_params=p,
                duration_s=dur_s,
                n_trials=10,
                onset_rate_hz=0.0,
            )
            ratios = []
            for rep in range(seed_start, seed_start + n_seeds):
                batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), rep))
                coinc = float(count_binned_coincidences(batch).sum().item())
                expected_const = cond.n_trials * cond.n_steps * base_rate_per_bin
                ratios.append(coinc / expected_const)
            m, lo_e, hi_e = _boot_mean_err95(np.asarray(ratios), seed=100 + idx)
            sim_means.append(m)
            sim_lo.append(lo_e)
            sim_hi.append(hi_e)

        ax.errorbar(
            cv_sim,
            sim_means,
            yerr=[sim_lo, sim_hi],
            fmt="o",
            ms=4.5,
            capsize=2.5,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )

    ax.set_yscale("log")
    ax.set_xlabel(r"Gain coefficient of variation ($\mathrm{CV}_g$)")
    ax.set_ylabel(r"Chance-coincidence inflation $I_N = \mathbb{E}[g^N]$")
    ax.set_title("A. Co-modulation inflation ($N$-way)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="upper left")
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    # Panel B: Trial-by-trial UEA residual inflation vs tau_g (N=2)
    ax = axes[1]
    window_s = 0.1
    tau_curve_ms = np.geomspace(10.0, 1200.0, 120)
    tau_sim_ms = np.array([15.0, 30.0, 60.0, 100.0, 200.0, 500.0, 1000.0])

    theory_tbt = [
        uea_trial_by_trial_inflation_pair(
            GenParams(
                n_neurons=2,
                phi=1.0,
                nu=0.0,
                lambda_bar=35.0,
                cv_g=0.5,
                tau_g=float(tau_ms) / 1000.0,
                tau_s=0.3,
                dt=0.001,
            ),
            window_s=window_s,
        )
        for tau_ms in tau_curve_ms
    ]
    ax.plot(
        tau_curve_ms, theory_tbt, color="#1f77b4", lw=2.0, label="T1 prediction (trial-by-trial)"
    )
    ax.axhline(
        1.25, color="#555555", ls="--", lw=1.1, label=r"Trial-avg limit ($1 + \mathrm{CV}_g^2$)"
    )
    ax.axhline(1.0, color="#999999", ls=":", lw=1.1, label="Unbiased (1.0)")
    ax.axvline(
        window_s * 1000.0, color="#d95f02", ls="-.", lw=1.0, alpha=0.85, label=r"$T_w = 100$ ms"
    )

    sim_tbt_means: list[float] = []
    sim_tbt_lo: list[float] = []
    sim_tbt_hi: list[float] = []
    for k_idx, tau_ms in enumerate(tau_sim_ms):
        p = GenParams(
            n_neurons=2,
            phi=1.0,
            nu=0.0,
            lambda_bar=35.0,
            cv_g=0.5,
            tau_g=float(tau_ms) / 1000.0,
            tau_s=0.3,
            dt=0.001,
        )
        cond = Condition(
            name=f"fig_t1_b_tau{int(tau_ms)}",
            regime="ongoing",
            gen_params=p,
            duration_s=10.0,
            n_trials=20,
            onset_rate_hz=0.0,
        )
        ratios = []
        win_bins = round(window_s / p.dt)
        for rep in range(seed_start, seed_start + n_seeds):
            batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), rep))
            n_win = batch.n_steps // win_bins
            x_np = batch.x.numpy()[:, :, : n_win * win_bins].reshape(
                cond.n_trials, 2, n_win, win_bins
            )
            n_emp = (x_np[:, 0] & x_np[:, 1]).sum()
            n_exp_tbt = (x_np[:, 0].sum(axis=2) * x_np[:, 1].sum(axis=2) / win_bins).sum()
            ratios.append(float(n_emp / n_exp_tbt))
        m, lo_e, hi_e = _boot_mean_err95(np.asarray(ratios), seed=200 + k_idx)
        sim_tbt_means.append(m)
        sim_tbt_lo.append(lo_e)
        sim_tbt_hi.append(hi_e)

    ax.errorbar(
        tau_sim_ms,
        sim_tbt_means,
        yerr=[sim_tbt_lo, sim_tbt_hi],
        fmt="o",
        ms=4.5,
        capsize=2.5,
        color="#1f77b4",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Simulation (95% boot CI)",
    )
    ax.set_xscale("log")
    ax.set_xlim(8.5, 1600.0)
    ax.set_ylim(0.96, 1.29)
    ax.set_xlabel(r"Gain correlation timescale $\tau_g$ (ms)")
    ax.set_ylabel(
        r"Residual inflation $\mathbb{E}[n_{\mathrm{emp}}] / "
        r"\mathbb{E}[n_{\mathrm{exp}}^{\mathrm{tbt}}]$"
    )
    ax.set_title(r"B. Fast co-modulation ($N=2$, $\mathrm{CV}_g=0.5$)")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#dddddd",
        loc="upper right",
        bbox_to_anchor=(0.99, 0.87),
        fontsize=7.3,
    )
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    # Panel C: Rate-compensated episode coincidence rate & marginal rate
    ax = axes[2]
    nu_vals = np.array([0.0, 2.0, 5.0, 8.0, 10.0])
    nu_curve = np.linspace(0.0, 10.0, 50)
    phi_c = 0.6
    lam_c = 20.0
    n_c = 4

    theory_pair_s1 = [
        episode_pairwise_bin_rate_hz(
            GenParams(
                n_neurons=n_c,
                phi=phi_c,
                nu=float(nu),
                lambda_bar=lam_c,
                cv_g=0.5,
                tau_g=0.1,
                tau_s=0.3,
                dt=0.001,
                rate_compensation=True,
            )
        )
        for nu in nu_curve
    ]
    ax.plot(nu_curve, theory_pair_s1, color="#2ca02c", lw=2.0, label="Episode coinc. rate (T1)")

    sim_pair_means: list[float] = []
    sim_pair_lo: list[float] = []
    sim_pair_hi: list[float] = []
    sim_rate_s1_means: list[float] = []
    sim_rate_s1_lo: list[float] = []
    sim_rate_s1_hi: list[float] = []
    for k_idx, nu in enumerate(nu_vals):
        p = GenParams(
            n_neurons=n_c,
            phi=phi_c,
            nu=float(nu),
            lambda_bar=lam_c,
            cv_g=0.5,
            tau_g=0.1,
            tau_s=0.3,
            dt=0.001,
            rate_compensation=True,
        )
        cond = Condition(
            name=f"fig_t1_c_nu{nu}",
            regime="ongoing",
            gen_params=p,
            duration_s=10.0,
            n_trials=20,
            onset_rate_hz=2.0,
        )
        pair_rates = []
        s1_rates = []
        for rep in range(seed_start, seed_start + n_seeds):
            batch, truth = generate_batch(cond, make_rngs("dev", cond.condition_hash(), rep))
            s1 = truth.S
            n_s1 = int(s1.sum().item())
            k_s1 = batch.x.sum(dim=1, dtype=torch.int64)[s1]
            pair_hz = float(((k_s1 * (k_s1 - 1)) // 2).sum().item()) / (n_s1 * p.dt)
            rate_s1_hz = float(batch.x.permute(1, 0, 2)[:, s1].float().mean().item()) / p.dt
            pair_rates.append(pair_hz)
            s1_rates.append(rate_s1_hz)
        mp, lop, hip = _boot_mean_err95(np.asarray(pair_rates), seed=300 + k_idx)
        mr, lor, hir = _boot_mean_err95(np.asarray(s1_rates), seed=400 + k_idx)
        sim_pair_means.append(mp)
        sim_pair_lo.append(lop)
        sim_pair_hi.append(hip)
        sim_rate_s1_means.append(mr)
        sim_rate_s1_lo.append(lor)
        sim_rate_s1_hi.append(hir)

    ax.errorbar(
        nu_vals,
        sim_pair_means,
        yerr=[sim_pair_lo, sim_pair_hi],
        fmt="o",
        ms=4.5,
        capsize=2.5,
        color="#2ca02c",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Episode coinc. (sim.)",
    )
    ax.set_xlabel(r"Within-episode event rate $\nu$ (Hz)")
    ax.set_ylabel(r"Pairwise coincidence rate during $S_t=1$ (Hz)", color="#2ca02c")
    ax.tick_params(axis="y", labelcolor="#2ca02c")
    ax.set_ylim(0.0, 27.5)
    ax.set_title(r"C. Rate-compensated synchrony ($N=4$, $\phi=0.6$)")
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.axhline(lam_c, color="#7f7f7f", ls="--", lw=1.1, label=r"Nominal $\bar\lambda = 20$ Hz")
    ax2.errorbar(
        nu_vals,
        sim_rate_s1_means,
        yerr=[sim_rate_s1_lo, sim_rate_s1_hi],
        fmt="s",
        ms=4.0,
        capsize=2.5,
        color="#444444",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label=r"Firing rate in $S_t=1$",
    )
    ax2.set_ylabel(r"Mean single-neuron rate in $S_t=1$ (Hz)", color="#444444")
    ax2.tick_params(axis="y", labelcolor="#444444")
    ax2.set_ylim(14.0, 26.0)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#dddddd",
        loc="upper left",
        fontsize=7.2,
    )

    _save_fig(fig, output_pdf, output_png)


def plot_t2_verification(
    output_pdf: Path,
    *,
    output_png: Path | None = None,
    n_seeds: int = 12,
    seed_start: int = 0,
) -> None:
    """Generate the T2 delay-line null verification figure (bias, contamination, general N)."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=200)
    palette = ["#1f77b4", "#d95f02", "#2ca02c"]

    # Panel A: Pairwise null rate vs delay delta (T2 bias)
    ax = axes[0]
    window_s = 0.004
    tau_g = 0.05
    delta_curve_ms = np.arange(0.0, 151.0, 1.0, dtype=np.float64)
    delta_sim_ms = np.array([0.0, 10.0, 25.0, 50.0, 100.0, 140.0])

    for idx, cv_g in enumerate((0.0, 0.5, 0.8)):
        color = palette[idx]
        p = GenParams(
            n_neurons=2,
            phi=1.0,
            nu=0.0,
            lambda_bar=30.0,
            cv_g=cv_g,
            tau_g=tau_g,
            tau_s=0.3,
            dt=0.001,
        )
        curve = [
            delay_line_pair_null_rate_hz(p, window_s, float(d) / 1000.0, discrete_exact=True)
            for d in delta_curve_ms
        ]
        ax.plot(delta_curve_ms, curve, color=color, lw=1.8, label=rf"$\mathrm{{CV}}_g={cv_g:g}$")

        cond = Condition(
            name=f"fig_t2_a_cv{cv_g}",
            regime="ongoing",
            gen_params=p,
            duration_s=10.0,
            n_trials=15,
            onset_rate_hz=0.0,
        )
        per_delta: dict[float, list[float]] = {float(d): [] for d in delta_sim_ms}
        total_s = cond.n_trials * cond.duration_s
        for rep in range(seed_start, seed_start + n_seeds):
            batch, _ = generate_batch(cond, make_rngs("dev", cond.condition_hash(), rep))
            for d_ms in delta_sim_ms:
                d_s = float(d_ms) / 1000.0
                cnt = int(
                    count_batch_pairwise_coincidences(
                        batch, window_s, delays_s=[0.0, d_s]
                    ).sum().item()
                )
                per_delta[float(d_ms)].append(cnt / total_s)

        means, los, his = [], [], []
        for d_ms in delta_sim_ms:
            m, lo_e, hi_e = _boot_mean_err95(np.asarray(per_delta[float(d_ms)]), seed=10 + idx)
            means.append(m)
            los.append(lo_e)
            his.append(hi_e)
        ax.errorbar(
            delta_sim_ms,
            means,
            yerr=[los, his],
            fmt="o",
            ms=4.2,
            capsize=2.5,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )

    ax.axvline(tau_g * 1000.0, color="#666666", ls=":", lw=1.1, label=r"$\tau_g = 50$ ms")
    ax.set_xlabel(r"Null delay stagger $\delta$ (ms)")
    ax.set_ylabel("Pairwise null coincidence rate (Hz)")
    ax.set_title("A. Co-modulation decay in delay-line null")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="upper right"
    )
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    # Panel B: Jitter contamination fraction & operating window
    ax = axes[1]
    d_grid_ms = np.linspace(0.0, 25.0, 150)
    d_sim_ms = np.array([0.0, 2.0, 5.0, 8.0, 12.0, 18.0])
    w_c = 0.004
    dt_b = 0.0005
    w_eff = (2 * int(np.floor(0.5 * w_c / dt_b + 1e-9)) + 1) * dt_b

    for idx, sigma_ms in enumerate((1.0, 3.0)):
        color = palette[idx]
        sigma_s = sigma_ms / 1000.0
        curve = [
            delay_line_jitter_contamination(w_eff, float(d) / 1000.0, sigma_s) for d in d_grid_ms
        ]
        ax.plot(
            d_grid_ms, curve, color=color, lw=1.8, label=rf"$\sigma_j = {sigma_ms:g}$ ms (T2)"
        )

        # Simulate sparse jittered events across seeds
        p_sig = GenParams(
            n_neurons=2,
            phi=1.0,
            nu=2.0,
            lambda_bar=0.5,
            cv_g=0.0,
            tau_g=0.1,
            tau_s=10.0,
            dt=dt_b,
            rate_compensation=False,
        )
        p_null = GenParams(
            n_neurons=2,
            phi=1.0,
            nu=0.0,
            lambda_bar=0.5,
            cv_g=0.0,
            tau_g=0.1,
            tau_s=10.0,
            dt=dt_b,
            rate_compensation=False,
        )
        per_d: dict[float, list[float]] = {float(d): [] for d in d_sim_ms}
        for rep in range(seed_start, seed_start + n_seeds):
            rng = make_rngs("dev", f"fig_t2_b_s{sigma_ms}", rep).numpy_rng
            bs, ts = generate_from_params(
                p_sig,
                n_trials=20,
                n_steps=10_000,
                rng=rng,
                p_s0=1.0,
                a_t=1.0,
                jitter_sigma_s=sigma_s,
            )
            bn, _ = generate_from_params(
                p_null, n_trials=20, n_steps=10_000, rng=rng, p_s0=1.0, a_t=1.0
            )
            n_ev = max(1, int(ts.event_mask.sum().item()))
            for d_ms in d_sim_ms:
                d_s = float(d_ms) / 1000.0
                excess = int(
                    count_batch_pairwise_coincidences(bs, w_c, delays_s=[0.0, d_s]).sum().item()
                ) - int(
                    count_batch_pairwise_coincidences(bn, w_c, delays_s=[0.0, d_s]).sum().item()
                )
                per_d[float(d_ms)].append(excess / n_ev)
        means, los, his = [], [], []
        for d_ms in d_sim_ms:
            m, lo_e, hi_e = _boot_mean_err95(np.asarray(per_d[float(d_ms)]), seed=50 + idx)
            means.append(m)
            los.append(lo_e)
            his.append(hi_e)
        ax.errorbar(
            d_sim_ms,
            means,
            yerr=[los, his],
            fmt="o",
            ms=4.2,
            capsize=2.5,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )

    p_ref = GenParams(
        n_neurons=2, phi=1.0, nu=0.0, lambda_bar=20.0, cv_g=0.5, tau_g=0.1, tau_s=0.3, dt=0.001
    )
    d_min_3ms, _ = delay_line_operating_window(p_ref, w_c, 0.003)
    ax.axvspan(d_min_3ms * 1000.0, 25.0, color="#2ca02c", alpha=0.10, label="Clean window (3 ms)")
    ax.set_xlabel(r"Null delay stagger $\delta$ (ms)")
    ax.set_ylabel("Contamination fraction $c(\\delta)$")
    ax.set_title("B. Jitter contamination and operating window")
    ax.set_ylim(-0.04, 1.08)
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="upper right"
    )
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    # Panel C: General-N staggered gain moment (N=3) vs delay step
    ax = axes[2]
    p3 = GenParams(
        n_neurons=3,
        phi=1.0,
        nu=0.0,
        lambda_bar=45.0,
        cv_g=0.6,
        tau_g=0.03,
        tau_s=0.3,
        dt=0.001,
    )
    step_curve_ms = np.linspace(0.0, 60.0, 61)
    step_sim_ms = np.array([0.0, 5.0, 15.0, 30.0, 50.0])
    moment_curve = [
        delay_line_stagger_moment(p3, [0.0, float(s) / 1000.0, 2.0 * float(s) / 1000.0])
        for s in step_curve_ms
    ]
    ax.plot(step_curve_ms, moment_curve, color="#2ca02c", lw=2.0, label="T2 matrix moment ($N=3$)")
    ax.axhline(1.0, color="#888888", ls=":", lw=1.1, label="Independent limit (1.0)")

    cond3 = Condition(
        name="fig_t2_c_n3",
        regime="ongoing",
        gen_params=p3,
        duration_s=12.0,
        n_trials=15,
        onset_rate_hz=0.0,
    )
    prod_p = float(np.prod([r * p3.dt for r in p3.lambda_bar_tuple]))
    per_s: dict[float, list[float]] = {float(s): [] for s in step_sim_ms}
    for rep in range(seed_start, seed_start + n_seeds):
        b3, _ = generate_batch(cond3, make_rngs("dev", cond3.condition_hash(), rep))
        x_np = b3.x.numpy()
        for s_ms in step_sim_ms:
            ds = round(float(s_ms) / 1000.0 / p3.dt)
            max_d = 2 * ds
            aligned = (
                x_np[:, 0, max_d : b3.n_steps]
                & x_np[:, 1, max_d - ds : b3.n_steps - ds]
                & x_np[:, 2, 0 : b3.n_steps - max_d]
            )
            emp_moment = float(aligned.mean()) / prod_p
            per_s[float(s_ms)].append(emp_moment)
    means, los, his = [], [], []
    for s_ms in step_sim_ms:
        m, lo_e, hi_e = _boot_mean_err95(np.asarray(per_s[float(s_ms)]), seed=90)
        means.append(m)
        los.append(lo_e)
        his.append(hi_e)
    ax.errorbar(
        step_sim_ms,
        means,
        yerr=[los, his],
        fmt="o",
        ms=4.5,
        capsize=2.5,
        color="#2ca02c",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Simulation (95% boot CI)",
    )
    ax.set_xlabel(r"Per-neuron delay step $\delta$ (ms)")
    ax.set_ylabel(r"Staggered moment $\mathbb{E}[g_t g_{t-\delta} g_{t-2\delta}]$")
    ax.set_title(r"C. General-$N$ stagger moment ($N=3$, $\tau_g=30$ ms)")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="upper right"
    )
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    _save_fig(fig, output_pdf, output_png)


def plot_t7_verification(
    output_pdf: Path,
    *,
    output_png: Path | None = None,
    n_seeds: int = 8,
    seed_start: int = 0,
) -> None:
    """Generate the T7 readability-boundary verification figure against empirical O2 P_D."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=200)
    palette = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd"]

    # Panel A: Single-event readability boundary N*(phi, lambda, cv_g)
    ax = axes[0]
    phi_vals = np.linspace(0.25, 1.0, 31)
    specs = [
        (5.0, 0.0, r"$\bar\lambda=5$ Hz, $\mathrm{CV}_g=0$"),
        (20.0, 0.0, r"$\bar\lambda=20$ Hz, $\mathrm{CV}_g=0$"),
        (20.0, 0.5, r"$\bar\lambda=20$ Hz, $\mathrm{CV}_g=0.5$"),
        (20.0, 0.8, r"$\bar\lambda=20$ Hz, $\mathrm{CV}_g=0.8$"),
    ]
    for idx, (lam, cv_g, label) in enumerate(specs):
        n_stars = [
            readability_boundary_n_star(
                float(phi), lam, 0.001, 0.1, min_pd=0.5, cv_g=cv_g, max_n=80
            )
            for phi in phi_vals
        ]
        xs = [float(p) for p, ns in zip(phi_vals, n_stars, strict=True) if ns is not None]
        ys = [float(ns) for ns in n_stars if ns is not None]
        ax.plot(xs, ys, color=palette[idx], lw=1.9, label=label)

    ax.set_yscale("log")
    ax.set_xlabel(r"Event participation probability $\phi$")
    ax.set_ylabel(r"Minimum readable assembly size $N^{\ast}$")
    ax.set_title(r"A. T7 single-event boundary ($f^{\ast}=0.1\;\mathrm{s}^{-1}$)")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="upper right"
    )
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    # Panel B: Closed-form T7 episode P_D^(ep)(N) vs empirical single-trial O2 P_D
    ax = axes[1]
    n_grid = [2, 3, 5, 8, 12, 18]
    n_dense = list(range(2, 21))
    for idx, (phi_val, color) in enumerate([(0.6, "#1f77b4"), (1.0, "#d95f02")]):
        theory_ep = [
            episode_readability_pd(
                GenParams(
                    n_neurons=n,
                    phi=phi_val,
                    nu=10.0,
                    lambda_bar=20.0,
                    cv_g=0.5,
                    tau_g=0.1,
                    tau_s=0.3,
                    dt=0.001,
                ),
                target_far_hz=0.1,
                latency_budget_s=0.100,
            )
            for n in n_dense
        ]
        ax.plot(
            n_dense, theory_ep, color=color, lw=1.9, label=rf"T7 single-event ($\phi={phi_val:g}$)"
        )

        means, los, his = [], [], []
        for n in n_grid:
            p = GenParams(
                n_neurons=n,
                phi=phi_val,
                nu=10.0,
                lambda_bar=20.0,
                cv_g=0.5,
                tau_g=0.1,
                tau_s=0.3,
                dt=0.001,
            )
            cond = Condition(
                name=f"fig_t7_b_n{n}_phi{phi_val}",
                regime="ongoing",
                gen_params=p,
                duration_s=20.0,
                n_trials=3,
                onset_rate_hz=0.5,
            )
            o2 = O2Observer.from_condition(cond)
            cal_items = []
            for c_seed in range(1000, 1004):
                cb, ct = generate_batch(
                    cond, make_rngs("dev", cond.condition_hash(), c_seed, stream="calibration")
                )
                cal_items.append((o2.score(cb), ct))
            cal = calibrate_threshold(cal_items, dt=p.dt, target_far_hz=0.1, refractory_s=0.050)

            pds = []
            for rep in range(seed_start, seed_start + n_seeds):
                eb, et = generate_batch(
                    cond, make_rngs("dev", cond.condition_hash(), rep, stream="eval")
                )
                m = evaluate_scores(
                    o2.score(eb),
                    et,
                    cal.threshold,
                    dt=p.dt,
                    refractory_s=0.050,
                    latency_budget_s=0.100,
                    include_initial_episode=False,
                )
                pds.append(m.p_d)
            m_pd, lo_e, hi_e = _boot_mean_err95(np.asarray(pds), seed=200 + idx * 20 + n)
            means.append(m_pd)
            los.append(lo_e)
            his.append(hi_e)

        ax.errorbar(
            n_grid,
            means,
            yerr=[los, his],
            fmt="o",
            ms=4.5,
            capsize=2.5,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=rf"Empirical O2 ($\phi={phi_val:g}$)",
        )

    ax.set_xlabel("Assembly size $N$")
    ax.set_ylabel(r"Single-trial detection probability $P_D$")
    ax.set_title(r"B. T7 single-event prediction vs. O2 ($\nu=10$ Hz, $\mathrm{CV}_g=0.5$)")
    ax.set_ylim(-0.02, 0.85)
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="lower right"
    )
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    _save_fig(fig, output_pdf, output_png)


def plot_realdata_parta_params(
    fit_zarr: Path,
    output_pdf: Path,
    *,
    output_png: Path | None = None,
) -> None:
    """Generate Part A realistic-region parameter and UEA characterization figure."""
    _apply_style()
    ds = load_results_zarr(fit_zarr, load_into_memory=True, validate_provenance=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=200)
    rand_mask = np.asarray(ds["fit_in_random_sample"].values, dtype=np.bool_)
    uea_mask = np.asarray(ds["fit_in_uea_top_subset"].values, dtype=np.bool_)

    # Panel A: Selected single-unit firing rates
    ax = axes[0, 0]
    rates = np.asarray(ds["unit_mean_rate_hz"].values, dtype=np.float64)
    ax.hist(rates, bins=16, color="#1f77b4", alpha=0.82, edgecolor="white", linewidth=0.7)
    med_r = float(np.median(rates))
    q25_r, q75_r = np.quantile(rates, [0.25, 0.75])
    ax.axvline(5.0, color="#555555", ls="--", lw=1.2, label="Selection floor (5 Hz)")
    ax.axvline(
        med_r,
        color="#d95f02",
        ls="-",
        lw=1.8,
        label=f"Median {med_r:.1f} Hz (IQR {q25_r:.1f}-{q75_r:.1f})",
    )
    ax.set_xlabel(r"Unit mean firing rate $\bar\lambda$ (Hz)")
    ax.set_ylabel("Count of selected SUAs")
    ax.set_title(f"A. Selected SUA firing rates ($N={rates.size}$ units)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    ax.grid(True, alpha=0.25, linestyle="--")

    # Panel B: Gain co-modulation (CV_g vs tau_g) on unbiased random pairs
    ax = axes[0, 1]
    cv_null = np.asarray(ds["hmm_null_cv_g"].values, dtype=np.float64)[rand_mask]
    tau_null = np.asarray(ds["hmm_null_tau_g_ms"].values, dtype=np.float64)[rand_mask]
    cv_full = np.asarray(ds["hmm_full_cv_g"].values, dtype=np.float64)[rand_mask]
    tau_full = np.asarray(ds["hmm_full_tau_g_ms"].values, dtype=np.float64)[rand_mask]

    tau_null_plot = np.clip(tau_null, 1.0, 5000.0)
    tau_full_plot = np.clip(tau_full, 1.0, 5000.0)
    ax.axvspan(
        20.0, 500.0, color="#e8f4e8", alpha=0.6, label=r"Core grid $\tau_g \in [20, 500]$ ms"
    )
    ax.scatter(
        tau_null_plot,
        cv_null,
        s=22,
        alpha=0.65,
        color="#1f77b4",
        edgecolors="white",
        linewidths=0.35,
        label=r"Null HMM ($S \equiv 0$)",
    )
    ax.scatter(
        tau_full_plot,
        cv_full,
        s=18,
        alpha=0.55,
        marker="^",
        color="#d95f02",
        edgecolors="white",
        linewidths=0.3,
        label=r"Full HMM ($\phi=1$)",
    )
    ident = cv_null >= 0.10
    if np.any(ident):
        med_cv = float(np.median(cv_null))
        med_tg = float(np.median(tau_null[ident]))
        ax.axhline(med_cv, color="#1f77b4", ls=":", lw=1.1)
        ax.axvline(med_tg, color="#1f77b4", ls=":", lw=1.1)
        ax.text(
            0.03,
            0.95,
            f"Null median $\\mathrm{{CV}}_g$={med_cv:.2f}\n"
            f"Median $\\tau_g$ ($\\mathrm{{CV}}_g\\geq 0.1$)={med_tg:.0f} ms",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "ec": "#ccc"},
        )
    ax.set_xscale("log")
    ax.set_xlabel(r"Estimated gain timescale $\tau_g$ (ms, log scale, clipped to $[1, 5000]$)")
    ax.set_ylabel(r"Estimated gain modulation $\mathrm{CV}_g$")
    ax.set_title(f"B. Pairwise gain co-modulation (random sample, $n={rand_mask.sum()}$)")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="center left"
    )
    ax.grid(True, which="major", alpha=0.25, linestyle="--")

    # Panel C: Pairwise UEA across all valid cross-electrode pair-strata
    ax = axes[1, 0]
    methods = [str(m) for m in ds.coords["uea_method"].values]
    bws = [float(b) for b in ds.coords["bin_width_ms"].values]
    labels = []
    fracs = []
    med_excess = []
    for m_idx, method in enumerate(methods):
        short_m = "TbT" if "trial_by_trial" in method else "TAvg"
        for b_idx, bw in enumerate(bws):
            sig = np.asarray(ds["uea_any_significant"].values[:, :, m_idx, b_idx], dtype=np.bool_)
            ex = np.asarray(ds["uea_mean_sig_excess_hz"].values[:, :, m_idx, b_idx], dtype=float)
            labels.append(f"{short_m}\n{bw:g} ms")
            fracs.append(100.0 * float(sig.mean()))
            clean_ex = ex[sig & np.isfinite(ex)]
            med_excess.append(float(np.median(clean_ex)) if clean_ex.size else 0.0)

    x_pos = np.arange(len(labels))
    width = 0.36
    bars1 = ax.bar(
        x_pos - width / 2,
        fracs,
        width=width,
        color="#1f77b4",
        alpha=0.85,
        label="Significant pair-strata (%)",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Pair-strata with $\\geq 1$ sig. window (%)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_ylim(0.0, max(10.0, max(fracs) * 1.32))
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    for b, val in zip(bars1, fracs, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#1f77b4",
        )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    bars2 = ax2.bar(
        x_pos + width / 2,
        med_excess,
        width=width,
        color="#d95f02",
        alpha=0.82,
        label="Median excess rate in sig. win (Hz)",
    )
    ax2.set_ylabel("Median excess coincidence rate in sig. windows (Hz)", color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    ax2.set_ylim(0.0, max(1.0, max(med_excess) * 1.42))
    for b, val in zip(bars2, med_excess, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 0.03 * max(1.0, max(med_excess)),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#d95f02",
        )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#dddddd",
        loc="upper left",
        fontsize=7.5,
    )
    n_pair_strata = int(ds.sizes["pair"]) * int(ds.sizes["stratum"])
    ax.set_title(f"C. UEA across all cross-electrode pair-strata ($n={n_pair_strata}$)")

    # Panel D: Full vs Null HMM log-likelihood improvement vs time-averaged excess rate
    ax = axes[1, 1]
    dll = np.asarray(ds["hmm_delta_ll"].values, dtype=np.float64)
    dbic = np.asarray(ds["hmm_delta_bic"].values, dtype=np.float64)
    daic = 2.0 * dll - 6.0
    tex = np.asarray(ds["hmm_full_time_avg_excess_hz"].values, dtype=np.float64)
    # Exact median BIC threshold implied by saved delta_bic = 2 * delta_ll - k * log(N_obs).
    bic_offsets = dll - 0.5 * dbic
    finite_bic = bic_offsets[np.isfinite(bic_offsets)]
    bic_thresh_ll = float(np.median(finite_bic)) if finite_bic.size else 15.0

    rand_only = rand_mask & ~uea_mask
    n_rand_pos = int((daic[rand_mask] > 0).sum())
    ax.scatter(
        tex[rand_only],
        dll[rand_only],
        s=24,
        alpha=0.7,
        color="#1f77b4",
        edgecolors="white",
        linewidths=0.35,
        label=f"Random pairs ($n={int(rand_mask.sum())}$, $\\Delta$AIC>0: {n_rand_pos})",
    )
    if np.any(uea_mask):
        n_uea_pos = int((daic[uea_mask] > 0).sum())
        ax.scatter(
            tex[uea_mask],
            dll[uea_mask],
            s=30,
            alpha=0.82,
            marker="s",
            color="#d95f02",
            edgecolors="white",
            linewidths=0.35,
            label=f"UEA-top pairs ($n={int(uea_mask.sum())}$, $\\Delta$AIC>0: {n_uea_pos})",
        )
    ax.axhline(
        3.0,
        color="#2ca02c",
        ls=":",
        lw=1.3,
        label=r"$\Delta\mathrm{AIC}=0$ ($\Delta\mathrm{LL}=3.0$)",
    )
    ax.axhline(
        bic_thresh_ll,
        color="#444444",
        ls="--",
        lw=1.2,
        label=rf"$\Delta\mathrm{{BIC}}=0$ ($\Delta\mathrm{{LL}}\approx {bic_thresh_ll:.1f}$)",
    )
    ax.set_xlabel(r"Time-averaged pairwise excess rate $P(S=1)\nu$ (Hz)")
    ax.set_ylabel(
        r"$\Delta \mathrm{LL} = \mathrm{LL}_{\mathrm{full}} - \mathrm{LL}_{\mathrm{null}}$"
    )
    ax.set_title("D. Evidence for excess synchrony over gain-only null HMM")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="upper left"
    )
    ax.grid(True, alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Real-data Part A calibration: {ds.attrs.get('dataset', '')} "
        f"({ds.attrs.get('session_id', '')})",
        fontsize=11,
        y=1.01,
    )
    _save_fig(fig, output_pdf, output_png)


def plot_realdata_parta_ppc(
    fit_zarr: Path,
    output_pdf: Path,
    *,
    output_png: Path | None = None,
) -> None:
    """Generate Part A posterior predictive check figure comparing real data vs HMM simulations."""
    _apply_style()
    ds = load_results_zarr(fit_zarr, load_into_memory=True, validate_provenance=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), dpi=200)
    rand_mask = np.asarray(ds["fit_in_random_sample"].values, dtype=np.bool_)
    uea_mask = np.asarray(ds["fit_in_uea_top_subset"].values, dtype=np.bool_)
    isi_x = np.asarray(ds.coords["isi_bin_ms"].values, dtype=np.float64)
    ccg_lags = np.asarray(ds.coords["ccg_lag_ms"].values, dtype=np.float64)

    # Panel A: Mean ISI distribution (1-60 ms) highlighting biological refractory period mismatch
    ax = axes[0, 0]
    win_isi = isi_x <= 60.0
    if isi_x.size >= 2:
        edges_est = np.concatenate(
            (
                [isi_x[0] - 0.5 * (isi_x[1] - isi_x[0])],
                0.5 * (isi_x[:-1] + isi_x[1:]),
                [isi_x[-1] + 0.5 * (isi_x[-1] - isi_x[-2])],
            )
        )
        all_widths = np.diff(edges_est)
    else:
        all_widths = np.ones_like(isi_x)
    widths = np.maximum(all_widths[win_isi], 1e-6)
    max_dens = 0.0
    for tag, label, color, ls in (
        ("real", "Real data", "#111111", "-"),
        ("null", "Null HMM ($S\\equiv 0$)", "#1f77b4", "--"),
        ("full", "Full HMM ($\\phi=1$)", "#d95f02", ":"),
    ):
        hist = np.asarray(ds[f"ppc_{tag}_isi_hist"].values, dtype=np.float64)[rand_mask]
        mean_h = np.nanmean(hist, axis=0)[win_isi]
        dens = mean_h / widths
        if np.any(np.isfinite(dens)):
            max_dens = max(max_dens, float(np.nanmax(dens)))
        ax.plot(isi_x[win_isi], dens, color=color, ls=ls, lw=1.9, label=label)

    ks_full = float(np.nanmedian(ds["ppc_full_isi_ks"].values[rand_mask]))
    s3_real = 100.0 * float(np.nanmedian(ds["ppc_real_isi_short_3ms"].values[rand_mask]))
    s3_full = 100.0 * float(np.nanmedian(ds["ppc_full_isi_short_3ms"].values[rand_mask]))
    ax.text(
        0.97,
        0.72,
        f"Median ISI<3 ms:\n  Real: {s3_real:.2f}%\n  Full HMM: {s3_full:.2f}%\n"
        f"Median KS: {ks_full:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92, "ec": "#ccc"},
    )
    ax.set_ylim(-0.02 * max(max_dens, 0.01), max(max_dens * 1.15, 0.01))
    ax.set_xlabel("Inter-spike interval (ms)")
    ax.set_ylabel("Probability density (ms$^{-1}$)")
    ax.set_title("A. ISI distribution (refractory-period misfit)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    ax.grid(True, alpha=0.25, linestyle="--")

    # Panel B: Baseline-subtracted CCG on selected pair subset
    ax = axes[0, 1]
    lag_win = np.abs(ccg_lags) <= 25.0
    sub_mask = uea_mask if np.any(uea_mask) else rand_mask
    sub_label = "UEA-top pairs" if np.any(uea_mask) else "Random pairs"
    for tag, label, color, ls in (
        ("real", f"Real ({sub_label})", "#111111", "-"),
        ("null", "Null HMM", "#1f77b4", "--"),
        ("full", "Full HMM", "#d95f02", "-."),
    ):
        ccg = np.asarray(ds[f"ppc_{tag}_ccg_hz"].values, dtype=np.float64)[sub_mask]
        far = np.asarray(ds[f"ppc_{tag}_ccg_far_hz"].values, dtype=np.float64)[sub_mask][:, None]
        diff = ccg - far
        excess = np.nanmean(diff, axis=0)[lag_win]
        ax.plot(ccg_lags[lag_win], excess, color=color, ls=ls, lw=1.8, label=label)
        if tag == "real" and diff.shape[0] >= 2:
            se = np.nanstd(diff, axis=0, ddof=1)[lag_win] / np.sqrt(diff.shape[0])
            ax.fill_between(
                ccg_lags[lag_win], excess - 1.96 * se, excess + 1.96 * se, color=color, alpha=0.12
            )

    ax.axhline(0.0, color="#777777", lw=0.8, ls=":")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Excess CCG rate over far flanks (Hz)")
    ax.set_title("B. Cross-correlogram (lag-0 vs. jittered flanks)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    ax.grid(True, alpha=0.25, linestyle="--")

    # Panel C: Window coincidence count PMF
    ax = axes[1, 0]
    ppc_win_ms = float(ds.attrs.get("ppc_window_ms", 100.0))
    coinc_k = np.arange(6)
    x_labels = ["0", "1", "2", "3", "4", r"$\geq 5$"]
    bar_w = 0.25
    offsets = {"real": -bar_w, "null": 0.0, "full": bar_w}
    colors = {"real": "#222222", "null": "#1f77b4", "full": "#d95f02"}
    names = {"real": "Real data", "null": "Null HMM", "full": "Full HMM"}
    for tag in ("real", "null", "full"):
        pmf = np.nanmean(
            np.asarray(ds[f"ppc_{tag}_win_coinc_pmf"].values, dtype=np.float64)[sub_mask], axis=0
        )
        pos = pmf > 0.0
        ax.bar(
            coinc_k[pos] + offsets[tag],
            pmf[pos],
            width=bar_w,
            color=colors[tag],
            alpha=0.85,
            label=names[tag],
        )
    w1_null = float(np.nanmedian(ds["ppc_null_win_coinc_w1"].values[sub_mask]))
    w1_full = float(np.nanmedian(ds["ppc_full_win_coinc_w1"].values[sub_mask]))
    ax.text(
        0.97,
        0.65,
        f"Median $W_1$ ({sub_label}):\n  Null: {w1_null:.4f}\n  Full: {w1_full:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92, "ec": "#ccc"},
    )
    ax.set_yscale("log")
    ax.set_ylim(2e-6, 2.0)
    ax.set_xticks(coinc_k)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel(f"Coincidences per {ppc_win_ms:g} ms window")
    ax.set_ylabel("Probability (log scale)")
    ax.set_title(f"C. Window coincidence distribution ({sub_label})")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")

    # Panel D: Across-trial Fano factors (window and full trial)
    ax = axes[1, 1]
    fw_r = np.asarray(ds["ppc_real_fano_window"].values, dtype=np.float64)[rand_mask]
    fw_f = np.asarray(ds["ppc_full_fano_window"].values, dtype=np.float64)[rand_mask]
    ft_r = np.asarray(ds["ppc_real_fano_trial"].values, dtype=np.float64)[rand_mask]
    ft_f = np.asarray(ds["ppc_full_fano_trial"].values, dtype=np.float64)[rand_mask]

    all_vals = np.concatenate([fw_r, fw_f, ft_r, ft_f])
    finite_vals = all_vals[np.isfinite(all_vals)]
    if finite_vals.size:
        span = max(0.2, float(finite_vals.max() - finite_vals.min()))
        lo = max(0.0, float(finite_vals.min()) - 0.05 * span)
        hi = float(finite_vals.max()) + 0.08 * span
    else:
        lo, hi = 0.0, 3.0
    ax.plot([lo, hi], [lo, hi], color="#555555", ls="--", lw=1.2, label="Identity ($y=x$)")
    ax.scatter(
        fw_r,
        fw_f,
        s=20,
        alpha=0.65,
        color="#1f77b4",
        edgecolors="white",
        linewidths=0.3,
        label=(
            f"{ppc_win_ms:g} ms window "
            f"(med real={np.nanmedian(fw_r):.2f}, sim={np.nanmedian(fw_f):.2f})"
        ),
    )
    ax.scatter(
        ft_r,
        ft_f,
        s=20,
        alpha=0.65,
        marker="^",
        color="#d95f02",
        edgecolors="white",
        linewidths=0.3,
        label=f"Full trial (med real={np.nanmedian(ft_r):.2f}, sim={np.nanmedian(ft_f):.2f})",
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Empirical spike-count Fano factor")
    ax.set_ylabel("Full-HMM simulated Fano factor")
    ax.set_title("D. Across-trial spike-count Fano factors (random sample)")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="upper left"
    )
    ax.grid(True, alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Real-data Part A posterior predictive checks: {ds.attrs.get('dataset', '')} "
        f"({ds.attrs.get('session_id', '')})",
        fontsize=11,
        y=1.01,
    )
    _save_fig(fig, output_pdf, output_png)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = "#333333",
    fontsize: float = 8.0,
    fontweight: str = "normal",
) -> tuple[float, float]:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.10,rounding_size=0.18",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color="#111111",
    )
    return x + w / 2.0, y + h / 2.0


def _draw_arrow(
    ax: plt.Axes,
    xy_start: tuple[float, float],
    xy_end: tuple[float, float],
    *,
    color: str = "#333333",
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.0),
    style: str = "->",
) -> None:
    arr = mpatches.FancyArrowPatch(
        xy_start,
        xy_end,
        arrowstyle=style,
        mutation_scale=11,
        linewidth=1.25,
        color=color,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (xy_start[0] + xy_end[0]) + label_offset[0]
        my = 0.5 * (xy_start[1] + xy_end[1]) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.5,
            color=color,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.85, "ec": "none"},
        )


def plot_f1_schematic(output_pdf: Path, *, output_png: Path | None = None) -> None:
    """Plot F1 schematic: generative model, observer hierarchy with all gaps, and C-S circuit."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=200)
    for ax in axes:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)
        ax.axis("off")

    # Panel A: Coupled HMM-MIP Generative Model (marginal rate invariance explicit).
    ax = axes[0]
    ax.set_title("A. Generative model (HMM-MIP)", pad=8, fontweight="bold")
    _draw_box(
        ax,
        0.5,
        7.3,
        3.9,
        1.8,
        "Global gain $Z_t \\in \\{0,1\\}$\n$\\mathrm{CV}_g,\\; \\tau_g$",
        facecolor="#deebf7",
        edgecolor="#2171b5",
    )
    _draw_box(
        ax,
        5.5,
        7.3,
        4.0,
        1.8,
        "Synchrony state $S_t \\in \\{0,1\\}$\n$a, b \\;(\\tau_S)$",
        facecolor="#fee0d2",
        edgecolor="#cb181d",
    )
    _draw_box(
        ax,
        5.5,
        4.3,
        4.0,
        1.6,
        "Coincidence event $E_t$\nrate $\\nu$, prob $\\phi$",
        facecolor="#fdd0a2",
        edgecolor="#d95f02",
    )
    _draw_box(
        ax,
        0.9,
        0.9,
        8.2,
        2.1,
        "Rate-compensated spike trains $x_{1:N, t}$\n"
        "$\\lambda_i^{\\mathrm{bg}}(Z_t, S_t) = \\bar{\\lambda}_i g_{Z_t} - \\nu\\phi S_t$\n"
        "(marginal rate $\\bar{\\lambda}_i g_{Z_t}$ invariant to $S_t$)",
        facecolor="#e5f5e0",
        edgecolor="#238b45",
        fontsize=7.6,
    )
    _draw_arrow(
        ax, (7.5, 7.20), (7.5, 6.00), color="#cb181d", label="$S_t=1$", label_offset=(0.95, 0.0)
    )
    _draw_arrow(
        ax, (2.45, 7.20), (3.25, 3.10), color="#2171b5", label="bg rate", label_offset=(-0.95, 0.15)
    )
    _draw_arrow(
        ax, (7.5, 4.20), (6.65, 3.10), color="#d95f02", label="sync", label_offset=(0.75, 0.05)
    )

    # Panel B: Observer Ladder & Complete Gap Decomposition (Delta_H, Delta_K, Delta_I, DBU).
    ax = axes[1]
    ax.set_title("B. Observer ladder & gap decomposition", pad=8, fontweight="bold")
    ladder = [
        (8.35, "O1 (hindsight smoother; non-causal)", "#e0ecf4", "#7570b3"),
        (6.85, "O2* (causal oracle-rate Bayes)", "#d9f0d3", "#238b45"),
        (5.35, "O2 (causal Bayes) & O2-L(L)", "#ccece6", "#1b9e77"),
        (3.85, "C-G / C-SG / C-S (SRM circuits)", "#fde0dd", "#d95f02"),
        (2.35, "L-GRU / L-SNN (secondary learned)", "#f0f0f0", "#525252"),
        (0.75, "UEA (trial-averaged analyst)", "#fff7bc", "#b2182b"),
    ]
    for y_pos, lbl, fc, ec in ladder:
        _draw_box(ax, 1.55, y_pos, 5.75, 0.98, lbl, facecolor=fc, edgecolor=ec, fontsize=7.6)

    # Delta_K between O2* and O2; Delta_H between O1 and O2; Delta_I between O2 and circuits.
    _draw_arrow(ax, (7.65, 7.34), (7.65, 5.84), color="#238b45", style="<->")
    ax.text(8.18, 6.59, r"$\Delta_K$", ha="center", va="center", fontsize=8.5, color="#238b45")
    _draw_arrow(ax, (8.95, 8.84), (8.95, 5.84), color="#7570b3", style="<->")
    ax.text(9.50, 7.34, r"$\Delta_H$", ha="center", va="center", fontsize=8.5, color="#7570b3")
    _draw_arrow(ax, (7.65, 5.65), (7.65, 4.34), color="#d95f02", style="<->")
    ax.text(8.22, 4.98, r"$\Delta_I$", ha="center", va="center", fontsize=8.5, color="#d95f02")
    _draw_arrow(ax, (0.95, 5.84), (0.95, 1.24), color="#b2182b", style="<->")
    ax.text(0.42, 3.55, "DBU\nmap", ha="center", va="center", fontsize=7.5, color="#b2182b")

    # Panel C: C-S Delay-Line Null Circuit (clean label spacing + explicit -c_0 offset).
    ax = axes[2]
    ax.set_title("C. C-S delay-line null circuit", pad=8, fontweight="bold")
    _draw_box(
        ax,
        0.25,
        4.1,
        1.95,
        1.8,
        "Inputs\n$x_{1:N, t}$",
        facecolor="#e5f5e0",
        edgecolor="#238b45",
        fontsize=7.8,
    )
    _draw_box(
        ax,
        3.25,
        6.55,
        2.65,
        1.85,
        "Detector $D$\n$\\tau_\\epsilon \\approx 1.5$ ms\n$y_D(t)$",
        facecolor="#fee0d2",
        edgecolor="#d95f02",
        fontsize=7.6,
    )
    _draw_box(
        ax,
        3.25,
        1.60,
        2.65,
        2.05,
        "Null $\\tilde{D}_{1:M}$\ndelays $\\delta\\pi_m(i)$\n$y_{\\tilde{D}, m}(t)$",
        facecolor="#deebf7",
        edgecolor="#2171b5",
        fontsize=7.6,
    )
    _draw_box(
        ax,
        6.95,
        3.45,
        2.85,
        3.10,
        "Output $O$\nbaseline $-c_0$\n$[u_{\\mathrm{floor}}, u_{\\mathrm{ceil}}]$\n"
        "$\\tau_O, \\vartheta_O, \\eta_O$",
        facecolor="#e0ecf4",
        edgecolor="#1b9e77",
        fontsize=7.5,
    )
    _draw_arrow(ax, (2.30, 5.45), (3.15, 7.35), color="#d95f02")
    _draw_arrow(
        ax,
        (2.30, 4.55),
        (3.15, 2.75),
        color="#2171b5",
        label="stagger",
        label_offset=(-0.62, -0.58),
    )
    _draw_arrow(
        ax,
        (6.00, 7.35),
        (6.85, 5.75),
        color="#d95f02",
        label="$+w_+$",
        label_offset=(0.55, 0.48),
    )
    _draw_arrow(
        ax,
        (6.00, 2.65),
        (6.85, 4.25),
        color="#2171b5",
        label="$-w_-/M$",
        label_offset=(0.68, -0.52),
    )

    fig.suptitle(
        "F1. Generative model, observer hierarchy, and biophysical circuit schematic",
        fontsize=11,
        y=1.02,
    )
    _save_fig(fig, output_pdf, output_png)


def plot_f2_theory_vs_simulation(
    e1_zarr: Path,
    e2_zarr: Path,
    output_pdf: Path,
    *,
    output_png: Path | None = None,
) -> None:
    """Plot F2 theory vs simulation (T1 inflation, T2 delay null/jitter, T7 readability)."""
    _apply_style()
    e1 = load_results_zarr(e1_zarr)
    e2 = load_results_zarr(e2_zarr)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4), dpi=200)

    # Panel A: T1 N-way coincidence inflation across CV_g (log scale when range > 3x).
    ax = axes[0]
    t1_n = np.asarray(e1.coords["t1_n"].values, dtype=np.int64)
    cv_vals = np.asarray(e1.coords["cv_g"].values, dtype=np.float64)
    t1_pred = np.asarray(e1["t1_pred_nway_inflation"].values, dtype=np.float64)
    t1_emp = np.asarray(e1["t1_emp_nway_inflation"].values, dtype=np.float64)
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    for ni, n_val in enumerate(t1_n):
        c = colors[ni % len(colors)]
        ax.plot(cv_vals, t1_pred[ni], color=c, lw=1.8, label=f"$N={int(n_val)}$ theory (T1)")
        means, lo_e, hi_e = [], [], []
        for ci in range(len(cv_vals)):
            m, lo, hi = _boot_mean_err95(t1_emp[ni, ci], seed=10 + ni * 7 + ci)
            means.append(m)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(
            cv_vals,
            means,
            yerr=[lo_e, hi_e],
            fmt="o",
            color=c,
            markersize=4.5,
            capsize=3,
            linestyle="none",
        )
    if np.nanmax(t1_pred) > 3.0 and np.nanmin(t1_pred) > 0.0:
        ax.set_yscale("log")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        mlines.Line2D(
            [], [], color="#333333", marker="o", linestyle="none", markersize=4.5,
            label="Empirical (95% CI)",
        )
    )
    ax.set_xlabel(r"Gain variability $\mathrm{CV}_g$")
    ax.set_ylabel("Coincidence inflation factor")
    ax.set_title("A. T1 chance coincidence inflation")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(
        handles=handles, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd"
    )

    # Panel B: T2 delay-line null rate vs delta_ms and empirical + theoretical jitter contamination.
    ax = axes[1]
    deltas = np.asarray(e1.coords["delta_ms"].values, dtype=np.float64)
    t2_pred = np.asarray(e1["t2_pred_null_rate_hz"].values, dtype=np.float64)
    t2_emp = np.asarray(e1["t2_emp_null_rate_hz"].values, dtype=np.float64)
    ax.plot(deltas, t2_pred, color="#1f77b4", lw=2.0, label="T2 null rate (theory)")
    means, lo_e, hi_e = [], [], []
    for di in range(len(deltas)):
        m, lo, hi = _boot_mean_err95(t2_emp[di], seed=20 + di)
        means.append(m)
        lo_e.append(lo)
        hi_e.append(hi)
    ax.errorbar(
        deltas,
        means,
        yerr=[lo_e, hi_e],
        fmt="o",
        color="#1f77b4",
        markersize=4.5,
        capsize=3,
        linestyle="none",
        label="Null rate (empirical, 95% CI)",
    )
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True)
    sigmas = np.asarray(e1.coords["jitter_sigma_ms"].values, dtype=np.float64)
    contam_pred = np.asarray(e1["t2_pred_contam"].values, dtype=np.float64)
    if len(sigmas) > 0:
        si = len(sigmas) - 1
        ax_r.plot(
            deltas,
            contam_pred[si],
            color="#d95f02",
            ls="--",
            lw=1.7,
            label=f"T2 leak ($\\sigma_j={sigmas[si]:g}$ ms)",
        )
        if "t2_emp_contam" in e1:
            c_emp = np.asarray(e1["t2_emp_contam"].values[si], dtype=np.float64)
            c_m, c_lo, c_hi = [], [], []
            for di in range(len(deltas)):
                m, lo, hi = _boot_mean_err95(c_emp[di], seed=30 + di)
                c_m.append(m)
                c_lo.append(lo)
                c_hi.append(hi)
            ax_r.errorbar(
                deltas,
                c_m,
                yerr=[c_lo, c_hi],
                fmt="^",
                color="#d95f02",
                markersize=4.2,
                capsize=2.5,
                linestyle="none",
                label="Empirical leak (95% CI)",
            )
        ax_r.set_ylabel("Null contamination fraction", color="#d95f02")
        ax_r.tick_params(axis="y", colors="#d95f02")
    ax.set_xlabel(r"Stagger delay $\delta$ (ms)")
    ax.set_ylabel("Null coincidence rate (Hz)", color="#1f77b4")
    ax.tick_params(axis="y", colors="#1f77b4")
    ax.set_title("B. T2 delay-line bias & jitter contamination")
    ax.grid(True, alpha=0.25, linestyle="--")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=7.3,
    )

    # Panel C: T7 predicted episode readability vs empirical O2 P_D with 95% CIs & realistic/stress.
    ax = axes[2]
    obs_e2 = [str(x) for x in e2.coords["observer"].values]
    io2 = obs_e2.index("O2")
    t7_ep = np.asarray(e2["t7_episode_pd"].values, dtype=np.float64)
    o2_seeds = np.asarray(e2["p_d"].values, dtype=np.float64)[:, io2, :]
    n_vals_c = np.asarray(e2["n_neurons"].values, dtype=np.float64)
    cv_e2 = np.asarray(e2["cv_g"].values, dtype=np.float64)
    real_m = cv_e2 <= 0.5 + 1e-12

    o2_m = np.empty(len(t7_ep), dtype=np.float64)
    o2_lo = np.empty(len(t7_ep), dtype=np.float64)
    o2_hi = np.empty(len(t7_ep), dtype=np.float64)
    for ci in range(len(t7_ep)):
        o2_m[ci], o2_lo[ci], o2_hi[ci] = _boot_mean_err95(o2_seeds[ci], seed=40 + ci)

    ax.errorbar(
        t7_ep[real_m],
        o2_m[real_m],
        yerr=[o2_lo[real_m], o2_hi[real_m]],
        fmt="none",
        ecolor="#888888",
        elinewidth=0.7,
        alpha=0.55,
        zorder=1,
    )
    sc = ax.scatter(
        t7_ep[real_m],
        o2_m[real_m],
        c=n_vals_c[real_m],
        cmap="viridis",
        s=28,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
        label=r"Realistic ($\mathrm{CV}_g \leq 0.5$, 95% CI)",
    )
    if np.any(~real_m):
        ax.errorbar(
            t7_ep[~real_m],
            o2_m[~real_m],
            yerr=[o2_lo[~real_m], o2_hi[~real_m]],
            fmt="none",
            ecolor="#aaaaaa",
            elinewidth=0.6,
            alpha=0.45,
            zorder=1,
        )
        ax.scatter(
            t7_ep[~real_m],
            o2_m[~real_m],
            marker="^",
            facecolors="none",
            edgecolors="#555555",
            s=26,
            alpha=0.8,
            zorder=2,
            label=r"Stress ($\mathrm{CV}_g > 0.5$)",
        )
    ax.plot([0.0, 1.0], [0.0, 1.0], color="#444444", ls="--", lw=1.2, label="Identity ($y=x$)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"T7 predicted single-episode $P_D$")
    ax.set_ylabel(r"Empirical $\mathrm{O2}$ $P_D$")
    ax.set_title("C. T7 readability bound vs simulation")
    ax.grid(True, alpha=0.25, linestyle="--")
    fig.colorbar(sc, ax=ax, label="Assembly size $N$", shrink=0.85)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=7.3,
    )

    fig.suptitle(f"F2. Theory vs simulation ({e2.attrs.get('phase', 'eval')})", fontsize=11, y=1.02)
    _save_fig(fig, output_pdf, output_png)


def plot_f3_readability_map(
    e2_zarr: Path,
    output_pdf: Path,
    *,
    output_png: Path | None = None,
    uea_power_threshold: float = 0.8,
    unreadable_pd_threshold: float = 0.5,
) -> None:
    """Plot F3 detectable-but-unreadable map: UEA power vs O2 P_D across (N, phi, nu)."""
    _apply_style()
    e2 = load_results_zarr(e2_zarr)
    obs_e2 = [str(x) for x in e2.coords["observer"].values]
    io1, io2 = obs_e2.index("O1"), obs_e2.index("O2")
    pd_arr = np.asarray(e2["p_d"].values, dtype=np.float64)
    o2_pd = np.nanmean(pd_arr[:, io2, :], axis=-1)

    # Explicit coordinate lookup for UEA (trial-by-trial, 1 ms, max trial count).
    uea_methods = [str(m) for m in e2.coords["uea_method"].values]
    idx_m = (
        uea_methods.index("analytic_trial_by_trial")
        if "analytic_trial_by_trial" in uea_methods
        else 0
    )
    bws = np.asarray(e2.coords["bin_width_ms"].values, dtype=np.float64)
    idx_bw = int(np.argmin(np.abs(bws - 1.0)))
    n_tr_arr = np.asarray(e2.coords["n_trials_uea"].values, dtype=np.int64)
    idx_tr = int(np.argmax(n_tr_arr))
    uea_seeds = np.asarray(e2["uea_power"].values, dtype=np.float64)[:, idx_m, idx_bw, idx_tr, :]
    uea_pow = np.nanmean(uea_seeds, axis=-1)

    n_neu = np.asarray(e2["n_neurons"].values, dtype=np.int64)
    phi_vals = np.asarray(e2["phi"].values, dtype=np.float64)
    nu_vals = np.asarray(e2["nu_hz"].values, dtype=np.float64)
    cv_g = np.asarray(e2["cv_g"].values, dtype=np.float64)
    real_mask = cv_g <= 0.5 + 1e-12

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=200)

    # Panel A: UEA power vs O2 P_D scatter with exact data-coordinate DBU shading.
    ax = axes[0]
    ax.fill_between(
        [0.0, unreadable_pd_threshold],
        uea_power_threshold,
        1.05,
        color="#fee0d2",
        alpha=0.55,
        label="Detectable-but-unreadable",
    )
    ax.axhline(uea_power_threshold, color="#b2182b", ls="--", lw=1.1)
    ax.axvline(unreadable_pd_threshold, color="#b2182b", ls="--", lw=1.1)
    sc = ax.scatter(
        o2_pd[real_mask],
        uea_pow[real_mask],
        c=n_neu[real_mask],
        cmap="plasma",
        s=28,
        alpha=0.82,
        edgecolors="white",
        linewidths=0.35,
        label=r"Realistic ($\mathrm{CV}_g \leq 0.5$)",
    )
    if np.any(~real_mask):
        ax.scatter(
            o2_pd[~real_mask],
            uea_pow[~real_mask],
            marker="^",
            facecolors="none",
            edgecolors="#666666",
            s=26,
            alpha=0.75,
            label=r"Stress ($\mathrm{CV}_g > 0.5$)",
        )
    dbu_cnt = int(
        np.sum(real_mask & (uea_pow >= uea_power_threshold) & (o2_pd < unreadable_pd_threshold))
    )
    dbu_pct = 100.0 * dbu_cnt / max(1, int(np.sum(real_mask)))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel(r"Single-trial causal $\mathrm{O2}$ $P_D$")
    ax.set_ylabel(f"Trial-averaged UEA power ({bws[idx_bw]:g} ms, $R={int(n_tr_arr[idx_tr])}$)")
    ax.set_title(
        f"A. Detectable-but-unreadable: {dbu_cnt}/{int(np.sum(real_mask))} ({dbu_pct:.1f}%)"
    )
    ax.grid(True, alpha=0.25, linestyle="--")
    fig.colorbar(sc, ax=ax, label="Assembly size $N$", shrink=0.85)
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd"
    )

    # Panel B: Assembly-size scaling of O2, O1, and UEA power with 95% bootstrap CIs across seeds.
    ax = axes[1]
    u_n = np.array(sorted(set(int(v) for v in n_neu)), dtype=np.int64)
    for lbl, arr_cs, col, fmt, seed_base in [
        (r"$\mathrm{O2}$ causal $P_D$", pd_arr[:, io2, :], "#1b9e77", "o-", 100),
        (r"$\mathrm{O1}$ hindsight $P_D$", pd_arr[:, io1, :], "#7570b3", "s--", 200),
        ("UEA power (1 ms)", uea_seeds, "#d95f02", "^-", 300),
    ]:
        ms, lo_e, hi_e = [], [], []
        for ni, n_val in enumerate(u_n):
            m_n = real_mask & (n_neu == n_val)
            per_seed = np.nanmean(arr_cs[m_n], axis=0) if np.any(m_n) else np.array([np.nan])
            est, lo, hi = _boot_mean_err95(per_seed, seed=seed_base + ni)
            ms.append(est)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(u_n, ms, yerr=[lo_e, hi_e], fmt=fmt, color=col, lw=1.8, capsize=3, label=lbl)
    ax.axhline(unreadable_pd_threshold, color="#777777", ls=":", lw=1.0)
    if len(u_n) > 1:
        ax.set_xscale("log")
        ax.set_xticks(u_n)
        ax.set_xticklabels([str(int(n)) for n in u_n])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Assembly size $N$")
    ax.set_ylabel("Mean probability / power (95% CI)")
    ax.set_title("B. Readability vs UEA scaling with $N$")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    # Panel C: Mean O2 P_D heatmap over (N, phi) at highest nu_hz so T7 boundary resolves.
    ax = axes[2]
    nu_hi = float(np.max(nu_vals))
    nu_mask = real_mask & np.isclose(nu_vals, nu_hi)
    u_phi = np.array(sorted(set(float(v) for v in phi_vals)), dtype=np.float64)
    grid_o2 = np.full((len(u_phi), len(u_n)), np.nan, dtype=np.float64)
    t7_ep = np.asarray(e2["t7_episode_pd"].values, dtype=np.float64)
    grid_t7 = np.full((len(u_phi), len(u_n)), np.nan, dtype=np.float64)
    for pi, ph in enumerate(u_phi):
        for ni, n_val in enumerate(u_n):
            m = nu_mask & (n_neu == n_val) & np.isclose(phi_vals, ph)
            if np.any(m):
                grid_o2[pi, ni] = float(np.nanmean(o2_pd[m]))
                grid_t7[pi, ni] = float(np.nanmean(t7_ep[m]))
    im = ax.imshow(grid_o2, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(u_n)))
    ax.set_xticklabels([str(int(n)) for n in u_n])
    ax.set_yticks(range(len(u_phi)))
    ax.set_yticklabels([f"{ph:g}" for ph in u_phi])
    for pi in range(len(u_phi)):
        for ni in range(len(u_n)):
            v = grid_o2[pi, ni]
            if np.isfinite(v):
                t7_ok = np.isfinite(grid_t7[pi, ni]) and grid_t7[pi, ni] >= unreadable_pd_threshold
                marker = "*" if t7_ok else ""
                ax.text(
                    ni,
                    pi,
                    f"{v:.2f}{marker}",
                    ha="center",
                    va="center",
                    color="white" if v > 0.55 else "#111111",
                    fontsize=8,
                )
    # Overlay T7 contour boundary when grid spans the threshold cleanly.
    if (
        len(u_phi) >= 2
        and len(u_n) >= 2
        and np.any(np.isfinite(grid_t7))
        and float(np.nanmin(grid_t7)) < unreadable_pd_threshold < float(np.nanmax(grid_t7))
    ):
        ax.contour(
            np.arange(len(u_n)),
            np.arange(len(u_phi)),
            grid_t7,
            levels=[unreadable_pd_threshold],
            colors=["#cb181d"],
            linewidths=1.8,
            linestyles="--",
        )
    ax.set_xlabel("Assembly size $N$")
    ax.set_ylabel(r"Participation probability $\phi$")
    ax.set_title(
        rf"C. Realistic $\mathrm{{O2}}$ $P_D$ ($\nu={nu_hi:g}$ Hz; "
        rf"* T7 $\geq {unreadable_pd_threshold:g}$)"
    )
    fig.colorbar(im, ax=ax, label=r"Mean $\mathrm{O2}$ $P_D$", shrink=0.85)

    phase_lbl = e2.attrs.get("phase", "eval")
    fig.suptitle(f"F3. Detectable-but-unreadable atlas ({phase_lbl})", fontsize=11, y=1.02)
    _save_fig(fig, output_pdf, output_png)


def plot_f4_gap_decomposition(
    e2_zarr: Path,
    e3_zarr: Path,
    output_pdf: Path,
    *,
    output_png: Path | None = None,
    sesoi_pd: float = 0.05,
) -> None:
    """Plot F4 gap decomposition (Delta_H, Delta_K, Delta_I) vs confounds & lagged AUC."""
    _apply_style()
    e2 = load_results_zarr(e2_zarr)
    e3 = load_results_zarr(e3_zarr)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5), dpi=200)

    # Panel A: Gaps vs CV_g on E2 (including C-SG and explicit stress-tier shading).
    ax = axes[0]
    obs_e2 = [str(x) for x in e2.coords["observer"].values]
    io1, io2, io2s = obs_e2.index("O1"), obs_e2.index("O2"), obs_e2.index("O2*")
    pd2 = np.asarray(e2["p_d"].values, dtype=np.float64)
    cv_vals = np.array(sorted(set(float(v) for v in e2["cv_g"].values)), dtype=np.float64)
    cv_arr = np.asarray(e2["cv_g"].values, dtype=np.float64)

    gap_specs: list[tuple[str, int, int, str, str]] = [
        (r"$\Delta_H = \mathrm{O1} - \mathrm{O2}$", io1, io2, "#7570b3", "o-"),
        (r"$\Delta_K = \mathrm{O2}^\ast - \mathrm{O2}$", io2s, io2, "#1b9e77", "s-"),
    ]
    for cname, lbl, col, fmt in [
        ("C-S(derived,rate)", r"$\Delta_I(\mathrm{C\text{-}S})$", "#d95f02", "^-"),
        ("C-G(derived,rate)", r"$\Delta_I(\mathrm{C\text{-}G})$", "#e7298a", "d-"),
        ("C-SG(derived,rate)", r"$\Delta_I(\mathrm{C\text{-}SG})$", "#386cb0", "v-"),
    ]:
        if cname in obs_e2:
            gap_specs.append((lbl, io2, obs_e2.index(cname), col, fmt))

    ax.axhspan(
        -sesoi_pd, sesoi_pd, color="#d9f0d3", alpha=0.55, label=f"SESOI ($\\pm{sesoi_pd:g}$)"
    )
    ax.axhline(0.0, color="#444444", lw=1.0, ls=":")
    if np.any(cv_vals > 0.5):
        ax.axvspan(0.5, float(np.max(cv_vals)) + 0.05, color="#f0f0f0", alpha=0.5, zorder=0)
        ax.axvline(0.5, color="#555555", lw=1.0, ls="--")
    for label, ia, ib, col, fmt in gap_specs:
        means, lo_e, hi_e = [], [], []
        for gi_c, cv_v in enumerate(cv_vals):
            m_cv = np.isclose(cv_arr, cv_v)
            per_seed = np.nanmean(pd2[m_cv, ia, :] - pd2[m_cv, ib, :], axis=0)
            est, lo, hi = _boot_mean_err95(per_seed, seed=40 + ia * 5 + ib * 3 + gi_c)
            means.append(est)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(
            cv_vals, means, yerr=[lo_e, hi_e], fmt=fmt, color=col, lw=1.6, capsize=3, label=label
        )
    ax.set_xlabel(r"Gain variability $\mathrm{CV}_g$ (shaded: stress $>0.5$)")
    ax.set_ylabel(r"Detection probability gap $\Delta P_D$")
    ax.set_title(r"A. Gap decomposition vs $\mathrm{CV}_g$")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.2)

    # Panel B: Timescale dependence vs tau_g on MATCHED E3 subset (eliminating Simpson's paradox).
    ax = axes[1]
    obs_e3 = [str(x) for x in e3.coords["observer"].values]
    j_o1, j_o2, j_o2s = obs_e3.index("O1"), obs_e3.index("O2"), obs_e3.index("O2*")
    pd3 = np.asarray(e3["p_d"].values, dtype=np.float64)
    cv3 = np.asarray(e3["cv_g"].values, dtype=np.float64)
    tg_arr = np.asarray(e3["tau_g_ms"].values, dtype=np.float64)
    ts_arr = np.asarray(e3["tau_s_ms"].values, dtype=np.float64)
    u_ts = sorted(set(float(v) for v in ts_arr))
    ref_ts = 300.0 if any(math.isclose(v, 300.0) for v in u_ts) else float(np.median(ts_arr))

    # Match to gain-modulated realistic conditions at reference tau_s across all tau_g values.
    matched3 = (cv3 > 0.0) & (cv3 <= 0.5 + 1e-12) & np.isclose(ts_arr, ref_ts)
    if not np.any(matched3):
        matched3 = cv3 <= 0.5 + 1e-12
    u_tg = np.array(sorted(set(float(v) for v in tg_arr[matched3])), dtype=np.float64)
    for label, vals_3d, col, fmt, sbase in [
        (r"$\mathrm{O2}$ $P_D$", pd3[:, j_o2, :], "#1b9e77", "o-", 60),
        (
            r"$\Delta_H = \mathrm{O1}-\mathrm{O2}$",
            pd3[:, j_o1, :] - pd3[:, j_o2, :],
            "#7570b3",
            "s-",
            80,
        ),
        (
            r"$\Delta_K = \mathrm{O2}^\ast-\mathrm{O2}$",
            pd3[:, j_o2s, :] - pd3[:, j_o2, :],
            "#d95f02",
            "^-",
            100,
        ),
    ]:
        means, lo_e, hi_e = [], [], []
        for ti, tg_v in enumerate(u_tg):
            m_t = matched3 & np.isclose(tg_arr, tg_v)
            per_seed = np.nanmean(vals_3d[m_t], axis=0) if np.any(m_t) else np.array([np.nan])
            est, lo, hi = _boot_mean_err95(per_seed, seed=sbase + ti)
            means.append(est)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(
            u_tg, means, yerr=[lo_e, hi_e], fmt=fmt, color=col, lw=1.7, capsize=3, label=label
        )
    ax.axhline(0.0, color="#444444", lw=1.0, ls=":")
    if len(u_tg) > 1:
        ax.set_xscale("log")
        ax.set_xticks(u_tg)
        ax.set_xticklabels([f"{v:g}" for v in u_tg])
    ax.set_xlabel(r"Gain correlation time $\tau_g$ (ms)")
    ax.set_ylabel(rf"$P_D$ / gap ($0<\mathrm{{CV}}_g\leq 0.5, \tau_S={ref_ts:g}$ ms)")
    ax.set_title(r"B. Matched timescale dependence ($\tau_g$)")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.5)

    # Panel C: Lagged AUC vs causal online P_D across lag ladder O2 -> O2-L(L) -> O1 with 95% CIs.
    ax = axes[2]
    auc3 = np.asarray(e3["auc_binwise"].values, dtype=np.float64)
    lag_labels = [o for o in obs_e3 if o == "O2" or o.startswith("O2-L(") or o == "O1"]
    order_pairs: list[tuple[float, str]] = []
    for o in lag_labels:
        if o == "O2":
            order_pairs.append((0.0, o))
        elif o == "O1":
            order_pairs.append((math.inf, o))
        else:
            order_pairs.append((float(o[len("O2-L(") : -len("ms)")]), o))
    order_pairs.sort()
    x_pos = np.arange(len(order_pairs))
    pd_m, pd_lo, pd_hi = [], [], []
    auc_m, auc_lo, auc_hi = [], [], []
    for li, (_, o) in enumerate(order_pairs):
        oi = obs_e3.index(o)
        m1, lo1, hi1 = _boot_mean_err95(np.nanmean(pd3[:, oi, :], axis=0), seed=120 + li)
        m2, lo2, hi2 = _boot_mean_err95(np.nanmean(auc3[:, oi, :], axis=0), seed=150 + li)
        pd_m.append(m1)
        pd_lo.append(lo1)
        pd_hi.append(hi1)
        auc_m.append(m2)
        auc_lo.append(lo2)
        auc_hi.append(hi2)

    eb1 = ax.errorbar(
        x_pos, pd_m, yerr=[pd_lo, pd_hi], fmt="o-", color="#1b9e77", lw=1.9, capsize=3,
        label=r"Online $P_D$ (FAR-matched, 95% CI)",
    )
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True)
    eb2 = ax_r.errorbar(
        x_pos, auc_m, yerr=[auc_lo, auc_hi], fmt="s--", color="#d95f02", lw=1.9, capsize=3,
        label="Binwise AUC (95% CI)",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [o.replace("O2-L(", "").replace(")", "") for _, o in order_pairs], rotation=25
    )
    ax.set_xlabel("Observer lag $L$ (ms; O1 = hindsight)")
    ax.set_ylabel(r"Mean online $P_D$", color="#1b9e77")
    ax.tick_params(axis="y", colors="#1b9e77")
    ax_r.set_ylabel("Mean binwise AUC", color="#d95f02")
    ax_r.tick_params(axis="y", colors="#d95f02")
    ax.set_title("C. Online detection vs binwise hindsight AUC")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(
        [eb1, eb2],
        [r"Online $P_D$ (FAR-matched)", "Binwise AUC"],
        loc="center left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=7.5,
    )

    phase_lbl = e2.attrs.get("phase", "eval")
    fig.suptitle(f"F4. Gap decomposition & causal latency ({phase_lbl})", fontsize=11, y=1.02)
    _save_fig(fig, output_pdf, output_png)


def plot_f5_circuit_tradeoff(
    e4_zarr: Path,
    output_pdf: Path,
    *,
    output_png: Path | None = None,
) -> None:
    """Plot F5 circuit trade-offs: derived vs tuned, rate vs spiking, stagger+T2, & T4 bounds."""
    _apply_style()
    e4 = load_results_zarr(e4_zarr)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5), dpi=200)

    # Panel A: Derived vs tuned & rate vs spiking P_D comparison with 95% bootstrap CIs.
    ax = axes[0]
    obs_e4 = [str(x) for x in e4.coords["observer"].values]
    pd4 = np.asarray(e4["p_d"].values, dtype=np.float64)
    o2_per_seed = np.nanmean(pd4[:, obs_e4.index("O2"), :], axis=0)
    o2_mean, o2_lo, o2_hi = _boot_mean_err95(o2_per_seed, seed=200)
    ax.axhspan(o2_mean - o2_lo, o2_mean + o2_hi, color="#1b9e77", alpha=0.14)
    ax.axhline(o2_mean, color="#1b9e77", ls="--", lw=1.6, label=f"$\\mathrm{{O2}}$ ({o2_mean:.3f})")

    fams = ["C-S", "C-G", "C-SG"]
    variants = [
        ("derived,rate", "#386cb0", "Derived (rate)"),
        ("tuned,rate", "#7fc97f", "Tuned (rate)"),
        ("derived,spiking", "#fdc086", "Derived (spiking)"),
        ("tuned,spiking", "#f0027f", "Tuned (spiking)"),
    ]
    x_base = np.arange(len(fams))
    width = 0.19
    max_bar = o2_mean
    for vi, (vtag, col, vlabel) in enumerate(variants):
        vals, lo_e, hi_e = [], [], []
        for fi, fam in enumerate(fams):
            oname = f"{fam}({vtag})"
            if oname in obs_e4:
                per_seed = np.nanmean(pd4[:, obs_e4.index(oname), :], axis=0)
                est, lo, hi = _boot_mean_err95(per_seed, seed=210 + vi * 7 + fi)
                max_bar = max(max_bar, est + hi)
            else:
                est, lo, hi = np.nan, 0.0, 0.0
            vals.append(est)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.bar(
            x_base + (vi - 1.5) * width,
            vals,
            yerr=[lo_e, hi_e],
            capsize=2.5,
            width=width,
            color=col,
            edgecolor="white",
            label=vlabel,
        )
    ax.set_xticks(x_base)
    ax.set_xticklabels(fams)
    ax.set_ylim(0.0, min(1.05, max(0.65, max_bar + 0.12)))
    ax.set_ylabel(r"Mean $P_D$ (95% CI)")
    ax.set_title("A. Derived vs tuned & rate vs spiking")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.3)

    # Panel B: Stagger delay sweep at fixed (tau_g, jitter > 0) with 95% CIs + T2 contamination.
    ax = axes[1]
    sp_pd = np.asarray(e4["stagger_p_d"].values, dtype=np.float64)
    tg_st = np.asarray(e4.coords["stagger_tau_g_ms"].values, dtype=np.float64)
    jit_st = np.asarray(e4.coords["stagger_jitter_ms"].values, dtype=np.float64)
    deltas = np.asarray(e4.coords["stagger_delta_ms"].values, dtype=np.float64)
    groups = [str(g) for g in e4.coords["stagger_group"].values]
    # Select reference tau_g (~100 ms) and primary non-zero jitter slice instead of pooling.
    ti = int(np.argmin(np.abs(tg_st - 100.0)))
    ji = int(np.argmax(jit_st))

    g_colors = {"auto": "#1b9e77", "grouped_2": "#7570b3", "full": "#d95f02"}
    for gi, glabel in enumerate(groups):
        ms, lo_e, hi_e = [], [], []
        for di in range(len(deltas)):
            est, lo, hi = _boot_mean_err95(sp_pd[ti, ji, gi, di, :], seed=260 + gi * 13 + di)
            ms.append(est)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(
            deltas,
            ms,
            yerr=[lo_e, hi_e],
            fmt="o-",
            color=g_colors.get(glabel, "#444444"),
            lw=1.7,
            capsize=2.5,
            label=glabel,
        )
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True)
    if "stagger_t2_contam" in e4:
        t2_c = np.asarray(e4["stagger_t2_contam"].values[ti, ji], dtype=np.float64)
        ax_r.plot(deltas, t2_c, ":", color="#cb181d", lw=1.6, label="T2 jitter leak")
        ax_r.set_ylabel("T2 contamination fraction", color="#cb181d")
        ax_r.tick_params(axis="y", colors="#cb181d")
        ax_r.set_ylim(-0.02, 1.05)
    else:
        ax_r.set_visible(False)
    ax.set_xscale("log")
    ax.set_xticks(deltas)
    ax.set_xticklabels([f"{d:g}" for d in deltas])
    ax.set_xlabel(r"Delay stagger step $\delta$ (ms)")
    ax.set_ylabel(r"Mean $\mathrm{C\text{-}S}$ $P_D$ (95% CI)")
    ax.set_title(rf"B. Stagger ($\tau_g={tg_st[ti]:g}$ ms, $\sigma_j={jit_st[ji]:g}$ ms)")
    ax.grid(True, alpha=0.25, linestyle="--")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels() if "stagger_t2_contam" in e4 else ([], [])
    ax.legend(
        h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd",
        fontsize=7.3,
    )

    # Panel C: Output time-constant tau_O scaling with T4 bounds vs wide_unbounded (95% CIs).
    ax = axes[2]
    to_pd = np.asarray(e4["tau_o_p_d"].values, dtype=np.float64)
    scales = np.asarray(e4.coords["tau_o_scale"].values, dtype=np.float64)
    circs = [str(c) for c in e4.coords["tau_o_circuit"].values]
    bmodes = [str(b) for b in e4.coords["bound_mode"].values]
    styles = {
        ("C-S", "t4_bounded"): ("#1b9e77", "o-", "C-S (T4 bounded)"),
        ("C-S", "wide_unbounded"): ("#1b9e77", "o--", "C-S (unbounded)"),
        ("C-SG", "t4_bounded"): ("#d95f02", "s-", "C-SG (T4 bounded)"),
        ("C-SG", "wide_unbounded"): ("#d95f02", "s--", "C-SG (unbounded)"),
    }
    for ci_c, circ in enumerate(circs):
        for bi, bmode in enumerate(bmodes):
            col, fmt, lbl = styles.get((circ, bmode), ("#555555", "-", f"{circ} ({bmode})"))
            ms, lo_e, hi_e = [], [], []
            for si_s in range(len(scales)):
                est, lo, hi = _boot_mean_err95(
                    to_pd[ci_c, bi, si_s, :], seed=310 + ci_c * 17 + bi * 7 + si_s
                )
                ms.append(est)
                lo_e.append(lo)
                hi_e.append(hi)
            ax.errorbar(
                scales, ms, yerr=[lo_e, hi_e], fmt=fmt, color=col, lw=1.7, capsize=2.5, label=lbl
            )
    ax.set_xscale("log")
    ax.set_xticks(scales)
    ax.set_xticklabels([f"{s:g}x" for s in scales])
    ax.set_xlabel(r"Output timescale multiplier ($\tau_O / \tau_O^\ast$)")
    ax.set_ylabel(r"Mean $P_D$ (95% CI)")
    ax.set_title(r"C. T4 floor/ceiling protection across $\tau_O$")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.3)

    phase_lbl = e4.attrs.get("phase", "eval")
    fig.suptitle(f"F5. Circuit implementation trade-offs ({phase_lbl})", fontsize=11, y=1.02)
    _save_fig(fig, output_pdf, output_png)


def plot_f6_learned_observers(
    e5_zarr: Path,
    output_pdf: Path,
    *,
    e2_zarr: Path | None = None,
    output_png: Path | None = None,
    sesoi_pd: float | None = None,
) -> None:
    """Plot F6 learned observers vs ideal bound O2 and bias-free L-SNN delay inspection."""
    _apply_style()
    e5 = load_results_zarr(e5_zarr)
    eff_sesoi = float(e5.attrs.get("sesoi_pd", 0.05)) if sesoi_pd is None else float(sesoi_pd)
    obs_e5 = [str(x) for x in e5.coords["observer"].values]
    cond_e5 = [str(c) for c in e5.coords["condition"].values]
    cond_e5_set = set(cond_e5)
    pd5 = np.asarray(e5["p_d"].values, dtype=np.float64)
    n_neu = np.asarray(e5["n_neurons"].values, dtype=np.int64)
    u_n = np.array(sorted(set(int(v) for v in n_neu)), dtype=np.int64)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5), dpi=200)

    # Panel A: L-SNN and L-GRU vs O2 (and condition-matched C-S / C-G from E2 with 95% CIs).
    ax = axes[0]
    styles = [
        ("O2", "#1b9e77", "o-", r"$\mathrm{O2}$ (causal optimal)"),
        ("L-GRU", "#386cb0", "s-", "L-GRU (secondary)"),
        ("L-SNN", "#d95f02", "^-", "L-SNN (secondary)"),
    ]
    for oname, col, fmt, lbl in styles:
        if oname not in obs_e5:
            continue
        oi = obs_e5.index(oname)
        means, lo_e, hi_e = [], [], []
        for ni, n_val in enumerate(u_n):
            m_n = n_neu == n_val
            per_seed = np.nanmean(pd5[m_n, oi, :], axis=0)
            est, lo, hi = _boot_mean_err95(per_seed, seed=80 + oi * 7 + ni)
            means.append(est)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(u_n, means, yerr=[lo_e, hi_e], fmt=fmt, color=col, lw=1.8, capsize=3, label=lbl)

    if e2_zarr is not None and Path(e2_zarr).exists():
        e2 = load_results_zarr(e2_zarr)
        obs_e2 = [str(x) for x in e2.coords["observer"].values]
        cond_e2 = [str(c) for c in e2.coords["condition"].values]
        match_e2 = np.array([c in cond_e5_set for c in cond_e2], dtype=np.bool_)
        if not np.any(match_e2):
            match_e2 = np.asarray(e2["cv_g"].values, dtype=np.float64) <= 0.5 + 1e-12
        pd2 = np.asarray(e2["p_d"].values, dtype=np.float64)
        n2 = np.asarray(e2["n_neurons"].values, dtype=np.int64)
        for ri_k, (ref_name, col) in enumerate(
            [("C-G(derived,rate)", "#e7298a"), ("C-S(derived,rate)", "#7570b3")]
        ):
            if ref_name in obs_e2:
                ri = obs_e2.index(ref_name)
                ms, lo_e, hi_e = [], [], []
                for ni, n_val in enumerate(u_n):
                    m = match_e2 & (n2 == n_val)
                    per_seed = (
                        np.nanmean(pd2[m, ri, :], axis=0) if np.any(m) else np.array([np.nan])
                    )
                    est, lo, hi = _boot_mean_err95(per_seed, seed=130 + ri_k * 11 + ni)
                    ms.append(est)
                    lo_e.append(lo)
                    hi_e.append(hi)
                ax.errorbar(
                    u_n, ms, yerr=[lo_e, hi_e], fmt="--", color=col, lw=1.4, capsize=2,
                    label=ref_name,
                )

    if len(u_n) > 1:
        ax.set_xscale("log")
        ax.set_xticks(u_n)
        ax.set_xticklabels([str(int(n)) for n in u_n])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Assembly size $N$")
    ax.set_ylabel(r"Mean $P_D$ ($\mathrm{CV}_g \leq 0.5$, 95% CI)")
    ax.set_title(r"A. Learned observers vs $\mathrm{O2}$ bound")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.2)

    # Panel B: Implementation gap Delta_I = P_D(O2) - P_D(learned) across N.
    ax = axes[1]
    io2 = obs_e5.index("O2")
    ax.axhspan(
        -eff_sesoi, eff_sesoi, color="#d9f0d3", alpha=0.55, label=f"SESOI ($\\pm{eff_sesoi:g}$)"
    )
    ax.axhline(0.0, color="#444444", ls=":", lw=1.0)
    for oname, col, fmt in [("L-GRU", "#386cb0", "s-"), ("L-SNN", "#d95f02", "^-")]:
        if oname not in obs_e5:
            continue
        oi = obs_e5.index(oname)
        means, lo_e, hi_e = [], [], []
        for ni, n_val in enumerate(u_n):
            m_n = n_neu == n_val
            per_seed = np.nanmean(pd5[m_n, io2, :] - pd5[m_n, oi, :], axis=0)
            est, lo, hi = _boot_mean_err95(per_seed, seed=90 + oi * 7 + ni)
            means.append(est)
            lo_e.append(lo)
            hi_e.append(hi)
        ax.errorbar(
            u_n,
            means,
            yerr=[lo_e, hi_e],
            fmt=fmt,
            color=col,
            lw=1.7,
            capsize=3,
            label=rf"$\Delta_I(\mathrm{{{oname}}})$",
        )
    if len(u_n) > 1:
        ax.set_xscale("log")
        ax.set_xticks(u_n)
        ax.set_xticklabels([str(int(n)) for n in u_n])
    ax.set_xlabel("Assembly size $N$")
    ax.set_ylabel(r"Implementation gap $\mathrm{O2} - \mathrm{learned}$ (95% CI)")
    ax.set_title("B. Learned implementation gap")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    # Panel C: Shared-bin L-SNN learned DCLS delays + init reference + movement/dispersion summary.
    ax = axes[2]
    delays_ms = np.asarray(e5["lsnn_delays_ms"].values, dtype=np.float64)
    n_branches = delays_ms.shape[1]
    b_cols = ["#1b9e77", "#d95f02", "#7570b3"]
    hi_d = max(5.0, float(np.ceil(max(50.0, float(np.nanmax(delays_ms))))))
    bins = np.linspace(0.0, hi_d, 17)
    for bi in range(n_branches):
        std_b = float(np.std(delays_ms[:, bi]))
        ax.hist(
            delays_ms[:, bi],
            bins=bins,
            alpha=0.55,
            color=b_cols[bi % len(b_cols)],
            edgecolor="white",
            label=f"Branch {bi} (med={float(np.median(delays_ms[:, bi])):.1f}, SD={std_b:.1f} ms)",
        )
    ann_lines: list[str] = []
    if "lsnn_init_delays_ms" in e5:
        init_d = np.asarray(e5["lsnn_init_delays_ms"].values, dtype=np.float64)
        init_med = float(np.nanmedian(init_d))
        ax.axvline(
            init_med, color="#333333", ls="--", lw=1.2, label=f"Init med ({init_med:.1f} ms)"
        )
    if "lsnn_delay_shift_ms" in e5:
        shift_abs = np.abs(np.asarray(e5["lsnn_delay_shift_ms"].values, dtype=np.float64))
        ann_lines.append(f"Mean $|d-d_0|$: {float(np.mean(shift_abs)):.2f} ms")
    if n_branches >= 2:
        abs_off = np.abs(delays_ms[:, 1] - delays_ms[:, 0])
        ann_lines.append(f"Mean $|d_1-d_0|$: {float(np.mean(abs_off)):.2f} ms")
    if ann_lines:
        ax.text(
            0.97,
            0.96,
            "\n".join(ann_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92, "ec": "#ccc"},
        )
    ax.set_xlabel("Learned causal delay (ms)")
    ax.set_ylabel("Channel count")
    ax.set_title("C. L-SNN learned DCLS delay structure")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(
        loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd",
        fontsize=7.2,
    )

    phase_lbl = e5.attrs.get("phase", "eval")
    fig.suptitle(f"F6. Learned observers & delay structure ({phase_lbl})", fontsize=11, y=1.02)
    _save_fig(fig, output_pdf, output_png)


def plot_f7_realdata(
    partb_zarr: Path,
    output_pdf: Path,
    *,
    parta_zarr: Path | None = None,
    output_png: Path | None = None,
) -> None:
    """Plot F7 real-data validation: params, readable fraction vs dither, and extrapolation."""
    _apply_style()
    ds = load_results_zarr(partb_zarr)
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5), dpi=200)

    # Panel A: Unbiased Part A random-sample CV_g (when supplied) & Part B evaluated pairs + tau_g.
    ax = axes[0]
    cv_b = np.asarray(ds["hmm_fit_cv_g"].values, dtype=np.float64)
    cv_b_fin = cv_b[np.isfinite(cv_b)]
    tg_b = np.asarray(ds["hmm_fit_tau_g_ms"].values, dtype=np.float64)
    tg_b_ident = tg_b[np.isfinite(tg_b) & (cv_b >= 0.10)]
    bins_cv = np.linspace(0.0, max(0.8, float(np.nanmax(cv_b_fin)) if cv_b_fin.size else 0.8), 16)
    ann_a: list[str] = []

    if parta_zarr is not None and Path(parta_zarr).exists():
        ds_a = load_results_zarr(parta_zarr)
        rand_m = np.asarray(ds_a["fit_in_random_sample"].values, dtype=np.bool_)
        cv_a = np.asarray(ds_a["hmm_null_cv_g"].values[rand_m], dtype=np.float64)
        cv_a_fin = cv_a[np.isfinite(cv_a)]
        tg_a = np.asarray(ds_a["hmm_null_tau_g_ms"].values[rand_m], dtype=np.float64)
        tg_a_id = tg_a[np.isfinite(tg_a) & (cv_a >= 0.10)]
        if cv_a_fin.size > 0:
            ax.hist(
                cv_a_fin,
                bins=bins_cv,
                density=True,
                color="#9ecae1",
                alpha=0.70,
                edgecolor="white",
                label=f"Part A random (n={cv_a_fin.size}, med={float(np.median(cv_a_fin)):.2f})",
            )
        if tg_a_id.size > 0:
            ann_a.append(f"Part A med $\\tau_g$: {float(np.median(tg_a_id)):.0f} ms")
    if cv_b_fin.size > 0:
        ax.hist(
            cv_b_fin,
            bins=bins_cv,
            density=parta_zarr is not None and Path(parta_zarr).exists(),
            color="#386cb0",
            alpha=0.65,
            edgecolor="white",
            label=f"Part B eval pairs (n={cv_b_fin.size}, med={float(np.median(cv_b_fin)):.2f})",
        )
    if tg_b_ident.size > 0:
        ann_a.append(f"Part B med $\\tau_g$: {float(np.median(tg_b_ident)):.0f} ms")
    if ann_a:
        ax.text(
            0.97,
            0.62,
            "\n".join(ann_a),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92, "ec": "#ccc"},
        )
    ax.axvline(0.5, color="#b2182b", ls="--", lw=1.3, label="Realistic bound ($0.5$)")
    ax.set_xlabel(r"Fitted gain variability $\mathrm{CV}_g$")
    ax.set_ylabel(
        "Density" if (parta_zarr is not None and Path(parta_zarr).exists()) else "Evaluated pairs"
    )
    ax.set_title(r"A. Empirical gain variability ($\mathrm{CV}_g, \tau_g$)")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.2)

    # Panel B: UE readable fraction (O2f & fixed C-S) vs dithered chance with paired-diff CI.
    ax = axes[1]
    o2_r = np.asarray(ds["o2f_readable_fraction"].values, dtype=np.float64)
    o2_d = np.asarray(ds["o2f_dither_chance_fraction"].values, dtype=np.float64)
    cs_r = np.asarray(ds["cs_readable_fraction"].values, dtype=np.float64)
    cs_d = np.asarray(ds["cs_dither_chance_fraction"].values, dtype=np.float64)
    n_ues = np.asarray(ds["n_ues_heldout"].values, dtype=np.int64)
    n_pairs_ue = int(np.sum(n_ues > 0))
    n_ues_tot = int(np.sum(n_ues))

    bars = [
        ("O2f\n(real)", o2_r, "#1b9e77"),
        ("O2f\n(dither)", o2_d, "#a6dba0"),
        ("C-S\n(real)", cs_r, "#d95f02"),
        ("C-S\n(dither)", cs_d, "#fdb863"),
    ]
    x_pos = np.arange(len(bars))
    for xi, (_, vals, col) in enumerate(bars):
        est, lo, hi = _boot_mean_err95(vals, seed=110 + xi)
        if np.isfinite(est):
            ax.bar(xi, est, yerr=[[lo], [hi]], capsize=4, color=col, edgecolor="white", width=0.62)
    d_o2, d_o2_lo, d_o2_hi = _boot_mean_err95(o2_r - o2_d, seed=140)
    d_cs, d_cs_lo, d_cs_hi = _boot_mean_err95(cs_r - cs_d, seed=141)
    ann_b = [f"Pairs w/ UEs: {n_pairs_ue}, UEs: {n_ues_tot}"]
    if np.isfinite(d_o2):
        ann_b.append(f"O2f $\\Delta$: {d_o2:+.3f} [{d_o2 - d_o2_lo:+.3f}, {d_o2 + d_o2_hi:+.3f}]")
    if np.isfinite(d_cs):
        ann_b.append(f"C-S $\\Delta$: {d_cs:+.3f} [{d_cs - d_cs_lo:+.3f}, {d_cs + d_cs_hi:+.3f}]")
    ax.text(
        0.97,
        0.96,
        "\n".join(ann_b),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92, "ec": "#ccc"},
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(r"Fraction of UEs detected within $[0, L^\ast]$")
    ax.set_title("B. Single-trial UE readable fraction (95% CI)")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")

    # Panel C: Exploratory minimal-N assembly extrapolation (SIP phi=1.0 & MIP phi=0.6).
    ax = axes[2]
    cutoff = float(ds.attrs.get("unreadable_pd_threshold", 0.5))
    n_ex = np.asarray(ds.coords["extrap_n"].values, dtype=np.int64)
    pd_ex = np.asarray(ds["extrap_o2_pd_mean"].values, dtype=np.float64)
    lo_ex = np.asarray(ds["extrap_o2_pd_ci95_low"].values, dtype=np.float64)
    hi_ex = np.asarray(ds["extrap_o2_pd_ci95_high"].values, dtype=np.float64)
    ax.errorbar(
        n_ex,
        pd_ex,
        yerr=[np.maximum(0.0, pd_ex - lo_ex), np.maximum(0.0, hi_ex - pd_ex)],
        fmt="o-",
        color="#7570b3",
        lw=2.0,
        capsize=3,
        label=r"SIP ($\phi=1.0$) $\mathrm{O2}$ $P_D$",
    )
    if "extrap_mip_o2_pd_mean" in ds:
        pd_m = np.asarray(ds["extrap_mip_o2_pd_mean"].values, dtype=np.float64)
        lo_m = np.asarray(ds["extrap_mip_o2_pd_ci95_low"].values, dtype=np.float64)
        hi_m = np.asarray(ds["extrap_mip_o2_pd_ci95_high"].values, dtype=np.float64)
        ax.errorbar(
            n_ex,
            pd_m,
            yerr=[np.maximum(0.0, pd_m - lo_m), np.maximum(0.0, hi_m - pd_m)],
            fmt="s--",
            color="#d95f02",
            lw=1.8,
            capsize=3,
            label=r"MIP ($\phi=0.6$) $\mathrm{O2}$ $P_D$",
        )
    ax.axhline(cutoff, color="#b2182b", ls="--", lw=1.2, label=f"Cutoff ($P_D={cutoff:g}$)")
    n_min_sip = int(ds.attrs.get("n_min_readable_exploratory", -1))
    if n_min_sip > 0:
        ax.axvline(
            n_min_sip,
            color="#7570b3",
            ls=":",
            lw=1.2,
            label=f"$N_{{\\min}}^{{\\mathrm{{SIP}}}}={n_min_sip}$",
        )
    n_min_mip = int(ds.attrs.get("n_min_readable_mip_exploratory", -1))
    if n_min_mip > 0:
        ax.axvline(
            n_min_mip,
            color="#d95f02",
            ls=":",
            lw=1.2,
            label=f"$N_{{\\min}}^{{\\mathrm{{MIP}}}}={n_min_mip}$",
        )
    if len(n_ex) > 1:
        ax.set_xscale("log")
        ax.set_xticks(n_ex)
        ax.set_xticklabels([str(int(v)) for v in n_ex])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Extrapolated assembly size $N$")
    ax.set_ylabel(r"Simulated $\mathrm{O2}$ $P_D$ (95% CI)")
    ax.set_title("C. EXPLORATORY assembly extrapolation")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.2)

    sid = ds.attrs.get("session_id", "")
    fig.suptitle(f"F7. Real-data Part B validation ({sid})", fontsize=11, y=1.02)
    _save_fig(fig, output_pdf, output_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate readsync figures.")
    parser.add_argument(
        "figure",
        choices=[
            "f1",
            "t1",
            "t2",
            "t7",
            "parta_params",
            "parta_ppc",
            "f2",
            "f3",
            "f4",
            "f5",
            "f6",
            "f7",
        ],
        help="Figure target to build.",
    )
    parser.add_argument("--pdf", type=Path, required=True, help="Output PDF path.")
    parser.add_argument("--png", type=Path, default=None, help="Optional output PNG path.")
    parser.add_argument("--n-seeds", type=int, default=20, help="Number of dev replicate seeds.")
    parser.add_argument(
        "--fit-zarr",
        type=Path,
        default=Path("results/realdata/partA_fit.zarr"),
        help="Input Part A fit Zarr store for real-data diagnostic figures.",
    )
    parser.add_argument("--e1-zarr", type=Path, default=Path("results/confirmatory/e1_theory.zarr"))
    parser.add_argument(
        "--e2-zarr", type=Path, default=Path("results/confirmatory/e2_readability.zarr")
    )
    parser.add_argument(
        "--e3-zarr", type=Path, default=Path("results/confirmatory/e3_confound_lags.zarr")
    )
    parser.add_argument(
        "--e4-zarr", type=Path, default=Path("results/confirmatory/e4_circuits.zarr")
    )
    parser.add_argument(
        "--e5-zarr", type=Path, default=Path("results/confirmatory/e5_learned.zarr")
    )
    parser.add_argument(
        "--parta-zarr", type=Path, default=None, help="Optional Part A Zarr for F7 Panel A."
    )
    parser.add_argument(
        "--partb-zarr", type=Path, default=Path("results/realdata/partB_eval.zarr")
    )
    parser.add_argument("--sesoi-pd", type=float, default=None)
    parser.add_argument("--uea-power-threshold", type=float, default=0.8)
    parser.add_argument("--unreadable-pd-threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.figure == "f1":
        plot_f1_schematic(args.pdf, output_png=args.png)
    elif args.figure == "t1":
        plot_t1_verification(args.pdf, output_png=args.png, n_seeds=args.n_seeds)
    elif args.figure == "t2":
        plot_t2_verification(args.pdf, output_png=args.png, n_seeds=min(args.n_seeds, 12))
    elif args.figure == "t7":
        plot_t7_verification(args.pdf, output_png=args.png, n_seeds=min(args.n_seeds, 8))
    elif args.figure == "parta_params":
        plot_realdata_parta_params(args.fit_zarr, args.pdf, output_png=args.png)
    elif args.figure == "parta_ppc":
        plot_realdata_parta_ppc(args.fit_zarr, args.pdf, output_png=args.png)
    elif args.figure == "f2":
        plot_f2_theory_vs_simulation(args.e1_zarr, args.e2_zarr, args.pdf, output_png=args.png)
    elif args.figure == "f3":
        plot_f3_readability_map(
            args.e2_zarr,
            args.pdf,
            output_png=args.png,
            uea_power_threshold=args.uea_power_threshold,
            unreadable_pd_threshold=args.unreadable_pd_threshold,
        )
    elif args.figure == "f4":
        plot_f4_gap_decomposition(
            args.e2_zarr,
            args.e3_zarr,
            args.pdf,
            output_png=args.png,
            sesoi_pd=0.05 if args.sesoi_pd is None else args.sesoi_pd,
        )
    elif args.figure == "f5":
        plot_f5_circuit_tradeoff(args.e4_zarr, args.pdf, output_png=args.png)
    elif args.figure == "f6":
        plot_f6_learned_observers(
            args.e5_zarr,
            args.pdf,
            e2_zarr=args.e2_zarr,
            output_png=args.png,
            sesoi_pd=args.sesoi_pd,
        )
    elif args.figure == "f7":
        plot_f7_realdata(
            args.partb_zarr, args.pdf, parta_zarr=args.parta_zarr, output_png=args.png
        )


if __name__ == "__main__":
    main()
