"""Reproducible theory-vs-simulation verification figures for `readsync`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch

from readsync.generate import generate_batch, generate_from_params
from readsync.hmm import O2Observer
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
import matplotlib.pyplot as plt  # noqa: E402


def _boot_mean_err95(values: np.ndarray, *, seed: int = 0) -> tuple[float, float, float]:
    """Return ``(mean, lower_err, upper_err)`` via 95% percentile bootstrap CI."""
    ci = bootstrap_ci(values, confidence=0.95, n_resamples=2000, rng=np.random.default_rng(seed))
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
        fig.savefig(output_png, bbox_inches="tight")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate readsync verification figures.")
    parser.add_argument("figure", choices=["t1", "t2", "t7"], help="Figure target to build.")
    parser.add_argument("--pdf", type=Path, required=True, help="Output PDF path.")
    parser.add_argument("--png", type=Path, default=None, help="Optional output PNG path.")
    parser.add_argument("--n-seeds", type=int, default=20, help="Number of dev replicate seeds.")
    args = parser.parse_args()

    if args.figure == "t1":
        plot_t1_verification(args.pdf, output_png=args.png, n_seeds=args.n_seeds)
    elif args.figure == "t2":
        plot_t2_verification(args.pdf, output_png=args.png, n_seeds=min(args.n_seeds, 12))
    elif args.figure == "t7":
        plot_t7_verification(args.pdf, output_png=args.png, n_seeds=min(args.n_seeds, 8))


if __name__ == "__main__":
    main()
