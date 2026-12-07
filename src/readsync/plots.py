"""Reproducible verification figure generation for `readsync`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch

from readsync.generate import generate_batch
from readsync.oracle import count_binned_coincidences
from readsync.seeds import make_rngs
from readsync.theory import (
    episode_pairwise_bin_rate_hz,
    gain_moment,
    uea_trial_by_trial_inflation_pair,
)
from readsync.types import Condition, GenParams

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _bootstrap_mean_ci95(
    values: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return `(mean, lower_err, upper_err)` for a 95% percentile bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    mean = float(np.mean(arr))
    if arr.size <= 1:
        return mean, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = (float(v) for v in np.quantile(boot_means, [0.025, 0.975]))
    return mean, max(0.0, mean - lo), max(0.0, hi - mean)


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
            m, lo_e, hi_e = _bootstrap_mean_ci95(np.asarray(ratios), seed=100 + idx)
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
        m, lo_e, hi_e = _bootstrap_mean_ci95(np.asarray(ratios), seed=200 + k_idx)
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
        mp, lop, hip = _bootstrap_mean_ci95(np.asarray(pair_rates), seed=300 + k_idx)
        mr, lor, hir = _bootstrap_mean_ci95(np.asarray(s1_rates), seed=400 + k_idx)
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

    fig.tight_layout(w_pad=2.0)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate readsync verification figures.")
    parser.add_argument("figure", choices=["t1"], help="Figure target to build.")
    parser.add_argument("--pdf", type=Path, required=True, help="Output PDF path.")
    parser.add_argument("--png", type=Path, default=None, help="Optional output PNG path.")
    parser.add_argument("--n-seeds", type=int, default=20, help="Number of dev replicate seeds.")
    args = parser.parse_args()

    if args.figure == "t1":
        plot_t1_verification(args.pdf, output_png=args.png, n_seeds=args.n_seeds)


if __name__ == "__main__":
    main()
