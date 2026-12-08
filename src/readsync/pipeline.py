"""Phase-aware synthetic experiment runner, aggregation, power analysis, and compute benchmarks."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import gc
import json
import math
import multiprocessing
import os
import resource
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats
import torch
import xarray as xr

from readsync.circuits import CGCircuit, CSCircuit, CSGCircuit, DerivedCircuitParams
from readsync.generate import (
    BackgroundMode,
    GainMode,
    generate_batch,
    generate_from_params,
)
from readsync.hmm import (
    O1Observer,
    O2LagObserver,
    O2Observer,
    O2StarObserver,
)
from readsync.io import hash_canonical_object, load_results_zarr, save_results_zarr
from readsync.learned import (
    LearnedTrainingConfig,
    LSNNObserver,
    build_learned_observer,
    inspect_delay_structure,
    train_learned_observer,
)
from readsync.metrics import (
    AlarmMode,
    binwise_auc,
    calibrate_threshold,
    evaluate_alarms,
    evaluate_scores,
    extract_alarms,
    extract_spike_alarms,
    holm_correction,
    tost_equivalence,
)
from readsync.oracle import count_batch_pairwise_coincidences
from readsync.seeds import Phase, make_rngs
from readsync.theory import (
    delay_line_jitter_contamination,
    delay_line_pair_null_rate_hz,
    discretization_clipping_error,
    episode_readability_pd,
    gain_moment,
    lorden_far_upper_bound_hz,
    lorden_threshold_for_far,
    per_step_llr_exact,
    per_step_llr_softplus,
    scalar_log_odds_filter,
    single_event_readability_pd,
    uea_trial_by_trial_inflation_pair,
)
from readsync.types import (
    CircuitsObserverConfig,
    Condition,
    GenParams,
    GridConfig,
    ObserversConfig,
    SpikeBatch,
    Truth,
    expand_grid_conditions,
    load_grid_config,
    load_observers_config,
)
from readsync.uea import run_assembly_pairwise_uea, run_uea

# Worker-local configuration populated by pool initializer for multiprocessing.
_WORKER_CTX: dict[str, Any] = {}

# Clustered false alarms and threshold-estimation noise make a 10-seed null FAR check fail often for
# correct calibration; PC2 therefore uses its own larger seed set and a fixed relative tolerance.
PC2_N_SEEDS = 100
PC2_FAR_REL_TOL = 0.30



def _init_worker(ctx: dict[str, Any]) -> None:
    _WORKER_CTX.clear()
    _WORKER_CTX.update(ctx)
    torch.set_num_threads(int(ctx.get("torch_threads", 2)))


def _map_workers(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    *,
    workers: int,
    ctx: dict[str, Any],
    chunksize: int = 1,
    label: str = "",
) -> list[Any]:
    """Run ``fn`` across ``items`` using spawn-based worker processes with progress output."""
    total = len(items)
    if workers <= 1 or total <= 1:
        _init_worker(ctx)
        return [fn(item) for item in items]

    mp_ctx = multiprocessing.get_context("spawn")
    results: list[Any] = []
    t_start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp_ctx,
        initializer=_init_worker,
        initargs=(ctx,),
    ) as ex:
        for idx, res in enumerate(ex.map(fn, items, chunksize=chunksize), start=1):
            results.append(res)
            step = 1 if total <= 30 else max(1, min(10, total // 4 or 1))
            if label and (idx % step == 0 or idx == total):
                elapsed = time.perf_counter() - t_start
                print(f"[{label}] {idx}/{total} ({elapsed:.1f}s)", flush=True)
    return results


def _generate_seed_stacked(
    condition: Condition,
    phase: Phase,
    seeds: Sequence[int],
    *,
    stream: str,
    gain_mode: GainMode = "markov",
    jitter_sigma_s: float = 0.0,
    background_mode: BackgroundMode = "poisson",
    refractory_s: float = 0.002,
    gamma_shape: float = 3.0,
    gain_exponents: Sequence[float] | None = None,
) -> tuple[SpikeBatch, Truth]:
    """Generate per-seed batches deterministically and stack along the trial axis."""
    batches: list[torch.Tensor] = []
    s_list: list[torch.Tensor] = []
    z_list: list[torch.Tensor] = []
    e_list: list[torch.Tensor] = []
    cond_hash = condition.condition_hash()

    for seed in seeds:
        rngs = make_rngs(phase, cond_hash, int(seed), stream=stream)
        b, tr = generate_batch(
            condition,
            rngs,
            gain_mode=gain_mode,
            jitter_sigma_s=jitter_sigma_s,
            background_mode=background_mode,
            refractory_s=refractory_s,
            gamma_shape=gamma_shape,
            gain_exponents=gain_exponents,
        )
        batches.append(b.x)
        s_list.append(tr.S)
        z_list.append(tr.Z)
        e_list.append(tr.event_mask)

    return (
        SpikeBatch(x=torch.cat(batches, dim=0), dt=condition.gen_params.dt),
        Truth(
            S=torch.cat(s_list, dim=0),
            Z=torch.cat(z_list, dim=0),
            event_mask=torch.cat(e_list, dim=0),
        ),
    )


def _shift_lag_scores(scores: torch.Tensor, lag_steps: int) -> torch.Tensor:
    """Shift fixed-lag score ``P(S_t=1|x_{1:t+L})`` to its causal decision time ``t+L``."""
    if lag_steps <= 0:
        return scores
    out = torch.full_like(scores, -math.inf)
    if lag_steps < scores.shape[1]:
        out[:, lag_steps:] = scores[:, :-lag_steps]
    return out


def _evaluate_per_seed_scores(
    scores: torch.Tensor,
    truth: Truth,
    threshold: float,
    *,
    n_seeds: int,
    n_trials_per_seed: int,
    dt: float,
    refractory_s: float,
    latency_budget_s: float,
    pre_window_s: float,
    alarm_mode: AlarmMode = "exceedance",
    spiking: bool = False,
    auc_scores: torch.Tensor | None = None,
    auc_lag_steps: int = 0,
) -> dict[str, np.ndarray]:
    """Compute per-seed detection metrics and bin-wise AUC from stacked score tensors."""
    total_rows, n_steps = scores.shape
    if total_rows != n_seeds * n_trials_per_seed:
        raise ValueError(
            f"Expected {n_seeds * n_trials_per_seed} rows, got {total_rows}"
        )

    sc_3d = scores.detach().cpu().reshape(n_seeds, n_trials_per_seed, n_steps)
    auc_3d = (
        sc_3d
        if auc_scores is None
        else auc_scores.detach().cpu().reshape(n_seeds, n_trials_per_seed, n_steps)
    )
    s_3d = truth.S.detach().cpu().reshape(n_seeds, n_trials_per_seed, n_steps)

    p_d = np.empty(n_seeds, dtype=np.float64)
    far_hz = np.empty(n_seeds, dtype=np.float64)
    n_episodes = np.empty(n_seeds, dtype=np.int64)
    n_hits = np.empty(n_seeds, dtype=np.int64)
    n_fa = np.empty(n_seeds, dtype=np.int64)
    lat_med = np.empty(n_seeds, dtype=np.float64)
    auc_val = np.empty(n_seeds, dtype=np.float64)

    for i in range(n_seeds):
        sc_i = sc_3d[i]
        s_i = s_3d[i]
        if spiking:
            alarms = extract_spike_alarms(sc_i, dt=dt, refractory_s=refractory_s)
            m = evaluate_alarms(
                alarms,
                s_i,
                dt=dt,
                threshold=threshold,
                latency_budget_s=latency_budget_s,
                pre_window_s=pre_window_s,
                include_initial_episode=False,
            )
        else:
            m = evaluate_scores(
                sc_i,
                s_i,
                threshold,
                dt=dt,
                refractory_s=refractory_s,
                latency_budget_s=latency_budget_s,
                pre_window_s=pre_window_s,
                alarm_mode=alarm_mode,
                include_initial_episode=False,
            )
        p_d[i] = m.p_d
        far_hz[i] = m.far_hz
        n_episodes[i] = m.n_episodes
        n_hits[i] = m.n_hits
        n_fa[i] = m.n_false_alarms
        lat_med[i] = m.median_latency_s
        if auc_lag_steps > 0 and auc_lag_steps < n_steps:
            auc_val[i] = binwise_auc(auc_3d[i, :, auc_lag_steps:], s_i[:, :-auc_lag_steps])
        else:
            auc_val[i] = binwise_auc(auc_3d[i], s_i)

    return {
        "p_d": p_d,
        "far_achieved": far_hz,
        "n_episodes": n_episodes,
        "n_hits": n_hits,
        "n_false_alarms": n_fa,
        "latency_median_s": lat_med,
        "auc_binwise": auc_val,
    }


def _build_circuit(
    name: str,
    condition: Condition,
    circ_cfg: CircuitsObserverConfig,
    *,
    mode: str,
    parameterization: str,
    target_far_hz: float,
    refractory_s: float,
    rng: np.random.Generator | None = None,
) -> CSCircuit | CGCircuit | CSGCircuit:
    if name == "C-S":
        return CSCircuit(
            condition,
            mode=mode,  # type: ignore[arg-type]
            parameterization=parameterization,  # type: ignore[arg-type]
            tau_eps_s=circ_cfg.cs_tau_eps_s,
            delay_step_s=circ_cfg.cs_delay_step_s,
            n_null_copies=circ_cfg.cs_n_null_copies,
            stagger_groups=circ_cfg.cs_stagger_groups,  # type: ignore[arg-type]
            target_far_hz=target_far_hz,
            refractory_s=refractory_s,
            rng=rng,
        )
    if name == "C-G":
        return CGCircuit(
            condition,
            mode=mode,  # type: ignore[arg-type]
            parameterization=parameterization,  # type: ignore[arg-type]
            tau_rate_trace_s=circ_cfg.cg_tau_rate_trace_s,
            target_far_hz=target_far_hz,
            refractory_s=refractory_s,
            rng=rng,
        )
    if name == "C-SG":
        return CSGCircuit(
            condition,
            mode=mode,  # type: ignore[arg-type]
            parameterization=parameterization,  # type: ignore[arg-type]
            tau_eps_s=circ_cfg.csg_tau_eps_s,
            delay_step_s=circ_cfg.csg_delay_step_s,
            n_null_copies=circ_cfg.csg_n_null_copies,
            stagger_groups=circ_cfg.csg_stagger_groups,  # type: ignore[arg-type]
            tau_rate_trace_s=circ_cfg.csg_tau_rate_trace_s,
            target_far_hz=target_far_hz,
            refractory_s=refractory_s,
            rng=rng,
        )
    raise ValueError(f"Unknown circuit family: {name!r}")


def _is_hmm_observer(obs_name: str) -> bool:
    return obs_name in ("O1", "O2", "O2*") or obs_name.startswith("O2-L(")


def _observer_lag_steps(obs_name: str, dt: float) -> int:
    if not obs_name.startswith("O2-L("):
        return 0
    lag_ms = float(obs_name[len("O2-L(") : -len("ms)")])
    return max(0, round((lag_ms / 1000.0) / dt))


_SCORE_CHUNK_ELEMENTS = 15_000_000


def _ensure_phase_execution_allowed(
    grid_cfg: GridConfig, *, allow_unfrozen: bool = False
) -> None:
    """Block confirmatory runs unless ``status == 'frozen'`` or overridden."""
    if grid_cfg.phase == "confirmatory" and grid_cfg.status != "frozen" and not allow_unfrozen:
        raise RuntimeError(
            f"Refusing confirmatory execution with grid status={grid_cfg.status!r}; "
            "confirmatory configs must have status='frozen'."
        )


def _chunk_spike_batch(
    batch: SpikeBatch,
    truth: Truth | None = None,
    *,
    max_chunk_elements: int = _SCORE_CHUNK_ELEMENTS,
) -> list[tuple[SpikeBatch, Truth | None]]:
    total_elems = batch.n_trials * batch.n_neurons * batch.n_steps
    if batch.n_trials <= 1 or total_elems <= max_chunk_elements:
        return [(batch, truth)]
    per_trial = max(1, batch.n_neurons * batch.n_steps)
    chunk_trials = max(1, min(batch.n_trials, max_chunk_elements // per_trial))
    chunks: list[tuple[SpikeBatch, Truth | None]] = []
    for start in range(0, batch.n_trials, chunk_trials):
        end = min(batch.n_trials, start + chunk_trials)
        b_c = SpikeBatch(x=batch.x[start:end], dt=batch.dt, t0=batch.t0)
        t_c = (
            Truth(
                S=truth.S[start:end],
                Z=truth.Z[start:end],
                event_mask=truth.event_mask[start:end],
            )
            if truth is not None
            else None
        )
        chunks.append((b_c, t_c))
    return chunks


def _score_circuit_chunked(
    obs: CSCircuit | CGCircuit | CSGCircuit,
    batch: SpikeBatch,
    *,
    max_chunk_elements: int = _SCORE_CHUNK_ELEMENTS,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Score a circuit in trial-axis chunks to bound memory on large-N sweeps."""
    chunks = _chunk_spike_batch(batch, max_chunk_elements=max_chunk_elements)
    if len(chunks) == 1:
        sc = obs.score(batch)
        return sc, obs.last_u_o_
    sc_parts: list[torch.Tensor] = []
    u_parts: list[torch.Tensor] = []
    for b_c, _ in chunks:
        sc_parts.append(obs.score(b_c))
        if obs.last_u_o_ is not None:
            u_parts.append(obs.last_u_o_)
    u_cat = torch.cat(u_parts, dim=0) if len(u_parts) == len(sc_parts) else None
    return torch.cat(sc_parts, dim=0), u_cat


def _score_observer_raw_single(
    obs_name: str,
    condition: Condition,
    batch: SpikeBatch,
    *,
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    truth: Truth | None = None,
) -> torch.Tensor:
    """Score a non-spiking observer directly on a single batch chunk."""
    ev_cfg = grid_cfg.evaluation
    if _is_hmm_observer(obs_name):
        if obs_name == "O1":
            return O1Observer.from_condition(condition).score(batch)
        if obs_name == "O2":
            return O2Observer.from_condition(condition).score(batch)
        if obs_name == "O2*":
            if truth is None:
                raise ValueError("O2* requires truth")
            return O2StarObserver.from_condition(condition).score(batch, Z=truth.Z)
        lag_ms = float(obs_name[len("O2-L(") : -len("ms)")])
        return O2LagObserver.from_condition(
            condition, lag_s=lag_ms / 1000.0, name=obs_name
        ).score(batch)

    fam, rest = obs_name.split("(", 1)
    param_mode, circ_mode = rest[:-1].split(",", 1)
    return _build_circuit(
        fam,
        condition,
        obs_cfg.circuits,
        mode=circ_mode,
        parameterization=param_mode,
        target_far_hz=ev_cfg.target_far_hz,
        refractory_s=ev_cfg.refractory_s,
    ).score(batch)


def _score_observer_raw(
    obs_name: str,
    condition: Condition,
    batch: SpikeBatch,
    *,
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    truth: Truth | None = None,
    max_chunk_elements: int = _SCORE_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """Score a non-spiking observer, chunking along the trial axis on large N/T batches."""
    chunks = _chunk_spike_batch(batch, truth, max_chunk_elements=max_chunk_elements)
    if len(chunks) == 1:
        return _score_observer_raw_single(
            obs_name, condition, batch, grid_cfg=grid_cfg, obs_cfg=obs_cfg, truth=truth
        )
    return torch.cat(
        [
            _score_observer_raw_single(
                obs_name, condition, b_c, grid_cfg=grid_cfg, obs_cfg=obs_cfg, truth=t_c
            )
            for b_c, t_c in chunks
        ],
        dim=0,
    )


def _eval_observer_on_pair(
    obs_name: str,
    condition: Condition,
    cal_batch: SpikeBatch,
    cal_truth: Truth,
    ev_batch: SpikeBatch,
    ev_truth: Truth,
    *,
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    train_batch: SpikeBatch | None = None,
    train_truth: Truth | None = None,
    tuned_cfg_cache: dict[str, DerivedCircuitParams] | None = None,
    return_eval_scores: bool = False,
    n_eval_seeds: int | None = None,
) -> dict[str, Any]:
    """Calibrate and evaluate a single observer on paired calibration/evaluation batches."""
    ev_cfg = grid_cfg.evaluation
    dt = condition.gen_params.dt
    n_eval = len(grid_cfg.seeds.eval_seeds()) if n_eval_seeds is None else int(n_eval_seeds)
    n_trials_per_seed = condition.n_trials
    eval_seed0 = int(grid_cfg.seeds.eval_seeds()[0])
    cal_seed0 = int(grid_cfg.seeds.calibration_seeds()[0])
    cond_hash = condition.condition_hash()

    if _is_hmm_observer(obs_name):
        sc_cal_raw = _score_observer_raw(
            obs_name,
            condition,
            cal_batch,
            grid_cfg=grid_cfg,
            obs_cfg=obs_cfg,
            truth=cal_truth,
        )
        sc_ev_raw = _score_observer_raw(
            obs_name,
            condition,
            ev_batch,
            grid_cfg=grid_cfg,
            obs_cfg=obs_cfg,
            truth=ev_truth,
        )
        lag_steps = _observer_lag_steps(obs_name, dt)
        # Fixed-lag O2-L(L) issues its decision about t at wall-clock time t+L for online detection.
        sc_cal = _shift_lag_scores(sc_cal_raw, lag_steps)
        sc_ev = _shift_lag_scores(sc_ev_raw, lag_steps)
        spiking = False
        auc_sc = sc_ev_raw
    else:
        fam, rest = obs_name.split("(", 1)
        param_mode, circ_mode = rest[:-1].split(",", 1)
        rng_sp = (
            make_rngs(
                grid_cfg.phase, cond_hash, eval_seed0, stream=f"{obs_name}:eval_spike"
            ).numpy_rng
            if circ_mode == "spiking"
            else None
        )
        obs = _build_circuit(
            fam,
            condition,
            obs_cfg.circuits,
            mode=circ_mode,
            parameterization=param_mode,
            target_far_hz=ev_cfg.target_far_hz,
            refractory_s=ev_cfg.refractory_s,
            rng=rng_sp,
        )
        if param_mode == "tuned":
            if tuned_cfg_cache is not None and fam in tuned_cfg_cache:
                obs.cfg = DerivedCircuitParams(**tuned_cfg_cache[fam].__dict__)
            else:
                if train_batch is None or train_truth is None:
                    raise ValueError(f"{obs_name} requires train_batch and train_truth")
                obs.fit(train_batch, train_truth)
                if tuned_cfg_cache is not None:
                    tuned_cfg_cache[fam] = DerivedCircuitParams(**obs.cfg.__dict__)

        if circ_mode == "spiking":
            cal_chunks = _chunk_spike_batch(cal_batch, cal_truth)
            cal_rng = make_rngs(
                grid_cfg.phase, cond_hash, cal_seed0, stream=f"{obs_name}:cal_spike"
            ).numpy_rng
            cal = obs.calibrate_spiking_threshold(
                cal_chunks,
                target_far_hz=ev_cfg.target_far_hz,
                refractory_s=ev_cfg.refractory_s,
                latency_budget_s=ev_cfg.latency_budget_s,
                pre_window_s=ev_cfg.pre_window_s,
                n_iter=12,
                rng=cal_rng,
                include_initial_episode=False,
            )
            sc_ev, u_ev = _score_circuit_chunked(obs, ev_batch)
            auc_sc = torch.sigmoid(u_ev) if u_ev is not None else sc_ev
            res = _evaluate_per_seed_scores(
                sc_ev,
                ev_truth,
                cal.threshold,
                n_seeds=n_eval,
                n_trials_per_seed=n_trials_per_seed,
                dt=dt,
                refractory_s=ev_cfg.refractory_s,
                latency_budget_s=ev_cfg.latency_budget_s,
                pre_window_s=ev_cfg.pre_window_s,
                alarm_mode=ev_cfg.alarm_mode,
                spiking=True,
                auc_scores=auc_sc,
            )
            res["threshold_calibrated"] = float(cal.threshold)
            if return_eval_scores:
                res["eval_scores"] = sc_ev
                res["eval_auc_scores"] = auc_sc
            return res

        sc_cal, _ = _score_circuit_chunked(obs, cal_batch)
        sc_ev, _ = _score_circuit_chunked(obs, ev_batch)
        spiking = False
        auc_sc = sc_ev

    cal = calibrate_threshold(
        sc_cal,
        cal_truth,
        dt=dt,
        target_far_hz=ev_cfg.target_far_hz,
        refractory_s=ev_cfg.refractory_s,
        latency_budget_s=ev_cfg.latency_budget_s,
        pre_window_s=ev_cfg.pre_window_s,
        alarm_mode=ev_cfg.alarm_mode,
        include_initial_episode=False,
    )
    res = _evaluate_per_seed_scores(
        sc_ev,
        ev_truth,
        cal.threshold,
        n_seeds=n_eval,
        n_trials_per_seed=n_trials_per_seed,
        dt=dt,
        refractory_s=ev_cfg.refractory_s,
        latency_budget_s=ev_cfg.latency_budget_s,
        pre_window_s=ev_cfg.pre_window_s,
        alarm_mode=ev_cfg.alarm_mode,
        spiking=spiking,
        auc_scores=auc_sc,
    )
    res["threshold_calibrated"] = float(cal.threshold)
    if return_eval_scores:
        res["eval_scores"] = sc_ev
        res["eval_auc_scores"] = auc_sc
    return res


def _evaluate_uea_on_condition(
    params: GenParams,
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    *,
    n_trials_list: Sequence[int] | None = None,
    gain_mode: GainMode = "markov",
    jitter_sigma_s: float = 0.0,
    background_mode: BackgroundMode = "poisson",
    refractory_s: float = 0.002,
    gamma_shape: float = 3.0,
    gain_exponents: Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate Bonferroni pairwise UEA power on the target lock window and pre-lock FPR."""
    eval_seeds = grid_cfg.seeds.eval_seeds()
    n_seeds = len(eval_seeds)
    methods = obs_cfg.uea.methods
    bin_widths = obs_cfg.uea.bin_widths_s
    lock_lo, lock_hi = grid_cfg.lock_window_s
    lock_mid = 0.5 * (lock_lo + lock_hi)
    trials_seq = (
        tuple(sorted({30, grid_cfg.trial_n_trials}))
        if n_trials_list is None
        else tuple(int(v) for v in n_trials_list)
    )

    shape = (len(methods), len(bin_widths), len(trials_seq), n_seeds)
    power = np.empty(shape, dtype=np.float64)
    fpr = np.empty(shape, dtype=np.float64)
    max_js = np.empty(shape, dtype=np.float64)
    n_ues = np.empty(shape, dtype=np.int64)

    for k_tr, n_tr in enumerate(trials_seq):
        ts_cond = Condition(
            name=(
                f"{grid_cfg.phase}_ts_N{params.n_neurons}_phi{params.phi:g}_nu{params.nu:g}"
                f"_lam{params.lambda_bar_tuple[0]:g}_cv{params.cv_g:g}"
                f"_tg{params.tau_g * 1000.0:g}_ts{params.tau_s * 1000.0:g}_ntr{n_tr}"
            ),
            regime="trial_structured",
            gen_params=params,
            duration_s=grid_cfg.trial_duration_s,
            n_trials=int(n_tr),
            lock_window_s=grid_cfg.lock_window_s,
            p_lock=grid_cfg.p_lock,
        )
        cond_hash = ts_cond.condition_hash()
        for s_idx, seed in enumerate(eval_seeds):
            rngs = make_rngs(grid_cfg.phase, cond_hash, int(seed), stream="eval")
            batch, _ = generate_batch(
                ts_cond,
                rngs,
                gain_mode=gain_mode,
                jitter_sigma_s=jitter_sigma_s,
                background_mode=background_mode,
                refractory_s=refractory_s,
                gamma_shape=gamma_shape,
                gain_exponents=gain_exponents,
            )
            for m_idx, method in enumerate(methods):
                for b_idx, wb in enumerate(bin_widths):
                    u_res = run_assembly_pairwise_uea(
                        batch,
                        method=method,  # type: ignore[arg-type]
                        bin_width_s=wb,
                        window_s=obs_cfg.uea.window_s,
                        step_s=obs_cfg.uea.step_s,
                        alpha=obs_cfg.uea.alpha,
                    )
                    w_start = u_res.window_starts_s
                    w_end = w_start + u_res.window_s
                    # Single pre-specified target window at lock_mid keeps null FPR <= alpha.
                    target_w = int(np.argmin(np.abs(w_start - lock_mid)))
                    pre_mask = w_end <= lock_lo + 1e-12
                    power[m_idx, b_idx, k_tr, s_idx] = float(u_res.significant_windows[target_w])
                    fpr[m_idx, b_idx, k_tr, s_idx] = (
                        float(np.mean(u_res.significant_windows[pre_mask]))
                        if np.any(pre_mask)
                        else math.nan
                    )
                    max_js[m_idx, b_idx, k_tr, s_idx] = float(u_res.joint_surprise[target_w])
                    n_ues[m_idx, b_idx, k_tr, s_idx] = u_res.n_unitary_events

    return {
        "uea_power": power,
        "uea_fpr": fpr,
        "uea_max_surprise": max_js,
        "uea_n_ues": n_ues,
    }


def _provenance_hash(grid_cfg: GridConfig, obs_cfg: ObserversConfig, block: str) -> str:
    return hash_canonical_object(
        {
            "block": block,
            "grid_hash": grid_cfg.config_hash(),
            "observers_hash": obs_cfg.config_hash(),
        }
    )


def _condition_coord_vars(
    conditions: Sequence[Condition],
) -> dict[str, tuple[tuple[str], np.ndarray]]:
    return {
        "n_neurons": (
            ("condition",),
            np.array([c.gen_params.n_neurons for c in conditions], dtype=np.int64),
        ),
        "phi": (("condition",), np.array([c.gen_params.phi for c in conditions], dtype=np.float64)),
        "nu_hz": (
            ("condition",),
            np.array([c.gen_params.nu for c in conditions], dtype=np.float64),
        ),
        "lambda_bar_hz": (
            ("condition",),
            np.array([c.gen_params.lambda_bar_tuple[0] for c in conditions], dtype=np.float64),
        ),
        "cv_g": (
            ("condition",),
            np.array([c.gen_params.cv_g for c in conditions], dtype=np.float64),
        ),
        "tau_g_ms": (
            ("condition",),
            np.array([c.gen_params.tau_g * 1000.0 for c in conditions], dtype=np.float64),
        ),
        "tau_s_ms": (
            ("condition",),
            np.array([c.gen_params.tau_s * 1000.0 for c in conditions], dtype=np.float64),
        ),
    }


# ---------------------------------------------------------------------------
# E1: Theory Validation (T1-T7) + Positive Controls (PC1-PC4)
# ---------------------------------------------------------------------------


def run_e1_theory(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    output_path: Path,
    *,
    allow_unfrozen: bool = False,
) -> Path:
    """Run E1 theory-vs-simulation checks (T1-T6) and process controls (PC1-PC3)."""
    _ensure_phase_execution_allowed(grid_cfg, allow_unfrozen=allow_unfrozen)
    phase = grid_cfg.phase
    eval_seeds = grid_cfg.seeds.eval_seeds()
    cal_seeds = grid_cfg.seeds.calibration_seeds()
    n_seeds = len(eval_seeds)

    # 1. T1: N-way and pairwise UEA inflation across cv_g and tau_g.
    short_mode = grid_cfg.ongoing_duration_s <= 5.0
    t1_n_vals = [2, 3] if short_mode else [2, 3, 4]
    t1_cv_vals = list(grid_cfg.cv_g)
    t1_tg_ms_vals = list(grid_cfg.tau_g_s)
    t1_pred_nway = np.zeros((len(t1_n_vals), len(t1_cv_vals)), dtype=np.float64)
    t1_emp_nway = np.zeros((len(t1_n_vals), len(t1_cv_vals), n_seeds), dtype=np.float64)
    t1_dur = 2.0 if short_mode else 20.0
    t1_ntr = 2 if short_mode else 15

    for ni, n_val in enumerate(t1_n_vals):
        for ci, cv_val in enumerate(t1_cv_vals):
            p = GenParams(
                n_neurons=n_val,
                phi=1.0,
                nu=0.0,
                lambda_bar=25.0 if n_val <= 3 else 35.0,
                cv_g=cv_val,
                tau_g=0.05,
                tau_s=0.3,
                dt=grid_cfg.dt_s,
                gain_state_probs=grid_cfg.gain_state_probs,
            )
            t1_pred_nway[ni, ci] = gain_moment(p, n_val)
            cond = Condition(
                name=f"e1_t1_N{n_val}_cv{cv_val:g}",
                regime="ongoing",
                gen_params=p,
                duration_s=t1_dur,
                n_trials=t1_ntr,
                onset_rate_hz=0.0,
            )
            base_prob = math.prod(r * p.dt for r in p.lambda_bar_tuple)
            for si, seed in enumerate(eval_seeds):
                b, _ = generate_batch(cond, make_rngs(phase, cond.condition_hash(), int(seed)))
                emp_prob = float(b.x.all(dim=1).to(torch.float64).mean().item())
                t1_emp_nway[ni, ci, si] = emp_prob / base_prob

    t1_pred_tbt = np.zeros((len(t1_cv_vals), len(t1_tg_ms_vals)), dtype=np.float64)
    t1_emp_tbt = np.zeros((len(t1_cv_vals), len(t1_tg_ms_vals), n_seeds), dtype=np.float64)
    for ci, cv_val in enumerate(t1_cv_vals):
        for ti, tg_s in enumerate(t1_tg_ms_vals):
            p2 = GenParams(
                n_neurons=2,
                phi=1.0,
                nu=0.0,
                lambda_bar=30.0,
                cv_g=cv_val,
                tau_g=tg_s,
                tau_s=0.3,
                dt=grid_cfg.dt_s,
                gain_state_probs=grid_cfg.gain_state_probs,
            )
            t1_pred_tbt[ci, ti] = uea_trial_by_trial_inflation_pair(p2, obs_cfg.uea.window_s)
            cond2 = Condition(
                name=f"e1_t1_tbt_cv{cv_val:g}_tg{tg_s * 1000.0:g}",
                regime="ongoing",
                gen_params=p2,
                duration_s=2.0 if short_mode else 10.0,
                n_trials=5 if short_mode else 40,
                onset_rate_hz=0.0,
            )
            for si, seed in enumerate(eval_seeds):
                b, _ = generate_batch(cond2, make_rngs(phase, cond2.condition_hash(), int(seed)))
                u = run_uea(
                    b,
                    method="analytic_trial_by_trial",
                    bin_width_s=grid_cfg.dt_s,
                    window_s=obs_cfg.uea.window_s,
                    step_s=obs_cfg.uea.window_s,
                    alpha=obs_cfg.uea.alpha,
                )
                t1_emp_tbt[ci, ti, si] = float(u.n_emp.sum() / max(1e-12, u.n_exp.sum()))

    # 2. T2: Delay-line null bias and jitter contamination.
    t2_deltas_ms = (
        np.array([0.0, 5.0, 25.0], dtype=np.float64)
        if short_mode
        else np.array([0.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0], dtype=np.float64)
    )
    t2_sigmas_ms = (
        np.array([0.0, 3.0], dtype=np.float64)
        if short_mode
        else np.array([0.0, 1.0, 3.0], dtype=np.float64)
    )
    p_t2 = GenParams(
        n_neurons=2,
        phi=1.0,
        nu=0.0,
        lambda_bar=30.0,
        cv_g=0.5,
        tau_g=0.10,
        tau_s=0.30,
        dt=grid_cfg.dt_s,
        gain_state_probs=grid_cfg.gain_state_probs,
    )
    w_c = 0.004
    t2_pred_null = np.array(
        [
            delay_line_pair_null_rate_hz(p_t2, w_c, float(d) / 1000.0, discrete_exact=True)
            for d in t2_deltas_ms
        ],
        dtype=np.float64,
    )
    t2_emp_null = np.zeros((len(t2_deltas_ms), n_seeds), dtype=np.float64)
    cond_t2 = Condition(
        name="e1_t2_bias",
        regime="ongoing",
        gen_params=p_t2,
        duration_s=2.0 if short_mode else 15.0,
        n_trials=5 if short_mode else 20,
        onset_rate_hz=0.0,
    )
    tot_s = cond_t2.n_trials * cond_t2.duration_s
    for si, seed in enumerate(eval_seeds):
        b, _ = generate_batch(cond_t2, make_rngs(phase, cond_t2.condition_hash(), int(seed)))
        for di, d_ms in enumerate(t2_deltas_ms):
            cnt = int(
                count_batch_pairwise_coincidences(
                    b, w_c, delays_s=[0.0, float(d_ms) / 1000.0]
                ).sum().item()
            )
            t2_emp_null[di, si] = cnt / tot_s

    dt_j = 0.0005
    w_eff_j = (2 * math.floor(0.5 * w_c / dt_j + 1e-9) + 1) * dt_j
    t2_pred_contam = np.zeros((len(t2_sigmas_ms), len(t2_deltas_ms)), dtype=np.float64)
    t2_emp_contam = np.zeros((len(t2_sigmas_ms), len(t2_deltas_ms), n_seeds), dtype=np.float64)
    p_sig_j = GenParams(
        n_neurons=2, phi=1.0, nu=2.0, lambda_bar=0.5, cv_g=0.0, tau_g=0.1, tau_s=10.0,
        dt=dt_j, rate_compensation=False,
    )
    p_null_j = GenParams(
        n_neurons=2, phi=1.0, nu=0.0, lambda_bar=0.5, cv_g=0.0, tau_g=0.1, tau_s=10.0,
        dt=dt_j, rate_compensation=False,
    )
    for gi, sig_ms in enumerate(t2_sigmas_ms):
        sig_s = float(sig_ms) / 1000.0
        for di, d_ms in enumerate(t2_deltas_ms):
            t2_pred_contam[gi, di] = delay_line_jitter_contamination(
                w_eff_j, float(d_ms) / 1000.0, sig_s
            )
        for si, seed in enumerate(eval_seeds):
            rng_j = make_rngs(phase, f"e1_t2_j_{sig_ms}", int(seed)).numpy_rng
            bs, ts = generate_from_params(
                p_sig_j,
                n_trials=4 if short_mode else 20,
                n_steps=2000 if short_mode else 10_000,
                rng=rng_j,
                p_s0=1.0,
                a_t=1.0,
                jitter_sigma_s=sig_s,
            )
            bn, _ = generate_from_params(
                p_null_j,
                n_trials=4 if short_mode else 20,
                n_steps=2000 if short_mode else 10_000,
                rng=rng_j,
                p_s0=1.0,
                a_t=1.0,
            )
            n_ev = max(1, int(ts.event_mask.sum().item()))
            for di, d_ms in enumerate(t2_deltas_ms):
                d_s = float(d_ms) / 1000.0
                c_sig = int(
                    count_batch_pairwise_coincidences(bs, w_c, delays_s=[0.0, d_s]).sum().item()
                )
                c_nul = int(
                    count_batch_pairwise_coincidences(bn, w_c, delays_s=[0.0, d_s]).sum().item()
                )
                t2_emp_contam[gi, di, si] = (c_sig - c_nul) / n_ev

    # 3. T3 softplus accuracy, T4 exact scalar recursion vs O2*, and T5 Lorden bound.
    p_t4 = GenParams(
        n_neurons=5, phi=0.6, nu=10.0, lambda_bar=20.0, cv_g=0.5, tau_g=0.1, tau_s=0.3
    )
    cond_t4 = Condition("e1_t4", "ongoing", p_t4, duration_s=5.0, n_trials=2, onset_rate_hz=0.5)
    b_t4, tr_t4 = _generate_seed_stacked(cond_t4, phase, eval_seeds[:3], stream="eval")
    o2s_lo = (
        O2StarObserver.from_condition(cond_t4, score_type="log_odds")
        .score(b_t4, truth=tr_t4)
        .numpy()
    )
    p_bg_lut = np.asarray(p_t4.gain_levels) * 20.0 * p_t4.dt
    p_step = p_bg_lut[tr_t4.Z.numpy()]
    k_step = b_t4.x.sum(dim=1).numpy()
    llr_t3 = per_step_llr_exact(k_step, p_step, p_t4.nu * p_t4.dt, p_t4.phi, p_t4.n_neurons)
    # T3 softplus regime check (q*phi << p): weak synchrony (nu=2 Hz, phi=0.5) at 20 Hz background.
    k_grid = np.arange(0, 6, dtype=np.float64)
    t3_ex = per_step_llr_exact(k_grid, 0.02, 0.002, 0.5, 5, rate_compensation=False)
    t3_sp = per_step_llr_softplus(k_grid, 0.02, 0.002, 0.5, 5, include_negative_drift=True)
    t3_softplus_max_err = float(np.max(np.abs(t3_ex - t3_sp)))
    a_val = float(cond_t4.onset_rate_hz or 0.5) * p_t4.dt
    b_val = p_t4.dt / p_t4.tau_s
    lam0 = math.log(a_val / b_val)
    lo_scalar = scalar_log_odds_filter(llr_t3, a_val, b_val, lam0)
    t4_max_abs_diff = float(np.max(np.abs(lo_scalar - o2s_lo)))

    p_null_t5 = GenParams(
        n_neurons=5, phi=0.6, nu=0.0, lambda_bar=20.0, cv_g=0.0, tau_g=0.1, tau_s=0.3
    )
    cond_t5 = Condition(
        "e1_t5", "ongoing", p_null_t5, duration_s=20.0, n_trials=1, onset_rate_hz=0.0
    )
    b_t5, _ = _generate_seed_stacked(cond_t5, phase, eval_seeds, stream="eval")
    llr_t5 = per_step_llr_exact(
        b_t5.x.sum(dim=1).numpy(), 20.0 * p_t4.dt, 10.0 * p_t4.dt, 0.6, 5
    )
    cusum = np.zeros_like(llr_t5)
    for t_step in range(llr_t5.shape[1]):
        prev = 0.0 if t_step == 0 else cusum[:, t_step - 1]
        cusum[:, t_step] = np.maximum(0.0, prev + llr_t5[:, t_step])
    h_t5 = lorden_threshold_for_far(1.0, p_t4.dt)
    t5_bound_hz = lorden_far_upper_bound_hz(h_t5, p_t4.dt)
    t5_emp_far_hz = float(
        extract_alarms(
            cusum, h_t5, dt=p_t4.dt, refractory_s=0.05, alarm_mode=grid_cfg.evaluation.alarm_mode
        ).sum()
    ) / (n_seeds * cond_t5.duration_s)

    # 4. T6 dt convergence across configured dt_convergence_s (default 1.0, 0.5, 0.25 ms).
    if grid_cfg.dt_convergence_s:
        cfg_dts_ms = np.array([v * 1000.0 for v in grid_cfg.dt_convergence_s], dtype=np.float64)
        t6_dts_ms = cfg_dts_ms[:2] if short_mode else cfg_dts_ms
    else:
        t6_dts_ms = (
            np.array([1.0, 0.5], dtype=np.float64)
            if short_mode
            else np.array([1.0, 0.5, 0.25], dtype=np.float64)
        )
    t6_obs_names = ["O2", "C-S(derived,rate)", "C-G(derived,rate)", "C-SG(derived,rate)"]
    t6_pd = np.zeros((len(t6_dts_ms), len(t6_obs_names), n_seeds), dtype=np.float64)
    t6_auc = np.zeros((len(t6_dts_ms), len(t6_obs_names), n_seeds), dtype=np.float64)
    t6_clip = np.zeros(len(t6_dts_ms), dtype=np.float64)
    for di, dt_ms in enumerate(t6_dts_ms):
        p_t6 = GenParams(
            n_neurons=4 if short_mode else 8,
            phi=0.6,
            nu=10.0,
            lambda_bar=20.0,
            cv_g=0.5,
            tau_g=0.1,
            tau_s=0.3,
            dt=float(dt_ms) / 1000.0,
            gain_state_probs=grid_cfg.gain_state_probs,
        )
        t6_clip[di] = discretization_clipping_error(p_t6)
        c_t6 = Condition(
            f"e1_t6_dt{dt_ms:g}",
            "ongoing",
            p_t6,
            duration_s=2.0 if short_mode else 30.0,
            n_trials=1,
            onset_rate_hz=0.5,
        )
        cal_b, cal_t = _generate_seed_stacked(c_t6, phase, cal_seeds, stream="calibration")
        ev_b, ev_t = _generate_seed_stacked(c_t6, phase, eval_seeds, stream="eval")
        for oi, o_name in enumerate(t6_obs_names):
            res = _eval_observer_on_pair(
                o_name, c_t6, cal_b, cal_t, ev_b, ev_t, grid_cfg=grid_cfg, obs_cfg=obs_cfg
            )
            t6_pd[di, oi] = res["p_d"]
            t6_auc[di, oi] = res["auc_binwise"]

    # 5. Positive controls PC1 (nominal + strong), PC2 (non-degenerate null), and PC3.
    pc_obs_names = [
        "O1", "O2", "O2*", "C-S(derived,rate)", "C-G(derived,rate)", "C-SG(derived,rate)"
    ]
    p_pc1 = GenParams(
        n_neurons=10, phi=1.0, nu=10.0, lambda_bar=20.0, cv_g=0.0, tau_g=0.1, tau_s=0.3,
        dt=grid_cfg.dt_s, gain_state_probs=grid_cfg.gain_state_probs,
    )
    pc1_arrival_ceiling = episode_readability_pd(
        p_pc1,
        target_far_hz=grid_cfg.evaluation.target_far_hz,
        latency_budget_s=grid_cfg.evaluation.latency_budget_s,
    )
    c_pc1 = Condition(
        "e1_pc1", "ongoing", p_pc1, duration_s=grid_cfg.ongoing_duration_s,
        n_trials=grid_cfg.ongoing_n_trials, onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
    )
    cal_b1, cal_t1 = _generate_seed_stacked(c_pc1, phase, cal_seeds, stream="calibration")
    ev_b1, ev_t1 = _generate_seed_stacked(c_pc1, phase, eval_seeds, stream="eval")
    pc1_pd = np.zeros((len(pc_obs_names), n_seeds), dtype=np.float64)
    for oi, o_name in enumerate(pc_obs_names):
        pc1_pd[oi] = _eval_observer_on_pair(
            o_name, c_pc1, cal_b1, cal_t1, ev_b1, ev_t1, grid_cfg=grid_cfg, obs_cfg=obs_cfg
        )["p_d"]

    # High-arrival strong signal where competing-risk arrival probability within L* exceeds 0.94.
    p_pc1_strong = GenParams(
        n_neurons=10, phi=1.0, nu=35.0, lambda_bar=40.0, cv_g=0.0, tau_g=0.1, tau_s=1.0,
        dt=grid_cfg.dt_s, gain_state_probs=grid_cfg.gain_state_probs,
    )
    c_pc1_strong = Condition(
        "e1_pc1_strong", "ongoing", p_pc1_strong, duration_s=grid_cfg.ongoing_duration_s,
        n_trials=grid_cfg.ongoing_n_trials, onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
    )
    cal_b1s, cal_t1s = _generate_seed_stacked(c_pc1_strong, phase, cal_seeds, stream="calibration")
    ev_b1s, ev_t1s = _generate_seed_stacked(c_pc1_strong, phase, eval_seeds, stream="eval")
    pc1_strong_pd = np.zeros((len(pc_obs_names), n_seeds), dtype=np.float64)
    for oi, o_name in enumerate(pc_obs_names):
        pc1_strong_pd[oi] = _eval_observer_on_pair(
            o_name, c_pc1_strong, cal_b1s, cal_t1s, ev_b1s, ev_t1s,
            grid_cfg=grid_cfg, obs_cfg=obs_cfg,
        )["p_d"]

    # PC2: generate null data (nu=0) and evaluate active observers configured with non-null model.
    p_pc2_data = GenParams(
        n_neurons=5, phi=1.0, nu=0.0, lambda_bar=20.0, cv_g=0.25, tau_g=0.1, tau_s=0.3,
        dt=grid_cfg.dt_s, gain_state_probs=grid_cfg.gain_state_probs,
    )
    p_pc2_model = GenParams(
        n_neurons=5, phi=0.6, nu=5.0, lambda_bar=20.0, cv_g=0.25, tau_g=0.1, tau_s=0.3,
        dt=grid_cfg.dt_s, gain_state_probs=grid_cfg.gain_state_probs,
    )
    c_pc2_data = Condition(
        "e1_pc2_null_data", "ongoing", p_pc2_data, duration_s=grid_cfg.ongoing_duration_s,
        n_trials=grid_cfg.ongoing_n_trials, onset_rate_hz=0.0,
    )
    c_pc2_model = Condition(
        "e1_pc2_model", "ongoing", p_pc2_model, duration_s=grid_cfg.ongoing_duration_s,
        n_trials=grid_cfg.ongoing_n_trials, onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
    )
    pc2_cal_seeds = tuple(
        range(grid_cfg.seeds.calibration_start, grid_cfg.seeds.calibration_start + PC2_N_SEEDS)
    )
    pc2_eval_seeds = tuple(
        range(grid_cfg.seeds.eval_start, grid_cfg.seeds.eval_start + PC2_N_SEEDS)
    )
    cal_b2, cal_t2 = _generate_seed_stacked(
        c_pc2_data, phase, pc2_cal_seeds, stream="calibration"
    )
    ev_b2, ev_t2 = _generate_seed_stacked(c_pc2_data, phase, pc2_eval_seeds, stream="eval")
    pc2_far = np.zeros((len(pc_obs_names), PC2_N_SEEDS), dtype=np.float64)
    for oi, o_name in enumerate(pc_obs_names):
        pc2_far[oi] = _eval_observer_on_pair(
            o_name, c_pc2_model, cal_b2, cal_t2, ev_b2, ev_t2, grid_cfg=grid_cfg, obs_cfg=obs_cfg,
            n_eval_seeds=PC2_N_SEEDS,
        )["far_achieved"]

    # PC2 UEA stationary null + PC3 cross-trial gain variability (T1 3-way inflation E[g^3]).
    p_pc3 = GenParams(
        n_neurons=3, phi=1.0, nu=0.0, lambda_bar=20.0, cv_g=0.5, tau_g=0.1, tau_s=0.3,
        dt=grid_cfg.dt_s, gain_state_probs=grid_cfg.gain_state_probs,
    )
    pc3_t1_pred_inflation = gain_moment(p_pc3, 3)
    p_pc2_stat = GenParams(
        n_neurons=3, phi=1.0, nu=0.0, lambda_bar=20.0, cv_g=0.0, tau_g=0.1, tau_s=0.3,
        dt=grid_cfg.dt_s, gain_state_probs=grid_cfg.gain_state_probs,
    )
    c_pc2_u = Condition(
        "e1_pc2_uea", "ongoing", p_pc2_stat, duration_s=1.0, n_trials=100, onset_rate_hz=0.0
    )
    c_pc3_u = Condition(
        "e1_pc3_uea", "ongoing", p_pc3, duration_s=1.0, n_trials=100, onset_rate_hz=0.0
    )
    pc2_uea_fpr = np.zeros((2, n_seeds), dtype=np.float64)
    pc3_uea_fpr = np.zeros((2, n_seeds), dtype=np.float64)
    pc3_emp_inf = np.zeros(n_seeds, dtype=np.float64)
    for si, seed in enumerate(eval_seeds):
        b2_u, _ = generate_batch(c_pc2_u, make_rngs(phase, c_pc2_u.condition_hash(), int(seed)))
        b3_u, _ = generate_batch(
            c_pc3_u,
            make_rngs(phase, c_pc3_u.condition_hash(), int(seed)),
            gain_mode="trial_constant",
        )
        for mi, m in enumerate(["analytic_trial_by_trial", "analytic_trial_average"]):
            u2 = run_uea(b2_u, method=m, bin_width_s=0.005, window_s=0.1, step_s=0.1, alpha=0.05)
            u3 = run_uea(b3_u, method=m, bin_width_s=0.005, window_s=0.1, step_s=0.1, alpha=0.05)
            pc2_uea_fpr[mi, si] = float(np.mean(u2.significant_windows))
            pc3_uea_fpr[mi, si] = float(np.mean(u3.significant_windows))
            if mi == 1:
                pc3_emp_inf[si] = float(u3.n_emp.sum() / max(1e-12, u3.n_exp.sum()))

    ds = xr.Dataset(
        data_vars={
            "t1_pred_nway_inflation": (("t1_n", "cv_g"), t1_pred_nway),
            "t1_emp_nway_inflation": (("t1_n", "cv_g", "seed"), t1_emp_nway),
            "t1_pred_tbt_pair_inflation": (("cv_g", "tau_g_ms"), t1_pred_tbt),
            "t1_emp_tbt_pair_inflation": (("cv_g", "tau_g_ms", "seed"), t1_emp_tbt),
            "t2_pred_null_rate_hz": (("delta_ms",), t2_pred_null),
            "t2_emp_null_rate_hz": (("delta_ms", "seed"), t2_emp_null),
            "t2_pred_contam": (("jitter_sigma_ms", "delta_ms"), t2_pred_contam),
            "t2_emp_contam": (("jitter_sigma_ms", "delta_ms", "seed"), t2_emp_contam),
            "t6_p_d": (("dt_ms", "t6_observer", "seed"), t6_pd),
            "t6_auc": (("dt_ms", "t6_observer", "seed"), t6_auc),
            "t6_clipping_err": (("dt_ms",), t6_clip),
            "pc1_p_d": (("pc_observer", "seed"), pc1_pd),
            "pc1_strong_p_d": (("pc_observer", "seed"), pc1_strong_pd),
            "pc2_far_hz": (("pc_observer", "pc2_seed"), pc2_far),
            "pc2_uea_fpr": (("uea_method", "seed"), pc2_uea_fpr),
            "pc3_uea_fpr": (("uea_method", "seed"), pc3_uea_fpr),
            "pc3_emp_inflation": (("seed",), pc3_emp_inf),
        },
        coords={
            "t1_n": np.array(t1_n_vals, dtype=np.int64),
            "cv_g": np.array(t1_cv_vals, dtype=np.float64),
            "tau_g_ms": np.array([v * 1000.0 for v in t1_tg_ms_vals], dtype=np.float64),
            "delta_ms": t2_deltas_ms,
            "jitter_sigma_ms": t2_sigmas_ms,
            "dt_ms": t6_dts_ms,
            "t6_observer": np.array(t6_obs_names, dtype=object),
            "pc_observer": np.array(pc_obs_names, dtype=object),
            "uea_method": np.array(
                ["analytic_trial_by_trial", "analytic_trial_average"], dtype=object
            ),
            "seed": np.array(eval_seeds, dtype=np.int64),
            "pc2_seed": np.array(pc2_eval_seeds, dtype=np.int64),
        },
        attrs={
            "experiment": "E1_theory_and_controls",
            "t3_softplus_max_err": t3_softplus_max_err,
            "t4_max_abs_diff": t4_max_abs_diff,
            "t5_lorden_bound_hz": t5_bound_hz,
            "t5_emp_far_hz": t5_emp_far_hz,
            "pc1_arrival_ceiling": pc1_arrival_ceiling,
            "pc2_eval_duration_s": float(grid_cfg.ongoing_duration_s * grid_cfg.ongoing_n_trials),
            "pc3_t1_pred_inflation": pc3_t1_pred_inflation,
        },
    )
    return save_results_zarr(
        ds,
        output_path,
        phase=phase,
        config_hash=_provenance_hash(grid_cfg, obs_cfg, "e1_theory"),
    )


# ---------------------------------------------------------------------------
# E2: Readability Map & Core Ladder
# ---------------------------------------------------------------------------


def _run_e2_condition_worker(cond: Condition) -> dict[str, Any]:
    grid_cfg: GridConfig = _WORKER_CTX["grid_cfg"]
    obs_cfg: ObserversConfig = _WORKER_CTX["obs_cfg"]
    observers: Sequence[str] = _WORKER_CTX["observers"]
    n_trials_list: Sequence[int] = _WORKER_CTX["n_trials_list"]
    phase = grid_cfg.phase

    cal_b, cal_t = _generate_seed_stacked(
        cond, phase, grid_cfg.seeds.calibration_seeds(), stream="calibration"
    )
    ev_b, ev_t = _generate_seed_stacked(cond, phase, grid_cfg.seeds.eval_seeds(), stream="eval")

    obs_results: dict[str, dict[str, Any]] = {}
    for o_name in observers:
        obs_results[o_name] = _eval_observer_on_pair(
            o_name,
            cond,
            cal_b,
            cal_t,
            ev_b,
            ev_t,
            grid_cfg=grid_cfg,
            obs_cfg=obs_cfg,
        )

    uea_res = _evaluate_uea_on_condition(
        cond.gen_params,
        grid_cfg,
        obs_cfg,
        n_trials_list=n_trials_list,
    )
    return {
        "name": cond.name,
        "obs_results": obs_results,
        "uea_res": uea_res,
    }


def _eval_agnostic_worker(args: tuple[Condition, dict[str, float]]) -> dict[str, Any]:
    cond, thresholds = args
    grid_cfg: GridConfig = _WORKER_CTX["grid_cfg"]
    obs_cfg: ObserversConfig = _WORKER_CTX["obs_cfg"]
    ev_cfg = grid_cfg.evaluation
    eval_seeds = grid_cfg.seeds.eval_seeds()
    ev_b, ev_t = _generate_seed_stacked(cond, grid_cfg.phase, eval_seeds, stream="eval")

    out: dict[str, dict[str, np.ndarray]] = {}
    for o_name, theta in thresholds.items():
        sc = _score_observer_raw(
            o_name,
            cond,
            ev_b,
            grid_cfg=grid_cfg,
            obs_cfg=obs_cfg,
            truth=ev_t,
        )
        res = _evaluate_per_seed_scores(
            sc,
            ev_t,
            theta,
            n_seeds=len(eval_seeds),
            n_trials_per_seed=cond.n_trials,
            dt=cond.gen_params.dt,
            refractory_s=ev_cfg.refractory_s,
            latency_budget_s=ev_cfg.latency_budget_s,
            pre_window_s=ev_cfg.pre_window_s,
            alarm_mode=ev_cfg.alarm_mode,
        )
        out[o_name] = {"p_d": res["p_d"], "far_achieved": res["far_achieved"]}
    return {"name": cond.name, "agnostic": out}


def _build_e2_conditions(grid_cfg: GridConfig) -> tuple[list[Condition], int]:
    """Build factorial core over (N, phi, nu, lambda_bar, cv_g) at reference tau_g, tau_s."""
    ref_tau_g = 0.100 if 0.100 in grid_cfg.tau_g_s else grid_cfg.tau_g_s[0]
    ref_tau_s = 0.300 if 0.300 in grid_cfg.tau_s_s else grid_cfg.tau_s_s[-1]
    sub_cfg = dataclasses.replace(grid_cfg, tau_g_s=(ref_tau_g,), tau_s_s=(ref_tau_s,))
    return expand_grid_conditions(sub_cfg, regime="ongoing", skip_infeasible=True)


def _select_stratified_realistic_subset(
    conditions: Sequence[Condition],
    realistic_idx: Sequence[int],
    *,
    max_conditions: int = 24,
    seed_phase: Phase,
    config_hash: str,
    seed: int,
) -> list[Condition]:
    """Select a balanced realistic subset covering all (N, phi, nu, lambda_bar, cv_g) strata."""
    if len(realistic_idx) <= max_conditions:
        return [conditions[i] for i in realistic_idx]
    rng = make_rngs(seed_phase, config_hash, seed, stream="agnostic_cal_strat").numpy_rng
    # Group by (n_neurons, phi, nu) so every core signal stratum is represented without stride bias.
    groups: dict[tuple[int, float, float], list[int]] = {}
    for idx in realistic_idx:
        p = conditions[idx].gen_params
        groups.setdefault((p.n_neurons, p.phi, p.nu), []).append(idx)
    selected: list[int] = []
    keys = sorted(groups.keys())
    order = rng.permutation(len(keys))
    for k_pos in order:
        bucket = groups[keys[int(k_pos)]]
        pick = int(bucket[int(rng.integers(0, len(bucket)))])
        selected.append(pick)
        if len(selected) >= max_conditions:
            break
    return [conditions[i] for i in sorted(selected)]


def run_e2_readability(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    output_path: Path,
    *,
    workers: int = 1,
    allow_unfrozen: bool = False,
) -> Path:
    """Run E2 readability map across the factorial core (ideal/rate circuits + UEA)."""
    _ensure_phase_execution_allowed(grid_cfg, allow_unfrozen=allow_unfrozen)
    conditions, n_skipped = _build_e2_conditions(grid_cfg)
    observers = [
        "O1",
        "O2",
        "O2*",
        "C-S(derived,rate)",
        "C-G(derived,rate)",
        "C-SG(derived,rate)",
    ]
    n_trials_list = sorted({30, grid_cfg.trial_n_trials})
    eval_seeds = grid_cfg.seeds.eval_seeds()
    n_cond = len(conditions)
    n_obs = len(observers)
    n_seed = len(eval_seeds)

    eff_workers = max(1, int(workers))
    ctx = {
        "grid_cfg": grid_cfg,
        "obs_cfg": obs_cfg,
        "observers": observers,
        "n_trials_list": n_trials_list,
        "torch_threads": 2 if eff_workers > 1 else 4,
    }

    results = _map_workers(
        _run_e2_condition_worker,
        conditions,
        workers=eff_workers,
        ctx=ctx,
        chunksize=4,
        label="E2",
    )

    by_name = {r["name"]: r for r in results}

    p_d = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    far_ach = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    n_ep = np.empty((n_cond, n_obs, n_seed), dtype=np.int64)
    n_hit = np.empty((n_cond, n_obs, n_seed), dtype=np.int64)
    n_fa = np.empty((n_cond, n_obs, n_seed), dtype=np.int64)
    lat_med = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    auc_bin = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    thresh_cal = np.empty((n_cond, n_obs), dtype=np.float64)

    n_m = len(obs_cfg.uea.methods)
    n_b = len(obs_cfg.uea.bin_widths_s)
    n_t = len(n_trials_list)
    uea_pow = np.empty((n_cond, n_m, n_b, n_t, n_seed), dtype=np.float64)
    uea_fpr = np.empty((n_cond, n_m, n_b, n_t, n_seed), dtype=np.float64)
    uea_js = np.empty((n_cond, n_m, n_b, n_t, n_seed), dtype=np.float64)
    uea_ues = np.empty((n_cond, n_m, n_b, n_t, n_seed), dtype=np.int64)

    t7_ep = np.empty(n_cond, dtype=np.float64)
    t7_single = np.empty(n_cond, dtype=np.float64)

    for ci, cond in enumerate(conditions):
        rec = by_name[cond.name]
        p = cond.gen_params
        t7_ep[ci] = episode_readability_pd(
            p,
            target_far_hz=grid_cfg.evaluation.target_far_hz,
            latency_budget_s=grid_cfg.evaluation.latency_budget_s,
        )
        t7_single[ci] = single_event_readability_pd(
            p.n_neurons,
            p.phi,
            float(np.mean(p.lambda_bar_tuple)),
            p.dt,
            grid_cfg.evaluation.target_far_hz,
            cv_g=p.cv_g,
            gain_state_probs=p.gain_state_probs,
            nu_hz=p.nu,
            rate_compensation=p.rate_compensation,
        )
        for oi, o_name in enumerate(observers):
            or_d = rec["obs_results"][o_name]
            p_d[ci, oi] = or_d["p_d"]
            far_ach[ci, oi] = or_d["far_achieved"]
            n_ep[ci, oi] = or_d["n_episodes"]
            n_hit[ci, oi] = or_d["n_hits"]
            n_fa[ci, oi] = or_d["n_false_alarms"]
            lat_med[ci, oi] = or_d["latency_median_s"]
            auc_bin[ci, oi] = or_d["auc_binwise"]
            thresh_cal[ci, oi] = or_d["threshold_calibrated"]

        ur = rec["uea_res"]
        uea_pow[ci] = ur["uea_power"]
        uea_fpr[ci] = ur["uea_fpr"]
        uea_js[ci] = ur["uea_max_surprise"]
        uea_ues[ci] = ur["uea_n_ues"]

    # Condition-agnostic thresholds across realistic region (cv_g <= 0.5).
    realistic_idx = [i for i, c in enumerate(conditions) if c.gen_params.cv_g <= 0.5 + 1e-12]
    agnostic_obs = ["O2", "O2*", "C-S(derived,rate)", "C-G(derived,rate)", "C-SG(derived,rate)"]
    p_d_agn = np.full((n_cond, len(agnostic_obs), n_seed), math.nan, dtype=np.float64)
    far_agn = np.full((n_cond, len(agnostic_obs), n_seed), math.nan, dtype=np.float64)
    agn_thresholds = np.full(len(agnostic_obs), math.nan, dtype=np.float64)

    if realistic_idx:
        cal_subset = _select_stratified_realistic_subset(
            conditions,
            realistic_idx,
            max_conditions=24,
            seed_phase=grid_cfg.phase,
            config_hash=grid_cfg.config_hash(),
            seed=int(grid_cfg.seeds.calibration_seeds()[0]),
        )
        # Stream calibration conditions one at a time so spike batches are freed immediately.
        cal_scores_by_obs: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
            o_name: [] for o_name in agnostic_obs
        }
        for c in cal_subset:
            cb, ct = _generate_seed_stacked(
                c, grid_cfg.phase, grid_cfg.seeds.calibration_seeds(), stream="calibration"
            )
            s_mask = ct.S.clone()
            for o_name in agnostic_obs:
                sc_c = _score_observer_raw(
                    o_name, c, cb, grid_cfg=grid_cfg, obs_cfg=obs_cfg, truth=ct
                )
                cal_scores_by_obs[o_name].append((sc_c, s_mask))
            del cb, ct
        agn_map: dict[str, float] = {}
        for ai, o_name in enumerate(agnostic_obs):
            cal_agn = calibrate_threshold(
                cal_scores_by_obs[o_name],
                dt=grid_cfg.dt_s,
                target_far_hz=grid_cfg.evaluation.target_far_hz,
                refractory_s=grid_cfg.evaluation.refractory_s,
                latency_budget_s=grid_cfg.evaluation.latency_budget_s,
                pre_window_s=grid_cfg.evaluation.pre_window_s,
                alarm_mode=grid_cfg.evaluation.alarm_mode,
                include_initial_episode=False,
            )
            agn_thresholds[ai] = cal_agn.threshold
            agn_map[o_name] = cal_agn.threshold
        del cal_scores_by_obs
        gc.collect()

        real_tasks = [(conditions[i], agn_map) for i in realistic_idx]
        agn_res = _map_workers(
            _eval_agnostic_worker,
            real_tasks,
            workers=eff_workers,
            ctx=ctx,
            chunksize=4,
            label="E2_agnostic",
        )

        agn_by_name = {r["name"]: r["agnostic"] for r in agn_res}
        for i in realistic_idx:
            cname = conditions[i].name
            for ai, o_name in enumerate(agnostic_obs):
                p_d_agn[i, ai] = agn_by_name[cname][o_name]["p_d"]
                far_agn[i, ai] = agn_by_name[cname][o_name]["far_achieved"]

    ds = xr.Dataset(
        data_vars={
            "p_d": (("condition", "observer", "seed"), p_d),
            "far_achieved": (("condition", "observer", "seed"), far_ach),
            "n_episodes": (("condition", "observer", "seed"), n_ep),
            "n_hits": (("condition", "observer", "seed"), n_hit),
            "n_false_alarms": (("condition", "observer", "seed"), n_fa),
            "latency_median_s": (("condition", "observer", "seed"), lat_med),
            "auc_binwise": (("condition", "observer", "seed"), auc_bin),
            "threshold_calibrated": (("condition", "observer"), thresh_cal),
            "p_d_agnostic": (("condition", "agnostic_observer", "seed"), p_d_agn),
            "far_agnostic": (("condition", "agnostic_observer", "seed"), far_agn),
            "threshold_agnostic": (("agnostic_observer",), agn_thresholds),
            "uea_power": (
                ("condition", "uea_method", "bin_width_ms", "n_trials_uea", "seed"),
                uea_pow,
            ),
            "uea_fpr": (
                ("condition", "uea_method", "bin_width_ms", "n_trials_uea", "seed"),
                uea_fpr,
            ),
            "uea_max_surprise": (
                ("condition", "uea_method", "bin_width_ms", "n_trials_uea", "seed"),
                uea_js,
            ),
            "uea_n_ues": (
                ("condition", "uea_method", "bin_width_ms", "n_trials_uea", "seed"),
                uea_ues,
            ),
            "t7_episode_pd": (("condition",), t7_ep),
            "t7_single_pd": (("condition",), t7_single),
            **_condition_coord_vars(conditions),
        },
        coords={
            "condition": np.array([c.name for c in conditions], dtype=object),
            "observer": np.array(observers, dtype=object),
            "agnostic_observer": np.array(agnostic_obs, dtype=object),
            "uea_method": np.array(list(obs_cfg.uea.methods), dtype=object),
            "bin_width_ms": np.array(
                [w * 1000.0 for w in obs_cfg.uea.bin_widths_s], dtype=np.float64
            ),
            "n_trials_uea": np.array(n_trials_list, dtype=np.int64),
            "seed": np.array(eval_seeds, dtype=np.int64),
        },
        attrs={
            "experiment": "E2_readability_map",
            "n_conditions": n_cond,
            "n_skipped_infeasible": n_skipped,
        },
    )
    return save_results_zarr(
        ds,
        output_path,
        phase=grid_cfg.phase,
        config_hash=_provenance_hash(grid_cfg, obs_cfg, "e2_readability"),
    )


# ---------------------------------------------------------------------------
# E3: Gap Decomposition vs. Confounds (cv_g, tau_g, tau_s) & Fixed-Lag O2-L
# ---------------------------------------------------------------------------


def _build_e3_conditions(grid_cfg: GridConfig) -> list[Condition]:
    conds: list[Condition] = []
    seen: set[str] = set()

    def _add(
        n: int, phi: float, nu: float, lam: float, cv_g: float, tg_s: float, ts_s: float
    ) -> None:
        if grid_cfg.rate_compensation and not GenParams.is_rate_compensation_feasible(
            lam, cv_g, nu, phi, grid_cfg.gain_state_probs
        ):
            return
        p = GenParams(
            n_neurons=n, phi=phi, nu=nu, lambda_bar=lam, cv_g=cv_g, tau_g=tg_s, tau_s=ts_s,
            dt=grid_cfg.dt_s, rate_compensation=grid_cfg.rate_compensation,
            gain_state_probs=grid_cfg.gain_state_probs,
        )
        name = (
            f"{grid_cfg.phase}_e3_N{n}_phi{phi:g}_nu{nu:g}_lam{lam:g}"
            f"_cv{cv_g:g}_tg{tg_s * 1000:g}_ts{ts_s * 1000:g}"
        )
        if name in seen:
            return
        seen.add(name)
        conds.append(
            Condition(
                name=name,
                regime="ongoing",
                gen_params=p,
                duration_s=grid_cfg.ongoing_duration_s,
                n_trials=grid_cfg.ongoing_n_trials,
                onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
            )
        )

    # Confound matrix across N, nu, cv_g, tau_g at lambda=20 Hz, phi=0.6, tau_s=300 ms.
    n_list = [n for n in [2, 5, 10, 20, 50] if n in grid_cfg.n_neurons] or list(grid_cfg.n_neurons)
    phi_ref = 0.6 if 0.6 in grid_cfg.phi else grid_cfg.phi[0]
    lam_ref = 20.0 if 20.0 in grid_cfg.lambda_bar_hz else grid_cfg.lambda_bar_hz[0]
    nu_hi = 10.0 if 10.0 in grid_cfg.nu_hz else grid_cfg.nu_hz[-1]
    ref_tg = 0.100 if 0.100 in grid_cfg.tau_g_s else grid_cfg.tau_g_s[0]

    for n in n_list:
        for cv_g in grid_cfg.cv_g:
            tg_list = [ref_tg] if cv_g == 0.0 else list(grid_cfg.tau_g_s)
            for tg_s in tg_list:
                _add(n, phi_ref, nu_hi, lam_ref, cv_g, tg_s, 0.300)

    if len(grid_cfg.n_neurons) > 1:
        # Moderate nu=3 Hz confound sweep at N in [5, 10].
        for n in [5, 10]:
            for cv_g in grid_cfg.cv_g:
                tg_list = [ref_tg] if cv_g == 0.0 else list(grid_cfg.tau_g_s)
                for tg_s in tg_list:
                    _add(n, 0.6, 3.0, 20.0, cv_g, tg_s, 0.300)

        # Low baseline rate (5 Hz) confound sweep at N=10.
        for cv_g in [0.0, 0.25, 0.5]:
            tg_list = [ref_tg] if cv_g == 0.0 else list(grid_cfg.tau_g_s)
            for tg_s in tg_list:
                _add(10, 0.6, 3.0, 5.0, cv_g, tg_s, 0.300)

        # Episode duration tau_s sweep across configured durations (plus 50 ms short burst).
        ts_sweep = sorted({0.050, *grid_cfg.tau_s_s})
        for n in [5, 10]:
            for ts_s in ts_sweep:
                _add(n, 0.6, 10.0, 20.0, 0.5, ref_tg, ts_s)

    return conds


def _run_e3_condition_worker(cond: Condition) -> dict[str, Any]:
    grid_cfg: GridConfig = _WORKER_CTX["grid_cfg"]
    obs_cfg: ObserversConfig = _WORKER_CTX["obs_cfg"]
    observers: Sequence[str] = _WORKER_CTX["observers"]
    phase = grid_cfg.phase

    cal_b, cal_t = _generate_seed_stacked(
        cond, phase, grid_cfg.seeds.calibration_seeds(), stream="calibration"
    )
    ev_b, ev_t = _generate_seed_stacked(cond, phase, grid_cfg.seeds.eval_seeds(), stream="eval")

    obs_results: dict[str, dict[str, Any]] = {}
    for o_name in observers:
        obs_results[o_name] = _eval_observer_on_pair(
            o_name,
            cond,
            cal_b,
            cal_t,
            ev_b,
            ev_t,
            grid_cfg=grid_cfg,
            obs_cfg=obs_cfg,
        )
    return {"name": cond.name, "obs_results": obs_results}


def run_e3_confound_and_lags(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    output_path: Path,
    *,
    workers: int = 1,
    allow_unfrozen: bool = False,
) -> Path:
    """Run E3 confound sweeps (cv_g, tau_g, tau_s) and causal fixed-lag O2-L evaluation."""
    _ensure_phase_execution_allowed(grid_cfg, allow_unfrozen=allow_unfrozen)
    conditions = _build_e3_conditions(grid_cfg)
    lag_grid = grid_cfg.evaluation.lag_grid_s or obs_cfg.o2_lags_s
    lag_names = [f"O2-L({lag_s * 1000.0:g}ms)" for lag_s in lag_grid if lag_s > 0.0]
    observers = ["O1", "O2", "O2*", *lag_names]
    eval_seeds = grid_cfg.seeds.eval_seeds()
    n_cond, n_obs, n_seed = len(conditions), len(observers), len(eval_seeds)

    eff_workers = max(1, int(workers))
    ctx = {
        "grid_cfg": grid_cfg,
        "obs_cfg": obs_cfg,
        "observers": observers,
        "torch_threads": 2 if eff_workers > 1 else 4,
    }
    results = _map_workers(
        _run_e3_condition_worker,
        conditions,
        workers=eff_workers,
        ctx=ctx,
        chunksize=2,
        label="E3",
    )

    by_name = {r["name"]: r for r in results}
    p_d = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    far_ach = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    lat_med = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    auc_bin = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)

    for ci, cond in enumerate(conditions):
        rec = by_name[cond.name]
        for oi, o_name in enumerate(observers):
            or_d = rec["obs_results"][o_name]
            p_d[ci, oi] = or_d["p_d"]
            far_ach[ci, oi] = or_d["far_achieved"]
            lat_med[ci, oi] = or_d["latency_median_s"]
            auc_bin[ci, oi] = or_d["auc_binwise"]

    ds = xr.Dataset(
        data_vars={
            "p_d": (("condition", "observer", "seed"), p_d),
            "far_achieved": (("condition", "observer", "seed"), far_ach),
            "latency_median_s": (("condition", "observer", "seed"), lat_med),
            "auc_binwise": (("condition", "observer", "seed"), auc_bin),
            **_condition_coord_vars(conditions),
        },
        coords={
            "condition": np.array([c.name for c in conditions], dtype=object),
            "observer": np.array(observers, dtype=object),
            "seed": np.array(eval_seeds, dtype=np.int64),
        },
        attrs={"experiment": "E3_confound_and_lags", "n_conditions": n_cond},
    )
    return save_results_zarr(
        ds,
        output_path,
        phase=grid_cfg.phase,
        config_hash=_provenance_hash(grid_cfg, obs_cfg, "e3_confound_lags"),
    )


# ---------------------------------------------------------------------------
# E4: Hand-Designed Circuits (derived vs tuned, rate vs spiking, stagger, tau_O)
# ---------------------------------------------------------------------------


def _build_e4_conditions(grid_cfg: GridConfig) -> list[Condition]:
    conds: list[Condition] = []
    n_list = [n for n in [3, 5, 10, 20] if n in grid_cfg.n_neurons] or list(grid_cfg.n_neurons)
    phi_list = [p for p in [0.6, 1.0] if p in grid_cfg.phi] or list(grid_cfg.phi)
    cv_list = [c for c in [0.0, 0.5] if c in grid_cfg.cv_g] or list(grid_cfg.cv_g)
    lam_ref = 20.0 if 20.0 in grid_cfg.lambda_bar_hz else grid_cfg.lambda_bar_hz[0]
    nu_hi = 10.0 if 10.0 in grid_cfg.nu_hz else grid_cfg.nu_hz[-1]

    for n in n_list:
        for phi in phi_list:
            for cv_g in cv_list:
                if grid_cfg.rate_compensation and not GenParams.is_rate_compensation_feasible(
                    lam_ref, cv_g, nu_hi, phi, grid_cfg.gain_state_probs
                ):
                    continue
                p = GenParams(
                    n_neurons=n, phi=phi, nu=nu_hi, lambda_bar=lam_ref, cv_g=cv_g,
                    tau_g=0.100, tau_s=0.300, dt=grid_cfg.dt_s,
                    rate_compensation=grid_cfg.rate_compensation,
                    gain_state_probs=grid_cfg.gain_state_probs,
                )
                name = (
                    f"{grid_cfg.phase}_e4_N{n}_phi{phi:g}_nu{nu_hi:g}"
                    f"_lam{lam_ref:g}_cv{cv_g:g}_tg100_ts300"
                )
                conds.append(
                    Condition(
                        name=name, regime="ongoing", gen_params=p,
                        duration_s=grid_cfg.ongoing_duration_s,
                        n_trials=grid_cfg.ongoing_n_trials,
                        onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
                    )
                )
    if len(grid_cfg.n_neurons) > 1:
        extra = [
            (5, 0.6, 3.0, 20.0, 0.25, 0.100),
            (10, 0.6, 3.0, 20.0, 0.25, 0.100),
            (10, 0.6, 10.0, 20.0, 0.25, 0.100),
            (10, 0.6, 10.0, 20.0, 0.5, 0.020),
            (10, 0.6, 10.0, 20.0, 0.5, 0.500),
            (10, 0.6, 3.0, 5.0, 0.25, 0.100),
            (10, 0.6, 10.0, 20.0, 1.0, 0.100),
        ]
        for n, phi, nu, lam, cv_g, tg_s in extra:
            if grid_cfg.rate_compensation and not GenParams.is_rate_compensation_feasible(
                lam, cv_g, nu, phi, grid_cfg.gain_state_probs
            ):
                continue
            p = GenParams(
                n_neurons=n, phi=phi, nu=nu, lambda_bar=lam, cv_g=cv_g,
                tau_g=tg_s, tau_s=0.300, dt=grid_cfg.dt_s,
                rate_compensation=grid_cfg.rate_compensation,
                gain_state_probs=grid_cfg.gain_state_probs,
            )
            name = (
                f"{grid_cfg.phase}_e4_N{n}_phi{phi:g}_nu{nu:g}"
                f"_lam{lam:g}_cv{cv_g:g}_tg{tg_s * 1000:g}_ts300"
            )
            conds.append(
                Condition(
                    name=name, regime="ongoing", gen_params=p,
                    duration_s=grid_cfg.ongoing_duration_s,
                    n_trials=grid_cfg.ongoing_n_trials,
                    onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
                )
            )
    return conds


def _run_e4_core_worker(cond: Condition) -> dict[str, Any]:
    grid_cfg: GridConfig = _WORKER_CTX["grid_cfg"]
    obs_cfg: ObserversConfig = _WORKER_CTX["obs_cfg"]
    observers: Sequence[str] = _WORKER_CTX["observers"]
    n_train_tune: int = _WORKER_CTX["n_train_tune"]
    phase = grid_cfg.phase

    cal_b, cal_t = _generate_seed_stacked(
        cond, phase, grid_cfg.seeds.calibration_seeds(), stream="calibration"
    )
    ev_b, ev_t = _generate_seed_stacked(cond, phase, grid_cfg.seeds.eval_seeds(), stream="eval")
    # Circuit hyperparameter tuning strictly uses development seeds (0..9,999).
    dev_train_seeds = list(range(2000, 2000 + n_train_tune))
    tr_b, tr_t = _generate_seed_stacked(cond, "dev", dev_train_seeds, stream="train")

    obs_results: dict[str, dict[str, Any]] = {}
    tuned_cfg_cache: dict[str, DerivedCircuitParams] = {}
    for o_name in observers:
        obs_results[o_name] = _eval_observer_on_pair(
            o_name,
            cond,
            cal_b,
            cal_t,
            ev_b,
            ev_t,
            grid_cfg=grid_cfg,
            obs_cfg=obs_cfg,
            train_batch=tr_b,
            train_truth=tr_t,
            tuned_cfg_cache=tuned_cfg_cache,
        )
    return {"name": cond.name, "obs_results": obs_results}


def _run_e4_stagger_worker(task: tuple[int, int, float, float, int]) -> dict[str, Any]:
    ti, ji, tg_ms, jit_ms, n_stag_neu = task
    grid_cfg: GridConfig = _WORKER_CTX["grid_cfg"]
    obs_cfg: ObserversConfig = _WORKER_CTX["obs_cfg"]
    stagger_group_labels: Sequence[str] = _WORKER_CTX["stagger_group_labels"]
    stagger_deltas_ms: np.ndarray = _WORKER_CTX["stagger_deltas_ms"]
    ev_cfg = grid_cfg.evaluation
    eval_seeds = grid_cfg.seeds.eval_seeds()
    cal_seeds = grid_cfg.seeds.calibration_seeds()
    n_seed = len(eval_seeds)

    p_st = GenParams(
        n_neurons=n_stag_neu, phi=0.6, nu=10.0, lambda_bar=20.0, cv_g=0.5,
        tau_g=float(tg_ms) / 1000.0, tau_s=0.300, dt=grid_cfg.dt_s,
        gain_state_probs=grid_cfg.gain_state_probs,
    )
    c_st = Condition(
        f"{grid_cfg.phase}_e4_stag_tg{tg_ms:g}_jit{jit_ms:g}",
        "ongoing",
        p_st,
        duration_s=grid_cfg.ongoing_duration_s,
        n_trials=grid_cfg.ongoing_n_trials,
        onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
    )
    jit_s = float(jit_ms) / 1000.0
    cal_b, cal_t = _generate_seed_stacked(
        c_st, grid_cfg.phase, cal_seeds, stream="calibration", jitter_sigma_s=jit_s
    )
    ev_b, ev_t = _generate_seed_stacked(
        c_st, grid_cfg.phase, eval_seeds, stream="eval", jitter_sigma_s=jit_s
    )
    out_pd = np.empty((len(stagger_group_labels), len(stagger_deltas_ms), n_seed), dtype=np.float64)
    out_far = np.empty_like(out_pd)
    w_c = 2.0 * obs_cfg.circuits.cs_tau_eps_s
    t2_contam = np.array(
        [delay_line_jitter_contamination(w_c, float(d) / 1000.0, jit_s) for d in stagger_deltas_ms],
        dtype=np.float64,
    )
    p_pair = GenParams(
        n_neurons=2, phi=1.0, nu=0.0, lambda_bar=20.0, cv_g=0.5,
        tau_g=float(tg_ms) / 1000.0, tau_s=0.300, dt=grid_cfg.dt_s,
        gain_state_probs=grid_cfg.gain_state_probs,
    )
    t2_bias_ratio = np.array(
        [
            delay_line_pair_null_rate_hz(p_pair, w_c, float(d) / 1000.0)
            / max(1e-12, delay_line_pair_null_rate_hz(p_pair, w_c, 0.0))
            for d in stagger_deltas_ms
        ],
        dtype=np.float64,
    )
    for gi, glabel in enumerate(stagger_group_labels):
        sg_spec: Any = "auto" if glabel == "auto" else (None if glabel == "full" else 2)
        for di, d_ms in enumerate(stagger_deltas_ms):
            cs = CSCircuit(
                c_st,
                mode="rate",
                parameterization="derived",
                tau_eps_s=obs_cfg.circuits.cs_tau_eps_s,
                delay_step_s=float(d_ms) / 1000.0,
                n_null_copies=obs_cfg.circuits.cs_n_null_copies,
                stagger_groups=sg_spec,
                target_far_hz=ev_cfg.target_far_hz,
                refractory_s=ev_cfg.refractory_s,
            )
            sc_cal, _ = _score_circuit_chunked(cs, cal_b)
            sc_ev, _ = _score_circuit_chunked(cs, ev_b)
            cal = calibrate_threshold(
                sc_cal,
                cal_t,
                dt=p_st.dt,
                target_far_hz=ev_cfg.target_far_hz,
                refractory_s=ev_cfg.refractory_s,
                latency_budget_s=ev_cfg.latency_budget_s,
                pre_window_s=ev_cfg.pre_window_s,
                alarm_mode=ev_cfg.alarm_mode,
                include_initial_episode=False,
            )
            ev_res = _evaluate_per_seed_scores(
                sc_ev,
                ev_t,
                cal.threshold,
                n_seeds=n_seed,
                n_trials_per_seed=c_st.n_trials,
                dt=p_st.dt,
                refractory_s=ev_cfg.refractory_s,
                latency_budget_s=ev_cfg.latency_budget_s,
                pre_window_s=ev_cfg.pre_window_s,
                alarm_mode=ev_cfg.alarm_mode,
            )
            out_pd[gi, di] = ev_res["p_d"]
            out_far[gi, di] = ev_res["far_achieved"]
    return {
        "ti": ti,
        "ji": ji,
        "pd": out_pd,
        "far": out_far,
        "t2_contam": t2_contam,
        "t2_bias_ratio": t2_bias_ratio,
    }


def run_e4_circuits(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    output_path: Path,
    *,
    workers: int = 1,
    allow_unfrozen: bool = False,
) -> Path:
    """Run E4 hand-designed circuit comparisons, stagger sweep, and tau_O/bounds sweep."""
    _ensure_phase_execution_allowed(grid_cfg, allow_unfrozen=allow_unfrozen)
    conditions = _build_e4_conditions(grid_cfg)
    observers = [
        "O2",
        "O2*",
        "C-S(derived,rate)",
        "C-S(derived,spiking)",
        "C-S(tuned,rate)",
        "C-S(tuned,spiking)",
        "C-G(derived,rate)",
        "C-G(derived,spiking)",
        "C-G(tuned,rate)",
        "C-G(tuned,spiking)",
        "C-SG(derived,rate)",
        "C-SG(derived,spiking)",
        "C-SG(tuned,rate)",
        "C-SG(tuned,spiking)",
    ]
    eval_seeds = grid_cfg.seeds.eval_seeds()
    cal_seeds = grid_cfg.seeds.calibration_seeds()
    n_cond, n_obs, n_seed = len(conditions), len(observers), len(eval_seeds)

    eff_workers = max(1, int(workers))
    ctx = {
        "grid_cfg": grid_cfg,
        "obs_cfg": obs_cfg,
        "observers": observers,
        "n_train_tune": 4,
        "torch_threads": 2 if eff_workers > 1 else 4,
    }
    results = _map_workers(
        _run_e4_core_worker,
        conditions,
        workers=eff_workers,
        ctx=ctx,
        chunksize=1,
        label="E4",
    )

    by_name = {r["name"]: r for r in results}
    p_d = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    far_ach = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    lat_med = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
    auc_bin = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)

    for ci, cond in enumerate(conditions):
        rec = by_name[cond.name]
        for oi, o_name in enumerate(observers):
            or_d = rec["obs_results"][o_name]
            p_d[ci, oi] = or_d["p_d"]
            far_ach[ci, oi] = or_d["far_achieved"]
            lat_med[ci, oi] = or_d["latency_median_s"]
            auc_bin[ci, oi] = or_d["auc_binwise"]

    # Part 4B: Stagger delay delta sweep & grouped vs full stagger.
    short_mode = grid_cfg.ongoing_duration_s <= 5.0
    stagger_deltas_ms = (
        np.array([2.0, 10.0], dtype=np.float64)
        if short_mode
        else np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0], dtype=np.float64)
    )
    stagger_tau_g_ms = (
        np.array([100.0], dtype=np.float64)
        if short_mode
        else np.array([20.0, 100.0, 500.0], dtype=np.float64)
    )
    stagger_jitters_ms = np.array([0.0, 3.0], dtype=np.float64)
    stagger_group_labels = ["auto", "full"] if short_mode else ["auto", "full", "grouped_2"]
    n_stag_neu = grid_cfg.n_neurons[0] if short_mode else 10
    stagger_pd = np.empty(
        (
            len(stagger_tau_g_ms),
            len(stagger_jitters_ms),
            len(stagger_group_labels),
            len(stagger_deltas_ms),
            n_seed,
        ),
        dtype=np.float64,
    )
    stagger_far = np.empty_like(stagger_pd)
    stagger_t2_contam = np.empty(
        (len(stagger_tau_g_ms), len(stagger_jitters_ms), len(stagger_deltas_ms)), dtype=np.float64
    )
    stagger_t2_bias_ratio = np.empty_like(stagger_t2_contam)
    ev_cfg = grid_cfg.evaluation
    stag_tasks = [
        (ti, ji, float(tg_ms), float(jit_ms), n_stag_neu)
        for ti, tg_ms in enumerate(stagger_tau_g_ms)
        for ji, jit_ms in enumerate(stagger_jitters_ms)
    ]
    stag_ctx = {
        "grid_cfg": grid_cfg,
        "obs_cfg": obs_cfg,
        "stagger_group_labels": stagger_group_labels,
        "stagger_deltas_ms": stagger_deltas_ms,
        "torch_threads": 2,
    }
    stag_res = _map_workers(
        _run_e4_stagger_worker,
        stag_tasks,
        workers=eff_workers,
        ctx=stag_ctx,
        chunksize=1,
        label="E4_stagger",
    )
    for item in stag_res:
        stagger_pd[item["ti"], item["ji"]] = item["pd"]
        stagger_far[item["ti"], item["ji"]] = item["far"]
        stagger_t2_contam[item["ti"], item["ji"]] = item["t2_contam"]
        stagger_t2_bias_ratio[item["ti"], item["ji"]] = item["t2_bias_ratio"]

    # Part 4C: tau_O scale & bounded vs unbounded sensitivity on C-S and C-SG.
    tau_o_scales = (
        np.array([0.5, 1.0, 2.0], dtype=np.float64)
        if short_mode
        else np.array([0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    )
    bound_modes = ["t4_bounded", "wide_unbounded"]
    tau_o_circuits = ["C-S", "C-SG"]
    tau_o_pd = np.empty(
        (len(tau_o_circuits), len(bound_modes), len(tau_o_scales), n_seed), dtype=np.float64
    )

    p_to = GenParams(
        n_neurons=n_stag_neu, phi=0.6, nu=10.0, lambda_bar=20.0, cv_g=0.5,
        tau_g=0.100, tau_s=0.300, dt=grid_cfg.dt_s,
        gain_state_probs=grid_cfg.gain_state_probs,
    )
    c_to = Condition(
        f"{grid_cfg.phase}_e4_tauo", "ongoing", p_to,
        duration_s=grid_cfg.ongoing_duration_s, n_trials=grid_cfg.ongoing_n_trials,
        onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
    )
    cal_b_to, cal_t_to = _generate_seed_stacked(
        c_to, grid_cfg.phase, cal_seeds, stream="calibration"
    )
    ev_b_to, ev_t_to = _generate_seed_stacked(c_to, grid_cfg.phase, eval_seeds, stream="eval")
    for ci_t, cname in enumerate(tau_o_circuits):
        for bi_t, bmode in enumerate(bound_modes):
            for si_t, scale in enumerate(tau_o_scales):
                circ = _build_circuit(
                    cname, c_to, obs_cfg.circuits, mode="rate", parameterization="derived",
                    target_far_hz=ev_cfg.target_far_hz, refractory_s=ev_cfg.refractory_s,
                )
                circ.cfg.tau_O = circ.cfg.tau_O * float(scale)
                if bmode == "wide_unbounded":
                    circ.cfg.u_floor = -50.0
                    circ.cfg.u_ceil = 50.0
                sc_cal_to, _ = _score_circuit_chunked(circ, cal_b_to)
                sc_ev_to, _ = _score_circuit_chunked(circ, ev_b_to)
                cal = calibrate_threshold(
                    sc_cal_to,
                    cal_t_to,
                    dt=p_to.dt,
                    target_far_hz=ev_cfg.target_far_hz,
                    refractory_s=ev_cfg.refractory_s,
                    latency_budget_s=ev_cfg.latency_budget_s,
                    pre_window_s=ev_cfg.pre_window_s,
                    alarm_mode=ev_cfg.alarm_mode,
                    include_initial_episode=False,
                )
                tau_o_pd[ci_t, bi_t, si_t] = _evaluate_per_seed_scores(
                    sc_ev_to, ev_t_to, cal.threshold,
                    n_seeds=n_seed, n_trials_per_seed=c_to.n_trials, dt=p_to.dt,
                    refractory_s=ev_cfg.refractory_s, latency_budget_s=ev_cfg.latency_budget_s,
                    pre_window_s=ev_cfg.pre_window_s, alarm_mode=ev_cfg.alarm_mode,
                )["p_d"]

    ds = xr.Dataset(
        data_vars={
            "p_d": (("condition", "observer", "seed"), p_d),
            "far_achieved": (("condition", "observer", "seed"), far_ach),
            "latency_median_s": (("condition", "observer", "seed"), lat_med),
            "auc_binwise": (("condition", "observer", "seed"), auc_bin),
            "stagger_p_d": (
                (
                    "stagger_tau_g_ms",
                    "stagger_jitter_ms",
                    "stagger_group",
                    "stagger_delta_ms",
                    "seed",
                ),
                stagger_pd,
            ),
            "stagger_far_achieved": (
                (
                    "stagger_tau_g_ms",
                    "stagger_jitter_ms",
                    "stagger_group",
                    "stagger_delta_ms",
                    "seed",
                ),
                stagger_far,
            ),
            "stagger_t2_contam": (
                ("stagger_tau_g_ms", "stagger_jitter_ms", "stagger_delta_ms"),
                stagger_t2_contam,
            ),
            "stagger_t2_bias_ratio": (
                ("stagger_tau_g_ms", "stagger_jitter_ms", "stagger_delta_ms"),
                stagger_t2_bias_ratio,
            ),
            "tau_o_p_d": (("tau_o_circuit", "bound_mode", "tau_o_scale", "seed"), tau_o_pd),
            **_condition_coord_vars(conditions),
        },
        coords={
            "condition": np.array([c.name for c in conditions], dtype=object),
            "observer": np.array(observers, dtype=object),
            "seed": np.array(eval_seeds, dtype=np.int64),
            "stagger_tau_g_ms": stagger_tau_g_ms,
            "stagger_jitter_ms": stagger_jitters_ms,
            "stagger_group": np.array(stagger_group_labels, dtype=object),
            "stagger_delta_ms": stagger_deltas_ms,
            "tau_o_circuit": np.array(tau_o_circuits, dtype=object),
            "bound_mode": np.array(bound_modes, dtype=object),
            "tau_o_scale": tau_o_scales,
        },
        attrs={"experiment": "E4_circuits", "n_conditions": n_cond},
    )
    return save_results_zarr(
        ds,
        output_path,
        phase=grid_cfg.phase,
        config_hash=_provenance_hash(grid_cfg, obs_cfg, "e4_circuits"),
    )


# ---------------------------------------------------------------------------
# E6: Model-Mismatch Robustness
# ---------------------------------------------------------------------------


def _build_e6_conditions(grid_cfg: GridConfig) -> list[Condition]:
    conds: list[Condition] = []
    n_list = [n for n in [3, 10, 20] if n in grid_cfg.n_neurons] or list(grid_cfg.n_neurons)
    nu_hi = 10.0 if 10.0 in grid_cfg.nu_hz else grid_cfg.nu_hz[-1]
    cv_ref = 0.5 if 0.5 in grid_cfg.cv_g else grid_cfg.cv_g[-1]

    for n in n_list:
        p = GenParams(
            n_neurons=n, phi=0.6, nu=nu_hi, lambda_bar=20.0, cv_g=cv_ref,
            tau_g=0.100, tau_s=0.300, dt=grid_cfg.dt_s,
            rate_compensation=grid_cfg.rate_compensation,
            gain_state_probs=grid_cfg.gain_state_probs,
        )
        conds.append(
            Condition(
                name=(
                    f"{grid_cfg.phase}_e6_N{n}_phi0.6_nu{nu_hi:g}"
                    f"_lam20_cv{cv_ref:g}_tg100_ts300"
                ),
                regime="ongoing",
                gen_params=p,
                duration_s=grid_cfg.ongoing_duration_s,
                n_trials=grid_cfg.ongoing_n_trials,
                onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
            )
        )
    if len(grid_cfg.n_neurons) > 1:
        for nu, cv_val in [(3.0, 0.5), (3.0, 0.25), (10.0, 0.25)]:
            p = GenParams(
                n_neurons=10, phi=0.6, nu=nu, lambda_bar=20.0, cv_g=cv_val,
                tau_g=0.100, tau_s=0.300, dt=grid_cfg.dt_s,
                rate_compensation=grid_cfg.rate_compensation,
                gain_state_probs=grid_cfg.gain_state_probs,
            )
            conds.append(
                Condition(
                    name=f"{grid_cfg.phase}_e6_N10_phi0.6_nu{nu:g}_lam20_cv{cv_val:g}_tg100_ts300",
                    regime="ongoing",
                    gen_params=p,
                    duration_s=grid_cfg.ongoing_duration_s,
                    n_trials=grid_cfg.ongoing_n_trials,
                    onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
                )
            )
    return conds


def _variant_kwargs(variant: str, n_neurons: int) -> dict[str, Any]:
    if variant == "nominal":
        return {}
    if variant == "jitter_1ms":
        return {"jitter_sigma_s": 0.001}
    if variant == "jitter_3ms":
        return {"jitter_sigma_s": 0.003}
    if variant == "refractory_2ms":
        return {"background_mode": "refractory", "refractory_s": 0.002}
    if variant == "gamma_isi_3":
        return {"background_mode": "gamma", "gamma_shape": 3.0}
    if variant == "hetero_gains":
        return {"gain_exponents": np.linspace(0.5, 1.5, n_neurons).tolist()}
    if variant == "ou_lognormal":
        return {"gain_mode": "ou_lognormal"}
    raise ValueError(f"Unknown E6 mismatch variant: {variant!r}")


def _run_e6_condition_worker(cond: Condition) -> dict[str, Any]:
    grid_cfg: GridConfig = _WORKER_CTX["grid_cfg"]
    obs_cfg: ObserversConfig = _WORKER_CTX["obs_cfg"]
    observers: Sequence[str] = _WORKER_CTX["observers"]
    variants: Sequence[str] = _WORKER_CTX["variants"]
    phase = grid_cfg.phase
    ev_cfg = grid_cfg.evaluation
    eval_seeds = grid_cfg.seeds.eval_seeds()
    cal_seeds = grid_cfg.seeds.calibration_seeds()
    n_seed = len(eval_seeds)
    ordered_variants = (
        ["nominal", *[v for v in variants if v != "nominal"]]
        if "nominal" in variants
        else list(variants)
    )

    var_obs_res: dict[str, dict[str, dict[str, Any]]] = {}
    var_uea_res: dict[str, dict[str, np.ndarray]] = {}
    nominal_thresholds: dict[str, float] = {}

    for variant in ordered_variants:
        kw = _variant_kwargs(variant, cond.gen_params.n_neurons)
        cal_b, cal_t = _generate_seed_stacked(cond, phase, cal_seeds, stream="calibration", **kw)
        ev_b, ev_t = _generate_seed_stacked(cond, phase, eval_seeds, stream="eval", **kw)

        var_obs_res[variant] = {}
        for o_name in observers:
            res = _eval_observer_on_pair(
                o_name,
                cond,
                cal_b,
                cal_t,
                ev_b,
                ev_t,
                grid_cfg=grid_cfg,
                obs_cfg=obs_cfg,
                return_eval_scores=True,
            )
            sc_ev = res.pop("eval_scores")
            res.pop("eval_auc_scores", None)
            if variant == "nominal":
                nominal_thresholds[o_name] = float(res["threshold_calibrated"])
                res["p_d_nom_thresh"] = res["p_d"].copy()
                res["far_nom_thresh"] = res["far_achieved"].copy()
            elif o_name in nominal_thresholds:
                th_nom = nominal_thresholds[o_name]
                if o_name.endswith("spiking)"):
                    fam, rest = o_name.split("(", 1)
                    param_mode, circ_mode = rest[:-1].split(",", 1)
                    rng_nom = make_rngs(
                        phase,
                        cond.condition_hash(),
                        int(eval_seeds[0]),
                        stream=f"{o_name}:nom_spike:{variant}",
                    ).numpy_rng
                    obs_nom = _build_circuit(
                        fam,
                        cond,
                        obs_cfg.circuits,
                        mode=circ_mode,
                        parameterization=param_mode,
                        target_far_hz=ev_cfg.target_far_hz,
                        refractory_s=ev_cfg.refractory_s,
                        rng=rng_nom,
                    )
                    obs_nom.cfg.theta_O = th_nom
                    sc_nom, _ = _score_circuit_chunked(obs_nom, ev_b)
                    nom_eval = _evaluate_per_seed_scores(
                        sc_nom,
                        ev_t,
                        th_nom,
                        n_seeds=n_seed,
                        n_trials_per_seed=cond.n_trials,
                        dt=cond.gen_params.dt,
                        refractory_s=ev_cfg.refractory_s,
                        latency_budget_s=ev_cfg.latency_budget_s,
                        pre_window_s=ev_cfg.pre_window_s,
                        alarm_mode=ev_cfg.alarm_mode,
                        spiking=True,
                    )
                else:
                    nom_eval = _evaluate_per_seed_scores(
                        sc_ev,
                        ev_t,
                        th_nom,
                        n_seeds=n_seed,
                        n_trials_per_seed=cond.n_trials,
                        dt=cond.gen_params.dt,
                        refractory_s=ev_cfg.refractory_s,
                        latency_budget_s=ev_cfg.latency_budget_s,
                        pre_window_s=ev_cfg.pre_window_s,
                        alarm_mode=ev_cfg.alarm_mode,
                    )
                res["p_d_nom_thresh"] = nom_eval["p_d"]
                res["far_nom_thresh"] = nom_eval["far_achieved"]
            else:
                res["p_d_nom_thresh"] = np.full(n_seed, math.nan, dtype=np.float64)
                res["far_nom_thresh"] = np.full(n_seed, math.nan, dtype=np.float64)

            var_obs_res[variant][o_name] = res

        var_uea_res[variant] = _evaluate_uea_on_condition(
            cond.gen_params,
            grid_cfg,
            obs_cfg,
            n_trials_list=(grid_cfg.trial_n_trials,),
            **kw,
        )

    return {"name": cond.name, "obs": var_obs_res, "uea": var_uea_res}


def run_e6_robustness(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    output_path: Path,
    *,
    workers: int = 1,
    allow_unfrozen: bool = False,
) -> Path:
    """Run E6 model-mismatch robustness across ideal observers, circuits, and UEA."""
    _ensure_phase_execution_allowed(grid_cfg, allow_unfrozen=allow_unfrozen)
    conditions = _build_e6_conditions(grid_cfg)
    variants = [
        "nominal",
        "jitter_1ms",
        "jitter_3ms",
        "refractory_2ms",
        "gamma_isi_3",
        "hetero_gains",
        "ou_lognormal",
    ]
    observers = [
        "O1",
        "O2",
        "O2*",
        "C-S(derived,rate)",
        "C-S(derived,spiking)",
        "C-G(derived,rate)",
        "C-SG(derived,rate)",
        "C-SG(derived,spiking)",
    ]
    eval_seeds = grid_cfg.seeds.eval_seeds()
    n_cond, n_var, n_obs, n_seed = len(conditions), len(variants), len(observers), len(eval_seeds)

    eff_workers = max(1, int(workers))
    ctx = {
        "grid_cfg": grid_cfg,
        "obs_cfg": obs_cfg,
        "observers": observers,
        "variants": variants,
        "torch_threads": 2 if eff_workers > 1 else 4,
    }
    results = _map_workers(
        _run_e6_condition_worker,
        conditions,
        workers=eff_workers,
        ctx=ctx,
        chunksize=1,
        label="E6",
    )

    by_name = {r["name"]: r for r in results}
    p_d = np.empty((n_cond, n_var, n_obs, n_seed), dtype=np.float64)
    far_ach = np.empty((n_cond, n_var, n_obs, n_seed), dtype=np.float64)
    p_d_nom = np.empty((n_cond, n_var, n_obs, n_seed), dtype=np.float64)
    far_nom = np.empty((n_cond, n_var, n_obs, n_seed), dtype=np.float64)
    auc_bin = np.empty((n_cond, n_var, n_obs, n_seed), dtype=np.float64)

    n_m = len(obs_cfg.uea.methods)
    n_b = len(obs_cfg.uea.bin_widths_s)
    uea_pow = np.empty((n_cond, n_var, n_m, n_b, n_seed), dtype=np.float64)
    uea_fpr = np.empty((n_cond, n_var, n_m, n_b, n_seed), dtype=np.float64)

    for ci, cond in enumerate(conditions):
        rec = by_name[cond.name]
        for vi, var in enumerate(variants):
            for oi, o_name in enumerate(observers):
                or_d = rec["obs"][var][o_name]
                p_d[ci, vi, oi] = or_d["p_d"]
                far_ach[ci, vi, oi] = or_d["far_achieved"]
                p_d_nom[ci, vi, oi] = or_d["p_d_nom_thresh"]
                far_nom[ci, vi, oi] = or_d["far_nom_thresh"]
                auc_bin[ci, vi, oi] = or_d["auc_binwise"]
            ur = rec["uea"][var]
            uea_pow[ci, vi] = ur["uea_power"][:, :, 0, :]
            uea_fpr[ci, vi] = ur["uea_fpr"][:, :, 0, :]

    ds = xr.Dataset(
        data_vars={
            "p_d": (("condition", "variant", "observer", "seed"), p_d),
            "far_achieved": (("condition", "variant", "observer", "seed"), far_ach),
            "p_d_nom_thresh": (("condition", "variant", "observer", "seed"), p_d_nom),
            "far_nom_thresh": (("condition", "variant", "observer", "seed"), far_nom),
            "auc_binwise": (("condition", "variant", "observer", "seed"), auc_bin),
            "uea_power": (("condition", "variant", "uea_method", "bin_width_ms", "seed"), uea_pow),
            "uea_fpr": (("condition", "variant", "uea_method", "bin_width_ms", "seed"), uea_fpr),
            **_condition_coord_vars(conditions),
        },
        coords={
            "condition": np.array([c.name for c in conditions], dtype=object),
            "variant": np.array(variants, dtype=object),
            "observer": np.array(observers, dtype=object),
            "uea_method": np.array(list(obs_cfg.uea.methods), dtype=object),
            "bin_width_ms": np.array(
                [w * 1000.0 for w in obs_cfg.uea.bin_widths_s], dtype=np.float64
            ),
            "seed": np.array(eval_seeds, dtype=np.int64),
        },
        attrs={"experiment": "E6_robustness", "n_conditions": n_cond},
    )
    return save_results_zarr(
        ds,
        output_path,
        phase=grid_cfg.phase,
        config_hash=_provenance_hash(grid_cfg, obs_cfg, "e6_robustness"),
    )


# ---------------------------------------------------------------------------
# Power Analysis, Aggregation & Compute Benchmark
# ---------------------------------------------------------------------------


def compute_bootstrap_tost_power_analysis(
    e2_ds: xr.Dataset,
    e4_ds: xr.Dataset,
    *,
    grid_cfg: GridConfig | None = None,
    sesoi_grid: Sequence[float] = (0.03, 0.05, 0.075, 0.10),
    n_eval_grid: Sequence[int] = (10, 15, 20, 25, 30, 40, 50),
    n_cal_grid: Sequence[int] = (10, 20, 30, 40),
    seed: int = 12345,
) -> dict[str, Any]:
    """Estimate t-TOST/bootstrap-TOST power, substantial-gap power, and calibration precision."""
    obs_e2 = list(e2_ds.coords["observer"].values)
    idx_o1 = obs_e2.index("O1")
    idx_o2 = obs_e2.index("O2")
    idx_o2s = obs_e2.index("O2*")
    idx_cs = obs_e2.index("C-S(derived,rate)")
    idx_cg = obs_e2.index("C-G(derived,rate)")
    idx_csg = obs_e2.index("C-SG(derived,rate)")

    pd_e2 = np.asarray(e2_ds["p_d"].values, dtype=np.float64)
    cv_g = np.asarray(e2_ds["cv_g"].values, dtype=np.float64)
    n_neu = np.asarray(e2_ds["n_neurons"].values, dtype=np.float64)
    real_mask = (cv_g <= 0.5 + 1e-12) & (np.nanmean(pd_e2[:, idx_o2, :], axis=-1) >= 0.05)

    def _paired_sd(arr_a: np.ndarray, arr_b: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.empty(0, dtype=np.float64)
        diffs = arr_a[mask] - arr_b[mask]
        valid = np.sum(np.isfinite(diffs), axis=-1) >= 2
        if not np.any(valid):
            return np.empty(0, dtype=np.float64)
        sds = np.nanstd(diffs[valid], axis=-1, ddof=1)
        return sds[np.isfinite(sds) & (sds > 0.0)]

    def _safe_nanmean(arr: np.ndarray) -> float:
        finite = arr[np.isfinite(arr)]
        return float(np.mean(finite)) if finite.size else math.nan

    sd_h = _paired_sd(pd_e2[:, idx_o1, :], pd_e2[:, idx_o2, :], real_mask)
    sd_k = _paired_sd(pd_e2[:, idx_o2s, :], pd_e2[:, idx_o2, :], real_mask & (cv_g > 0.0))
    sd_i_cs = _paired_sd(pd_e2[:, idx_o2, :], pd_e2[:, idx_cs, :], real_mask)
    sd_i_cg = _paired_sd(pd_e2[:, idx_o2, :], pd_e2[:, idx_cg, :], real_mask)
    sd_i_csg = _paired_sd(pd_e2[:, idx_o2, :], pd_e2[:, idx_csg, :], real_mask)

    obs_e4 = list(e4_ds.coords["observer"].values)
    pd_e4 = np.asarray(e4_ds["p_d"].values, dtype=np.float64)
    e4_o2 = obs_e4.index("O2")
    e4_cs_sp = obs_e4.index("C-S(derived,spiking)")
    e4_row_means = np.array([_safe_nanmean(row) for row in pd_e4[:, e4_o2, :]], dtype=np.float64)
    e4_real = np.isfinite(e4_row_means) & (e4_row_means >= 0.05)
    sd_i_sp = _paired_sd(pd_e4[:, e4_o2, :], pd_e4[:, e4_cs_sp, :], e4_real)

    all_sds = np.concatenate([sd_h, sd_k, sd_i_cs, sd_i_cg, sd_i_csg, sd_i_sp])
    sd_summaries = {
        "hindsight_median_sd": float(np.median(sd_h)) if sd_h.size else 0.0,
        "hindsight_p75_sd": float(np.quantile(sd_h, 0.75)) if sd_h.size else 0.0,
        "rate_knowledge_median_sd": float(np.median(sd_k)) if sd_k.size else 0.0,
        "rate_knowledge_p75_sd": float(np.quantile(sd_k, 0.75)) if sd_k.size else 0.0,
        "impl_cs_rate_median_sd": float(np.median(sd_i_cs)) if sd_i_cs.size else 0.0,
        "impl_cg_rate_median_sd": float(np.median(sd_i_cg)) if sd_i_cg.size else 0.0,
        "impl_csg_rate_median_sd": float(np.median(sd_i_csg)) if sd_i_csg.size else 0.0,
        "impl_cs_spiking_median_sd": float(np.median(sd_i_sp)) if sd_i_sp.size else 0.0,
        "overall_median_sd": float(np.median(all_sds)) if all_sds.size else 0.0,
        "overall_p75_sd": float(np.quantile(all_sds, 0.75)) if all_sds.size else 0.0,
        "overall_p90_sd": float(np.quantile(all_sds, 0.90)) if all_sds.size else 0.0,
    }

    o2_sd_vals = _paired_sd(
        pd_e2[:, idx_o2, :], np.zeros_like(pd_e2[:, idx_o2, :]), real_mask
    )
    o2_sd_med = float(np.median(o2_sd_vals)) if o2_sd_vals.size else 0.05

    rng = make_rngs("pilot", "power_analysis", int(seed), stream="power_mc").numpy_rng
    rep_sds = [
        ("median", sd_summaries["overall_median_sd"]),
        ("p75", sd_summaries["overall_p75_sd"]),
        ("p90", sd_summaries["overall_p90_sd"]),
    ]
    power_table: dict[str, Any] = {}
    for label, sd_val in rep_sds:
        power_table[label] = {}
        for sesoi in sesoi_grid:
            rows = []
            for n_ev in n_eval_grid:
                se = sd_val / math.sqrt(n_ev) if sd_val > 0 else 1e-9
                df = n_ev - 1
                t_crit_90 = float(scipy.stats.t.ppf(0.95, df=df))
                t_crit_95 = float(scipy.stats.t.ppf(0.975, df=df))

                # Exact noncentral-t power for detecting a substantial gap of (sesoi + 0.05).
                sub_pow_d05 = float(scipy.stats.nct.sf(t_crit_95, df=df, nc=0.05 / se))

                # Monte Carlo exact random-SE t-TOST and percentile bootstrap-TOST at diff = 0.
                n_mc = 400
                draws = rng.normal(0.0, sd_val, size=(n_mc, n_ev))
                sample_means = draws.mean(axis=1)
                sample_ses = draws.std(axis=1, ddof=1) / math.sqrt(n_ev)
                t_ci90_lo = sample_means - t_crit_90 * sample_ses
                t_ci90_hi = sample_means + t_crit_90 * sample_ses
                tost_pow_0 = float(np.mean((t_ci90_lo >= -sesoi) & (t_ci90_hi <= sesoi)))

                boot_idx = rng.integers(0, n_ev, size=(n_mc, 500, n_ev))
                boot_means = np.mean(
                    np.take_along_axis(draws[:, None, :], boot_idx, axis=2), axis=2
                )
                q05 = np.quantile(boot_means, 0.05, axis=1)
                q95 = np.quantile(boot_means, 0.95, axis=1)
                boot_tost_pow_0 = float(np.mean((q05 >= -sesoi) & (q95 <= sesoi)))

                ci95_hw = float(t_crit_95 * o2_sd_med / math.sqrt(n_ev))
                rows.append(
                    {
                        "n_eval": int(n_ev),
                        "tost_power_diff0_t": tost_pow_0,
                        "tost_power_diff0_boot": boot_tost_pow_0,
                        "substantial_power_excess_0p05": sub_pow_d05,
                        "o2_pd_ci95_halfwidth": ci95_hw,
                    }
                )
            power_table[label][f"sesoi_{sesoi:g}"] = rows

    # Calibration precision accounting for non-episode time fraction under episode occupancy.
    target_far = grid_cfg.evaluation.target_far_hz if grid_cfg is not None else 0.1
    seed_dur = (
        grid_cfg.ongoing_duration_s * grid_cfg.ongoing_n_trials if grid_cfg is not None else 60.0
    )
    onset_hz = grid_cfg.ongoing_onset_rate_hz if grid_cfg is not None else 0.5
    ref_ts = (max(grid_cfg.tau_s_s) if grid_cfg is not None else 0.300)
    pre_w = grid_cfg.evaluation.pre_window_s if grid_cfg is not None else 0.010
    lat_w = grid_cfg.evaluation.latency_budget_s if grid_cfg is not None else 0.100
    non_ep_frac = 1.0 / (1.0 + onset_hz * (ref_ts + pre_w + lat_w))

    cal_table = []
    for n_cal in n_cal_grid:
        eff_time_s = seed_dur * non_ep_frac * n_cal
        exp_fa = max(1e-9, target_far * eff_time_s)
        rel_se = 1.0 / math.sqrt(exp_fa)
        cal_table.append(
            {
                "n_calibration": int(n_cal),
                "total_cal_time_s": float(seed_dur * n_cal),
                "effective_non_episode_time_s": float(eff_time_s),
                "expected_false_alarms": float(exp_fa),
                "far_se_hz": float(target_far * rel_se),
                "far_rel_se": float(rel_se),
            }
        )

    o2_mean_by_n = {}
    for n_val in sorted(set(int(v) for v in n_neu)):
        m = (n_neu == n_val) & (cv_g <= 0.5 + 1e-12)
        o2_mean_by_n[str(n_val)] = float(np.nanmean(pd_e2[m, idx_o2, :]))

    return {
        "sd_summaries": sd_summaries,
        "power_table": power_table,
        "calibration_precision": cal_table,
        "realistic_o2_mean_pd_by_n": o2_mean_by_n,
    }


def run_compute_benchmark(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
) -> dict[str, Any]:
    """Benchmark single-seed CPU runtime/memory across N=10, 20, 50 and estimate VRAM sizing."""
    del obs_cfg
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        bench_seeds = grid_cfg.seeds.eval_seeds()[:1]
        n_eval_seeds = len(grid_cfg.seeds.eval_seeds())
        n_tr_per_seed = grid_cfg.ongoing_n_trials
        dur_s = grid_cfg.ongoing_duration_s
        bench: dict[str, Any] = {
            "cuda_available": bool(torch.cuda.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "benchmarked_seeds": len(bench_seeds),
            "n_eval_seeds_grid": n_eval_seeds,
            "cpu_rss_before_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "inference": [],
            "learned_cpu_and_vram_estimate": [],
        }

        for n_neu in [10, 20, 50]:
            p = GenParams(
                n_neurons=n_neu, phi=0.6, nu=3.0, lambda_bar=20.0, cv_g=0.25,
                tau_g=0.100, tau_s=0.300, dt=0.001,
            )
            c = Condition(
                f"bench_N{n_neu}",
                "ongoing",
                p,
                duration_s=dur_s,
                n_trials=n_tr_per_seed,
                onset_rate_hz=grid_cfg.ongoing_onset_rate_hz,
            )
            t0 = time.perf_counter()
            b, _ = _generate_seed_stacked(c, grid_cfg.phase, bench_seeds, stream="eval")
            t_gen = time.perf_counter() - t0

            t0 = time.perf_counter()
            sc_o1 = O1Observer.from_condition(c).score(b)
            t_o1 = time.perf_counter() - t0
            del sc_o1

            t0 = time.perf_counter()
            sc_o2 = O2Observer.from_condition(c).score(b)
            t_o2 = time.perf_counter() - t0
            del sc_o2

            t0 = time.perf_counter()
            sc_cs = CSCircuit(c, mode="rate").score(b)
            t_cs = time.perf_counter() - t0
            del sc_cs

            sp_rng = make_rngs(grid_cfg.phase, c.condition_hash(), int(bench_seeds[0])).numpy_rng
            t0 = time.perf_counter()
            sc_cs_sp = CSCircuit(c, mode="spiking", rng=sp_rng).score(b)
            t_cs_sp = time.perf_counter() - t0
            del sc_cs_sp

            shape_list = list(b.x.shape)
            n_steps = b.n_steps
            del b
            gc.collect()

            # Float64 block-scan working set: [B, T, H^2] + [B, N, T] float64 tensors.
            b_eval = n_eval_seeds * n_tr_per_seed
            est_hmm_ram_mb = (
                b_eval * n_steps * (16.0 * 8.0 * 4.0 + n_neu * 8.0)
            ) / (1024.0 * 1024.0)
            est_cs_chunk_ram_mb = (
                min(b_eval, max(1, _SCORE_CHUNK_ELEMENTS // max(1, n_neu * n_steps)))
                * 8.0
                * n_neu
                * n_steps
                * 16.0
            ) / (1024.0 * 1024.0)
            bench["inference"].append(
                {
                    "n_neurons": n_neu,
                    "batch_shape": shape_list,
                    "gen_1seed_s": t_gen,
                    "o1_cpu_1seed_s": t_o1,
                    "o2_cpu_1seed_s": t_o2,
                    "cs_rate_cpu_1seed_s": t_cs,
                    "cs_spiking_cpu_1seed_s": t_cs_sp,
                    "o2_cpu_scaled_eval_s": t_o2 * n_eval_seeds,
                    "cs_rate_cpu_scaled_eval_s": t_cs * n_eval_seeds,
                    "est_hmm_eval_ram_mb": est_hmm_ram_mb,
                    "est_cs_chunk_ram_mb": est_cs_chunk_ram_mb,
                }
            )

        for batch_sz in [16, 32, 64]:
            for n_neu in [20, 50]:
                x_in = torch.randint(0, 2, (batch_sz, 2000, n_neu), dtype=torch.float32)
                y_tg = torch.randint(0, 2, (batch_sz, 2000, 1), dtype=torch.float32)
                gru = torch.nn.GRU(n_neu, 64, num_layers=2, batch_first=True)
                head = torch.nn.Linear(64, 1)
                t0 = time.perf_counter()
                out, _ = gru(x_in)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(head(out), y_tg)
                loss.backward()
                gru_cpu_s = time.perf_counter() - t0

                est_gru_vram_mb = (
                    (batch_sz * 2000 * (n_neu + 12.0 * 64 * 2) * 4.0) / (1024.0 * 1024.0) + 128.0
                )
                est_snn_vram_mb = (
                    (batch_sz * 2000 * (2 * n_neu + 14.0 * 64) * 4.0) / (1024.0 * 1024.0) + 128.0
                )

                bench["learned_cpu_and_vram_estimate"].append(
                    {
                        "batch_size": batch_sz,
                        "n_neurons": n_neu,
                        "sequence_steps": 2000,
                        "lgru_cpu_step_s": gru_cpu_s,
                        "est_lgru_vram_mb": est_gru_vram_mb,
                        "est_lsnn_vram_mb": est_snn_vram_mb,
                    }
                )

        bench["cpu_rss_peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return bench
    finally:
        torch.set_num_threads(prev_threads)


def evaluate_pc_checks(
    e1: xr.Dataset,
    e2: xr.Dataset,
    e4: xr.Dataset,
    *,
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    e3: xr.Dataset | None = None,
    e5: xr.Dataset | None = None,
) -> dict[str, Any]:
    """Evaluate positive and negative process controls (PC1-PC4) across E1-E5."""
    pc_obs = [str(x) for x in e1.coords["pc_observer"].values]
    pc1_means_arr = np.nanmean(np.asarray(e1["pc1_p_d"].values, dtype=np.float64), axis=-1)
    pc1_by_obs = {o: float(pc1_means_arr[i]) for i, o in enumerate(pc_obs)}
    pc1_min_pd = float(np.min(pc1_means_arr))
    pc1_o2_pd = pc1_by_obs.get("O2", pc1_min_pd)
    arrival_ceil = float(e1.attrs.get("pc1_arrival_ceiling", 0.5523))

    has_strong = "pc1_strong_p_d" in e1
    if has_strong:
        pc1_strong_arr = np.nanmean(
            np.asarray(e1["pc1_strong_p_d"].values, dtype=np.float64), axis=-1
        )
        pc1_strong_min = float(np.min(pc1_strong_arr))
        pc1_strong_by_obs = {o: float(pc1_strong_arr[i]) for i, o in enumerate(pc_obs)}
        pc1_pass = bool(
            np.all(np.isfinite(pc1_means_arr))
            and np.all(np.isfinite(pc1_strong_arr))
            and pc1_min_pd >= 0.80 * arrival_ceil
            and pc1_strong_min >= 0.90
        )
    else:
        pc1_strong_min = float("nan")
        pc1_strong_by_obs = {}
        pc1_pass = bool(
            np.all(np.isfinite(pc1_means_arr))
            and pc1_o2_pd >= 0.85 * arrival_ceil
            and pc1_min_pd >= 0.80 * arrival_ceil
        )

    # PC2: every active observer's held-out null FAR must lie within +-PC2_FAR_REL_TOL of target.
    pc2_far_arr = np.asarray(e1["pc2_far_hz"].values, dtype=np.float64)
    target_far = grid_cfg.evaluation.target_far_hz
    ci_lo_hz = (1.0 - PC2_FAR_REL_TOL) * target_far
    ci_hi_hz = (1.0 + PC2_FAR_REL_TOL) * target_far

    pc2_by_obs = {o: float(np.nanmean(pc2_far_arr[i])) for i, o in enumerate(pc_obs)}
    pc2_mean_far = float(np.nanmean(pc2_far_arr))
    pc2_o2_far = pc2_by_obs.get("O2", pc2_mean_far)
    pc2_all_in_ci = all(
        math.isfinite(v) and ci_lo_hz <= v <= ci_hi_hz for v in pc2_by_obs.values()
    )
    uea_methods = [str(m) for m in e1.coords["uea_method"].values]
    idx_tbt = (
        uea_methods.index("analytic_trial_by_trial")
        if "analytic_trial_by_trial" in uea_methods
        else 0
    )
    idx_tavg = (
        uea_methods.index("analytic_trial_average")
        if "analytic_trial_average" in uea_methods
        else min(1, len(uea_methods) - 1)
    )
    pc2_uea_tbt = float(np.nanmean(e1["pc2_uea_fpr"].values[idx_tbt]))
    pc2_uea_tavg = float(np.nanmean(e1["pc2_uea_fpr"].values[idx_tavg]))
    n_uea_seeds = int(e1["pc2_uea_fpr"].values.shape[-1])
    uea_se = math.sqrt(obs_cfg.uea.alpha * (1.0 - obs_cfg.uea.alpha) / max(10, 10 * n_uea_seeds))
    uea_upper = obs_cfg.uea.alpha + max(0.02, 2.5 * uea_se)
    pc2_pass = bool(pc2_all_in_ci and pc2_uea_tbt <= uea_upper and pc2_uea_tavg <= uea_upper)

    pc3_uea_tbt = float(np.nanmean(e1["pc3_uea_fpr"].values[idx_tbt]))
    pc3_uea_tavg = float(np.nanmean(e1["pc3_uea_fpr"].values[idx_tavg]))
    pc3_t1_pred = float(e1.attrs.get("pc3_t1_pred_inflation", 1.9375))
    pc3_emp_inf = (
        float(np.nanmean(e1["pc3_emp_inflation"].values))
        if "pc3_emp_inflation" in e1
        else math.nan
    )
    pc3_t1_ok = (
        True
        if not math.isfinite(pc3_emp_inf)
        else abs(pc3_emp_inf - pc3_t1_pred) <= 0.35 * pc3_t1_pred
    )
    pc3_pass = bool(
        pc3_uea_tavg > pc3_uea_tbt
        and pc3_uea_tavg > 1.5 * obs_cfg.uea.alpha
        and pc3_t1_ok
    )

    sesoi = grid_cfg.evaluation.sesoi_pd

    def _scan_pc4(ds: xr.Dataset) -> tuple[int, float, float]:
        obs_list = [str(x) for x in ds.coords["observer"].values]
        if "O2" not in obs_list:
            return 0, 0.0, 0.0
        idx_o2 = obs_list.index("O2")
        pd_arr = np.asarray(ds["p_d"].values, dtype=np.float64)
        n_cond, _, n_seed = pd_arr.shape
        t_crit = float(scipy.stats.t.ppf(0.975, df=max(1, n_seed - 1)))
        n_exceed = 0
        max_raw = -math.inf
        max_lo95 = -math.inf
        # Check every causal observer without oracle rates or hindsight against Bayes-optimal O2.
        for oi, o_name in enumerate(obs_list):
            if o_name in ("O1", "O2", "O2*"):
                continue
            for ci in range(n_cond):
                diff = pd_arr[ci, oi] - pd_arr[ci, idx_o2]
                finite = diff[np.isfinite(diff)]
                if finite.size < 2:
                    continue
                m = float(np.mean(finite))
                se = float(np.std(finite, ddof=1) / math.sqrt(finite.size))
                lo95 = m - t_crit * se
                max_raw = max(max_raw, m)
                max_lo95 = max(max_lo95, lo95)
                # Flag only excesses over O2 that are credibly larger than the SESOI; across
                # ~10^3 condition-observer tests, lo95 > 0 alone flags noise-level differences.
                if lo95 > sesoi:
                    n_exceed += 1
        return (
            n_exceed,
            0.0 if max_raw == -math.inf else max_raw,
            0.0 if max_lo95 == -math.inf else max_lo95,
        )

    e2_exc, e2_raw, e2_lo = _scan_pc4(e2)
    e3_exc, e3_raw, e3_lo = _scan_pc4(e3) if e3 is not None else (0, 0.0, 0.0)
    e4_exc, e4_raw, e4_lo = _scan_pc4(e4)
    e5_exc, e5_raw, e5_lo = _scan_pc4(e5) if e5 is not None else (0, 0.0, 0.0)
    pc4_pass = bool(e2_exc == 0 and e3_exc == 0 and e4_exc == 0 and e5_exc == 0)

    return {
        "pc1": {
            "passed": pc1_pass,
            "arrival_ceiling": arrival_ceil,
            "o2_pd": pc1_o2_pd,
            "min_pd": pc1_min_pd,
            "by_observer": pc1_by_obs,
            "strong_min_pd": pc1_strong_min,
            "strong_by_observer": pc1_strong_by_obs,
        },
        "pc2": {
            "passed": pc2_pass,
            "target_far_hz": target_far,
            "far_ci_low_hz": ci_lo_hz,
            "far_ci_high_hz": ci_hi_hz,
            "o2_far_hz": pc2_o2_far,
            "mean_far_hz": pc2_mean_far,
            "uea_tbt_fpr": pc2_uea_tbt,
            "uea_tavg_fpr": pc2_uea_tavg,
            "by_observer": pc2_by_obs,
        },
        "pc3": {
            "passed": pc3_pass,
            "uea_tbt_fpr": pc3_uea_tbt,
            "uea_tavg_fpr": pc3_uea_tavg,
            "t1_pred_inflation": pc3_t1_pred,
            "emp_inflation": pc3_emp_inf,
        },
        "pc4": {
            "passed": pc4_pass,
            "sesoi_pd": sesoi,
            "e2_n_significant_exceed_o2": e2_exc,
            "e2_max_raw_excess": e2_raw,
            "e2_max_lower95_excess": e2_lo,
            "e3_n_significant_exceed_o2": e3_exc,
            "e3_max_raw_excess": e3_raw,
            "e3_max_lower95_excess": e3_lo,
            "e4_n_significant_exceed_o2": e4_exc,
            "e4_max_raw_excess": e4_raw,
            "e4_max_lower95_excess": e4_lo,
            "e5_n_significant_exceed_o2": e5_exc,
            "e5_max_raw_excess": e5_raw,
            "e5_max_lower95_excess": e5_lo,
        },
        "all_passed": bool(pc1_pass and pc2_pass and pc3_pass and pc4_pass),
    }


def _bootstrap_substantial_pvalue(
    diffs: np.ndarray,
    sesoi: float,
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> float:
    """Two-sided continuity-corrected bootstrap p-value for ``|mean_diff| > sesoi``."""
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    if arr.size < 2:
        return 1.0
    if float(np.std(arr, ddof=1)) == 0.0:
        return 0.0 if abs(float(np.mean(arr))) > sesoi else 1.0
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot = np.mean(arr[idx], axis=1)
    p_pos = float((1.0 + np.sum(boot <= sesoi)) / (n_resamples + 1.0))
    p_neg = float((1.0 + np.sum(boot >= -sesoi)) / (n_resamples + 1.0))
    return min(1.0, 2.0 * min(p_pos, p_neg))


def aggregate_results(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    *,
    e1_path: Path,
    e2_path: Path,
    e3_path: Path,
    e4_path: Path,
    e6_path: Path,
    output_path: Path,
    report_json_path: Path,
    e5_path: Path | None = None,
    run_benchmark: bool = True,
    strict_pc_gate: bool = False,
    allow_unfrozen: bool = False,
) -> Path:
    """Aggregate E1-E4 and E6 (plus optional E5) outputs, verify PC1-PC4, and write summary."""
    _ensure_phase_execution_allowed(grid_cfg, allow_unfrozen=allow_unfrozen)
    e1 = load_results_zarr(e1_path)
    e2 = load_results_zarr(e2_path)
    e3 = load_results_zarr(e3_path)
    e4 = load_results_zarr(e4_path)
    e6 = load_results_zarr(e6_path)
    e5 = load_results_zarr(e5_path) if e5_path is not None and e5_path.exists() else None

    sesoi = grid_cfg.evaluation.sesoi_pd
    obs_e2 = list(e2.coords["observer"].values)
    idx_o1 = obs_e2.index("O1")
    idx_o2 = obs_e2.index("O2")
    idx_o2s = obs_e2.index("O2*")
    pd_e2 = np.asarray(e2["p_d"].values, dtype=np.float64)
    n_cond_e2 = pd_e2.shape[0]
    cv_g_e2 = np.asarray(e2["cv_g"].values, dtype=np.float64)
    real_mask = cv_g_e2 <= 0.5 + 1e-12
    stress_mask = ~real_mask

    gap_pairs = [
        ("delta_H", idx_o1, idx_o2),
        ("delta_K", idx_o2s, idx_o2),
        ("delta_I_CS_rate", idx_o2, obs_e2.index("C-S(derived,rate)")),
        ("delta_I_CG_rate", idx_o2, obs_e2.index("C-G(derived,rate)")),
        ("delta_I_CSG_rate", idx_o2, obs_e2.index("C-SG(derived,rate)")),
    ]
    n_gaps = len(gap_pairs)
    gap_mean = np.empty((n_cond_e2, n_gaps), dtype=np.float64)
    gap_ci95_lo = np.empty((n_cond_e2, n_gaps), dtype=np.float64)
    gap_ci95_hi = np.empty((n_cond_e2, n_gaps), dtype=np.float64)
    gap_ci90_lo = np.empty((n_cond_e2, n_gaps), dtype=np.float64)
    gap_ci90_hi = np.empty((n_cond_e2, n_gaps), dtype=np.float64)
    gap_p_tost = np.empty((n_cond_e2, n_gaps), dtype=np.float64)
    gap_p_subst = np.empty((n_cond_e2, n_gaps), dtype=np.float64)
    gap_outcome_raw = np.empty((n_cond_e2, n_gaps), dtype=object)

    # 10,000 resamples give min continuity-corrected p = 1e-4, resolving Holm across <= 500 cells.
    n_tost_boot = 10_000 if n_cond_e2 >= 20 else 2000
    rng_tost = make_rngs(
        grid_cfg.phase,
        _provenance_hash(grid_cfg, obs_cfg, "summary"),
        int(grid_cfg.seeds.eval_seeds()[0]),
        stream="tost_bootstrap",
    ).numpy_rng
    for gi, (_, ia, ib) in enumerate(gap_pairs):
        for ci in range(n_cond_e2):
            diffs = pd_e2[ci, ia] - pd_e2[ci, ib]
            if np.isnan(diffs).any():
                gap_mean[ci, gi] = math.nan
                gap_ci95_lo[ci, gi] = math.nan
                gap_ci95_hi[ci, gi] = math.nan
                gap_ci90_lo[ci, gi] = math.nan
                gap_ci90_hi[ci, gi] = math.nan
                gap_p_tost[ci, gi] = 1.0
                gap_p_subst[ci, gi] = 1.0
                gap_outcome_raw[ci, gi] = "inconclusive"
            else:
                res_t = tost_equivalence(
                    diffs, sesoi=sesoi, n_resamples=n_tost_boot, method="bootstrap", rng=rng_tost
                )
                gap_mean[ci, gi] = res_t.mean_diff
                gap_ci95_lo[ci, gi] = res_t.ci95_low
                gap_ci95_hi[ci, gi] = res_t.ci95_high
                gap_ci90_lo[ci, gi] = res_t.ci90_low
                gap_ci90_hi[ci, gi] = res_t.ci90_high
                gap_p_tost[ci, gi] = res_t.p_tost
                gap_p_subst[ci, gi] = _bootstrap_substantial_pvalue(
                    diffs, sesoi, n_resamples=n_tost_boot, rng=rng_tost
                )
                gap_outcome_raw[ci, gi] = res_t.outcome

    # Apply Holm correction separately within primary realistic family and stress family.
    gap_p_holm = np.ones_like(gap_p_tost)
    gap_p_subst_holm = np.ones_like(gap_p_subst)
    gap_outcome = np.full((n_cond_e2, n_gaps), "inconclusive", dtype=object)
    for gi in range(n_gaps):
        for fam_mask in (real_mask, stress_mask):
            idx_fam = np.flatnonzero(fam_mask)
            if idx_fam.size == 0:
                continue
            p_eq_adj = holm_correction(gap_p_tost[idx_fam, gi])
            p_sub_adj = holm_correction(gap_p_subst[idx_fam, gi])
            gap_p_holm[idx_fam, gi] = p_eq_adj
            gap_p_subst_holm[idx_fam, gi] = p_sub_adj
            for local_i, ci in enumerate(idx_fam):
                if p_eq_adj[local_i] < 0.05:
                    gap_outcome[ci, gi] = "negligible"
                elif p_sub_adj[local_i] < 0.05:
                    gap_outcome[ci, gi] = "substantial"
                else:
                    gap_outcome[ci, gi] = "inconclusive"

    # Explicit coordinate lookup for UEA summaries (avoid positional assumptions).
    uea_m_coords = [str(m) for m in e2.coords["uea_method"].values]
    uea_b_coords = [float(b) for b in e2.coords["bin_width_ms"].values]
    uea_nt_coords = [int(n) for n in e2.coords["n_trials_uea"].values]
    m_tbt = (
        uea_m_coords.index("analytic_trial_by_trial")
        if "analytic_trial_by_trial" in uea_m_coords
        else 0
    )
    b_1ms = int(np.argmin(np.abs(np.asarray(uea_b_coords) - 1.0)))
    b_5ms = int(np.argmin(np.abs(np.asarray(uea_b_coords) - 5.0)))
    nt_lo = 0
    nt_hi = len(uea_nt_coords) - 1

    uea_pow_arr = np.asarray(e2["uea_power"].values, dtype=np.float64)
    uea_pow_1ms_lo = uea_pow_arr[:, m_tbt, b_1ms, nt_lo, :].mean(axis=-1)
    uea_pow_1ms_hi = uea_pow_arr[:, m_tbt, b_1ms, nt_hi, :].mean(axis=-1)
    uea_pow_5ms_hi = uea_pow_arr[:, m_tbt, b_5ms, nt_hi, :].mean(axis=-1)
    o2_pd_mean = np.nanmean(pd_e2[:, idx_o2, :], axis=-1)
    o1_pd_mean = np.nanmean(pd_e2[:, idx_o1, :], axis=-1)

    dbu_sensitivity = []
    for u_th in (0.7, 0.8, 0.9):
        for p_th in (0.4, 0.5, 0.6):
            dbu_lo = int(np.sum((uea_pow_1ms_lo >= u_th) & (o2_pd_mean < p_th)))
            dbu_hi = int(np.sum((uea_pow_1ms_hi >= u_th) & (o2_pd_mean < p_th)))
            dbu_hi_real = int(np.sum(real_mask & (uea_pow_1ms_hi >= u_th) & (o2_pd_mean < p_th)))
            dbu_sensitivity.append(
                {
                    "uea_power_threshold": u_th,
                    "unreadable_pd_threshold": p_th,
                    "n_dbu_ntr_min_all": dbu_lo,
                    "n_dbu_ntr_max_all": dbu_hi,
                    "n_dbu_ntr_max_realistic": dbu_hi_real,
                    "frac_dbu_ntr_max_realistic": float(
                        dbu_hi_real / max(1, int(np.sum(real_mask)))
                    ),
                }
            )

    def _safe_mean(arr: np.ndarray) -> float:
        finite = arr[np.isfinite(arr)]
        return float(np.mean(finite)) if finite.size else math.nan

    obs_e4 = list(e4.coords["observer"].values)
    pd_e4 = np.asarray(e4["p_d"].values, dtype=np.float64)
    e4_means = {o_name: _safe_mean(pd_e4[:, oi, :]) for oi, o_name in enumerate(obs_e4)}

    power = compute_bootstrap_tost_power_analysis(e2, e4, grid_cfg=grid_cfg)
    pc_checks = evaluate_pc_checks(e1, e2, e4, grid_cfg=grid_cfg, obs_cfg=obs_cfg, e3=e3, e5=e5)
    bench = run_compute_benchmark(grid_cfg, obs_cfg) if run_benchmark else {}

    t1_emp_mean = e1["t1_emp_nway_inflation"].values.mean(axis=-1)
    t1_pred_val = e1["t1_pred_nway_inflation"].values
    t1_rel_err = float(
        np.max(np.abs(t1_emp_mean - t1_pred_val) / np.maximum(1.0, t1_pred_val))
    )
    t2_bias_err = float(
        np.max(
            np.abs(
                e1["t2_emp_null_rate_hz"].values.mean(axis=-1)
                - e1["t2_pred_null_rate_hz"].values
            )
        )
    )

    obs_e3 = list(e3.coords["observer"].values)
    e3_pd_means = {
        o: float(np.nanmean(e3["p_d"].values[:, i, :])) for i, o in enumerate(obs_e3)
    }
    e3_auc_means = {
        o: float(np.nanmean(e3["auc_binwise"].values[:, i, :])) for i, o in enumerate(obs_e3)
    }

    vars_e6 = list(e6.coords["variant"].values)
    obs_e6 = list(e6.coords["observer"].values)
    e6_m = [str(m) for m in e6.coords["uea_method"].values]
    e6_b = [float(b) for b in e6.coords["bin_width_ms"].values]
    e6_tbt = e6_m.index("analytic_trial_by_trial") if "analytic_trial_by_trial" in e6_m else 0
    e6_b1 = int(np.argmin(np.abs(np.asarray(e6_b) - 1.0)))
    e6_summary: dict[str, Any] = {}
    for vi, var in enumerate(vars_e6):
        e6_summary[var] = {
            "p_d_mean": {
                o: _safe_mean(e6["p_d"].values[:, vi, oi, :]) for oi, o in enumerate(obs_e6)
            },
            "far_nom_thresh_mean": {
                o: _safe_mean(e6["far_nom_thresh"].values[:, vi, oi, :])
                for oi, o in enumerate(obs_e6)
            },
            "uea_power_1ms": float(np.mean(e6["uea_power"].values[:, vi, e6_tbt, e6_b1, :])),
            "uea_fpr_1ms": _safe_mean(e6["uea_fpr"].values[:, vi, e6_tbt, e6_b1, :]),
        }

    agn_obs = list(e2.coords["agnostic_observer"].values)
    agn_summary = {}
    for ai, o_name in enumerate(agn_obs):
        oi = obs_e2.index(o_name)
        f_vals = np.asarray(e2["far_agnostic"].values[real_mask, ai, :], dtype=np.float64)
        f_fin = f_vals[np.isfinite(f_vals)]
        agn_summary[o_name] = {
            "threshold_agnostic": float(e2["threshold_agnostic"].values[ai]),
            "p_d_specific_mean": float(np.nanmean(pd_e2[real_mask, oi, :])),
            "p_d_agnostic_mean": float(np.nanmean(e2["p_d_agnostic"].values[real_mask, ai, :])),
            "far_agnostic_mean": float(np.mean(f_fin)) if f_fin.size else math.nan,
            "far_agnostic_median": float(np.median(f_fin)) if f_fin.size else math.nan,
            "far_agnostic_p90": float(np.quantile(f_fin, 0.90)) if f_fin.size else math.nan,
            "far_agnostic_max": float(np.max(f_fin)) if f_fin.size else math.nan,
        }

    report = {
        "phase": grid_cfg.phase,
        "alarm_mode": grid_cfg.evaluation.alarm_mode,
        "e1_summary": {
            "t1_max_rel_err": t1_rel_err,
            "t2_max_rate_err_hz": t2_bias_err,
            "t3_softplus_max_err": float(e1.attrs.get("t3_softplus_max_err", math.nan)),
            "t4_max_abs_diff": float(e1.attrs["t4_max_abs_diff"]),
            "t5_lorden_bound_hz": float(e1.attrs["t5_lorden_bound_hz"]),
            "t5_emp_far_hz": float(e1.attrs["t5_emp_far_hz"]),
            "t6_p_d_means": {
                str(dt_v): [float(x) for x in e1["t6_p_d"].values[di].mean(axis=-1)]
                for di, dt_v in enumerate(e1.coords["dt_ms"].values)
            },
            "pc1_min_pd": pc_checks["pc1"]["min_pd"],
            "pc1_strong_min_pd": pc_checks["pc1"]["strong_min_pd"],
            "pc2_mean_far_hz": pc_checks["pc2"]["mean_far_hz"],
            "pc2_uea_tbt_fpr": pc_checks["pc2"]["uea_tbt_fpr"],
            "pc3_uea_tbt_fpr": pc_checks["pc3"]["uea_tbt_fpr"],
            "pc3_uea_tavg_fpr": pc_checks["pc3"]["uea_tavg_fpr"],
        },
        "e2_summary": {
            "n_conditions": n_cond_e2,
            "n_realistic_conditions": int(np.sum(real_mask)),
            "o1_pd_realistic_mean": float(np.nanmean(o1_pd_mean[real_mask])),
            "o2_pd_realistic_mean": float(np.nanmean(o2_pd_mean[real_mask])),
            "uea_power_1ms_ntr_min_realistic_mean": float(np.mean(uea_pow_1ms_lo[real_mask])),
            "uea_power_1ms_ntr_max_realistic_mean": float(np.mean(uea_pow_1ms_hi[real_mask])),
            "uea_power_5ms_ntr_max_realistic_mean": float(np.mean(uea_pow_5ms_hi[real_mask])),
            "dbu_sensitivity": dbu_sensitivity,
            "condition_agnostic": agn_summary,
            "gap_outcomes_holm": {
                g_name: {
                    "mean_gap": float(np.nanmean(gap_mean[real_mask, gi])),
                    "n_negligible": int(np.sum(gap_outcome[real_mask, gi] == "negligible")),
                    "n_substantial": int(np.sum(gap_outcome[real_mask, gi] == "substantial")),
                    "n_inconclusive": int(np.sum(gap_outcome[real_mask, gi] == "inconclusive")),
                }
                for gi, (g_name, _, _) in enumerate(gap_pairs)
            },
            "gap_outcomes_unadjusted": {
                g_name: {
                    "mean_gap": float(np.nanmean(gap_mean[real_mask, gi])),
                    "n_negligible": int(np.sum(gap_outcome_raw[real_mask, gi] == "negligible")),
                    "n_substantial": int(np.sum(gap_outcome_raw[real_mask, gi] == "substantial")),
                    "n_inconclusive": int(np.sum(gap_outcome_raw[real_mask, gi] == "inconclusive")),
                }
                for gi, (g_name, _, _) in enumerate(gap_pairs)
            },
        },
        "e3_summary": {"p_d_means": e3_pd_means, "auc_means": e3_auc_means},
        "e4_summary": {"p_d_means": e4_means},
        "e6_summary": e6_summary,
        "pc_checks": pc_checks,
        "power_analysis": power,
        "compute_benchmark": bench,
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_ds = xr.Dataset(
        data_vars={
            "gap_mean": (("condition", "gap"), gap_mean),
            "gap_ci95_low": (("condition", "gap"), gap_ci95_lo),
            "gap_ci95_high": (("condition", "gap"), gap_ci95_hi),
            "gap_ci90_low": (("condition", "gap"), gap_ci90_lo),
            "gap_ci90_high": (("condition", "gap"), gap_ci90_hi),
            "gap_p_tost": (("condition", "gap"), gap_p_tost),
            "gap_p_tost_holm": (("condition", "gap"), gap_p_holm),
            "gap_p_subst": (("condition", "gap"), gap_p_subst),
            "gap_p_subst_holm": (("condition", "gap"), gap_p_subst_holm),
            "gap_outcome": (("condition", "gap"), gap_outcome),
            "gap_outcome_unadjusted": (("condition", "gap"), gap_outcome_raw),
            "o2_pd_mean": (("condition",), o2_pd_mean),
            "o1_pd_mean": (("condition",), o1_pd_mean),
            "uea_power_1ms_ntr_min": (("condition",), uea_pow_1ms_lo),
            "uea_power_1ms_ntr_max": (("condition",), uea_pow_1ms_hi),
            "uea_power_5ms_ntr_max": (("condition",), uea_pow_5ms_hi),
            "realistic_mask": (("condition",), real_mask),
        },
        coords={
            "condition": e2.coords["condition"].values,
            "gap": np.array([g[0] for g in gap_pairs], dtype=object),
        },
        attrs={
            "experiment": f"{grid_cfg.phase}_summary",
            "report_json": str(report_json_path),
            "sesoi_pd": sesoi,
            "alarm_mode": grid_cfg.evaluation.alarm_mode,
            "pc_all_passed": bool(pc_checks["all_passed"]),
        },
    )
    out_zarr = save_results_zarr(
        summary_ds,
        output_path,
        phase=grid_cfg.phase,
        config_hash=_provenance_hash(grid_cfg, obs_cfg, "summary"),
    )
    if strict_pc_gate and not pc_checks["all_passed"]:
        raise RuntimeError(
            f"PC1-PC4 control gate failed: {json.dumps(pc_checks, sort_keys=True)}"
        )
    return out_zarr


def run_e5_learned(
    grid_cfg: GridConfig,
    obs_cfg: ObserversConfig,
    output_path: Path,
    *,
    observers_yaml_path: Path | None = None,
    e2_path: Path | None = None,
    report_json_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    device: str = "auto",
    workers: int = 1,
    max_epochs: int | None = None,
    n_train_sequences: int | None = None,
    n_val_sequences: int | None = None,
    allow_unfrozen: bool = False,
) -> Path:
    """Train L-SNN and L-GRU on development seeds and evaluate across realistic conditions."""
    del observers_yaml_path
    _ensure_phase_execution_allowed(grid_cfg, allow_unfrozen=allow_unfrozen)
    train_cfg = LearnedTrainingConfig.from_observers_config(obs_cfg)
    if max_epochs is not None:
        train_cfg = dataclasses.replace(train_cfg, max_epochs=int(max_epochs))

    all_e2_conds, _ = _build_e2_conditions(grid_cfg)
    real_conds = [c for c in all_e2_conds if c.gen_params.cv_g <= 0.5 + 1e-12]
    if not real_conds:
        real_conds = all_e2_conds
    in_channels = max(c.gen_params.n_neurons for c in real_conds)

    short_mode = grid_cfg.ongoing_duration_s <= 5.0
    n_tr_seq = (
        int(n_train_sequences)
        if n_train_sequences is not None
        else (24 if short_mode else 512)
    )
    n_va_seq = (
        int(n_val_sequences)
        if n_val_sequences is not None
        else (8 if short_mode else 96)
    )

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, int(workers)))
    try:
        families = ("L-SNN", "L-GRU")
        seq_by_family = {
            "L-SNN": obs_cfg.learned.lsnn_sequence_s,
            "L-GRU": obs_cfg.learned.lgru_sequence_s,
        }
        models = {}
        train_reports: dict[str, dict[str, Any]] = {}
        delay_report: dict[str, Any] = {}
        delay_arrays: dict[str, np.ndarray] = {}

        for fam_idx, fam in enumerate(families):
            model = build_learned_observer(
                fam,
                obs_cfg,
                in_channels=in_channels,
                dt_s=grid_cfg.dt_s,
                init_seed=fam_idx,
            )
            seq_s = (
                min(grid_cfg.ongoing_duration_s, seq_by_family[fam])
                if short_mode
                else seq_by_family[fam]
            )
            ckpt = (
                checkpoint_dir / f"{fam.lower().replace('-', '_')}.pt"
                if checkpoint_dir is not None
                else None
            )
            train_reports[fam] = train_learned_observer(
                model,
                grid_cfg,
                train_cfg=train_cfg,
                device=device,
                n_train_sequences=n_tr_seq,
                n_val_sequences=n_va_seq,
                sequence_s=seq_s,
                checkpoint_path=ckpt,
                use_curriculum=not short_mode,
                train_phase="dev",
            )
            models[fam] = model
            if isinstance(model, LSNNObserver):
                insp = inspect_delay_structure(model)
                delay_arrays["delays_ms_rounded"] = insp.pop("delays_ms_rounded")
                delay_arrays["delays_ms_continuous"] = insp.pop("delays_ms_continuous")
                delay_arrays["init_delays_ms"] = insp.pop("init_delays_ms")
                delay_arrays["delay_shift_ms"] = insp.pop("delay_shift_ms")
                delay_arrays["branch_weight_l2"] = insp.pop("branch_weight_l2")
                delay_arrays["branch_weight_signed"] = insp.pop("branch_weight_signed")
                delay_report = insp

        # Reuse O2 metrics from e2_path only when provenance, phase, and seed axis match exactly.
        e2_lookup: dict[str, dict[str, np.ndarray]] = {}
        eval_seeds = grid_cfg.seeds.eval_seeds()
        cal_seeds = grid_cfg.seeds.calibration_seeds()
        expected_e2_hash = _provenance_hash(grid_cfg, obs_cfg, "e2_readability")
        if e2_path is not None and e2_path.exists():
            e2_ds = load_results_zarr(e2_path)
            e2_obs = [str(o) for o in e2_ds.coords["observer"].values]
            provenance_ok = (
                e2_ds.attrs.get("phase") == grid_cfg.phase
                and e2_ds.attrs.get("config_hash") == expected_e2_hash
                and "O2" in e2_obs
                and list(e2_ds.coords["seed"].values) == list(eval_seeds)
            )
            if provenance_ok:
                io2 = e2_obs.index("O2")
                for ci_e, cname in enumerate(e2_ds.coords["condition"].values):
                    e2_lookup[str(cname)] = {
                        "p_d": np.asarray(e2_ds["p_d"].values[ci_e, io2], dtype=np.float64),
                        "far_achieved": np.asarray(
                            e2_ds["far_achieved"].values[ci_e, io2], dtype=np.float64
                        ),
                        "latency_median_s": np.asarray(
                            e2_ds["latency_median_s"].values[ci_e, io2], dtype=np.float64
                        ),
                        "auc_binwise": np.asarray(
                            e2_ds["auc_binwise"].values[ci_e, io2], dtype=np.float64
                        ),
                        "threshold_calibrated": np.array(
                            [float(e2_ds["threshold_calibrated"].values[ci_e, io2])],
                            dtype=np.float64,
                        ),
                    }

        ev_cfg = grid_cfg.evaluation

        # Calibrate pooled condition-agnostic thresholds for L-SNN and L-GRU on stratified subset.
        cal_subset = _select_stratified_realistic_subset(
            real_conds,
            list(range(len(real_conds))),
            max_conditions=24,
            seed_phase=grid_cfg.phase,
            config_hash=grid_cfg.config_hash(),
            seed=int(cal_seeds[0]),
        )
        cal_scores_agn: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
            fam: [] for fam in families
        }
        for c_sub in cal_subset:
            cb, ct = _generate_seed_stacked(c_sub, grid_cfg.phase, cal_seeds, stream="calibration")
            s_mask = ct.S.clone()
            for fam in families:
                cal_scores_agn[fam].append((models[fam].score(cb), s_mask))
            del cb, ct
        agn_map: dict[str, float] = {}
        agn_thresholds = np.empty(len(families), dtype=np.float64)
        for fi, fam in enumerate(families):
            cal_agn = calibrate_threshold(
                cal_scores_agn[fam],
                dt=grid_cfg.dt_s,
                target_far_hz=ev_cfg.target_far_hz,
                refractory_s=ev_cfg.refractory_s,
                latency_budget_s=ev_cfg.latency_budget_s,
                pre_window_s=ev_cfg.pre_window_s,
                alarm_mode=ev_cfg.alarm_mode,
                include_initial_episode=False,
            )
            agn_thresholds[fi] = float(cal_agn.threshold)
            agn_map[fam] = float(cal_agn.threshold)
        del cal_scores_agn
        gc.collect()

        obs_eval_names = ["O2", "L-SNN", "L-GRU"]
        n_cond, n_obs, n_seed = len(real_conds), len(obs_eval_names), len(eval_seeds)
        p_d = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
        far_ach = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
        lat_med = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
        auc_bin = np.empty((n_cond, n_obs, n_seed), dtype=np.float64)
        thresh_cal = np.empty((n_cond, n_obs), dtype=np.float64)
        p_d_agn = np.empty((n_cond, len(families), n_seed), dtype=np.float64)
        far_agn = np.empty((n_cond, len(families), n_seed), dtype=np.float64)

        for ci, cond in enumerate(real_conds):
            cal_b, cal_t = _generate_seed_stacked(
                cond, grid_cfg.phase, cal_seeds, stream="calibration"
            )
            ev_b, ev_t = _generate_seed_stacked(cond, grid_cfg.phase, eval_seeds, stream="eval")
            for oi, o_name in enumerate(obs_eval_names):
                if o_name == "O2" and cond.name in e2_lookup:
                    cached = e2_lookup[cond.name]
                    p_d[ci, oi] = cached["p_d"]
                    far_ach[ci, oi] = cached["far_achieved"]
                    lat_med[ci, oi] = cached["latency_median_s"]
                    auc_bin[ci, oi] = cached["auc_binwise"]
                    thresh_cal[ci, oi] = float(cached["threshold_calibrated"][0])
                    continue
                if o_name == "O2":
                    sc_cal = _score_observer_raw(
                        "O2", cond, cal_b, grid_cfg=grid_cfg, obs_cfg=obs_cfg, truth=cal_t
                    )
                    sc_ev = _score_observer_raw(
                        "O2", cond, ev_b, grid_cfg=grid_cfg, obs_cfg=obs_cfg, truth=ev_t
                    )
                    auc_lag_steps = 0
                else:
                    mdl = models[o_name]
                    sc_cal = mdl.score(cal_b)
                    sc_ev = mdl.score(ev_b)
                    auc_lag_steps = round(mdl.train_lag_s / cond.gen_params.dt)

                cal = calibrate_threshold(
                    sc_cal,
                    cal_t,
                    dt=cond.gen_params.dt,
                    target_far_hz=ev_cfg.target_far_hz,
                    refractory_s=ev_cfg.refractory_s,
                    latency_budget_s=ev_cfg.latency_budget_s,
                    pre_window_s=ev_cfg.pre_window_s,
                    alarm_mode=ev_cfg.alarm_mode,
                    include_initial_episode=False,
                )
                res = _evaluate_per_seed_scores(
                    sc_ev,
                    ev_t,
                    cal.threshold,
                    n_seeds=n_seed,
                    n_trials_per_seed=cond.n_trials,
                    dt=cond.gen_params.dt,
                    refractory_s=ev_cfg.refractory_s,
                    latency_budget_s=ev_cfg.latency_budget_s,
                    pre_window_s=ev_cfg.pre_window_s,
                    alarm_mode=ev_cfg.alarm_mode,
                    auc_lag_steps=auc_lag_steps,
                )
                p_d[ci, oi] = res["p_d"]
                far_ach[ci, oi] = res["far_achieved"]
                lat_med[ci, oi] = res["latency_median_s"]
                auc_bin[ci, oi] = res["auc_binwise"]
                thresh_cal[ci, oi] = float(cal.threshold)

                if o_name in agn_map:
                    fi = families.index(o_name)
                    res_a = _evaluate_per_seed_scores(
                        sc_ev,
                        ev_t,
                        agn_map[o_name],
                        n_seeds=n_seed,
                        n_trials_per_seed=cond.n_trials,
                        dt=cond.gen_params.dt,
                        refractory_s=ev_cfg.refractory_s,
                        latency_budget_s=ev_cfg.latency_budget_s,
                        pre_window_s=ev_cfg.pre_window_s,
                        alarm_mode=ev_cfg.alarm_mode,
                        auc_lag_steps=auc_lag_steps,
                    )
                    p_d_agn[ci, fi] = res_a["p_d"]
                    far_agn[ci, fi] = res_a["far_achieved"]

        # Holm-adjusted TOST gap decomposition (Delta_I = O2 - learned) across realistic conditions.
        sesoi = ev_cfg.sesoi_pd
        n_tost_boot = 10_000 if n_cond >= 20 else 2000
        rng_tost = make_rngs(
            grid_cfg.phase,
            _provenance_hash(grid_cfg, obs_cfg, "e5_learned"),
            int(eval_seeds[0]),
            stream="tost_bootstrap",
        ).numpy_rng
        gap_names = ["delta_I_LSNN", "delta_I_LGRU"]
        gap_mean = np.empty((n_cond, 2), dtype=np.float64)
        gap_ci95_lo = np.empty((n_cond, 2), dtype=np.float64)
        gap_ci95_hi = np.empty((n_cond, 2), dtype=np.float64)
        gap_p_tost = np.empty((n_cond, 2), dtype=np.float64)
        gap_p_subst = np.empty((n_cond, 2), dtype=np.float64)
        gap_outcome_raw = np.empty((n_cond, 2), dtype=object)

        for gi, fam_obs_idx in enumerate((1, 2)):
            for ci in range(n_cond):
                diffs = p_d[ci, 0] - p_d[ci, fam_obs_idx]
                if np.isnan(diffs).any():
                    gap_mean[ci, gi] = math.nan
                    gap_ci95_lo[ci, gi] = math.nan
                    gap_ci95_hi[ci, gi] = math.nan
                    gap_p_tost[ci, gi] = 1.0
                    gap_p_subst[ci, gi] = 1.0
                    gap_outcome_raw[ci, gi] = "inconclusive"
                else:
                    tost = tost_equivalence(
                        diffs,
                        sesoi=sesoi,
                        n_resamples=n_tost_boot,
                        method="bootstrap",
                        rng=rng_tost,
                    )
                    gap_mean[ci, gi] = tost.mean_diff
                    gap_ci95_lo[ci, gi] = tost.ci95_low
                    gap_ci95_hi[ci, gi] = tost.ci95_high
                    gap_p_tost[ci, gi] = tost.p_tost
                    gap_p_subst[ci, gi] = _bootstrap_substantial_pvalue(
                        diffs, sesoi, n_resamples=n_tost_boot, rng=rng_tost
                    )
                    gap_outcome_raw[ci, gi] = tost.outcome

        gap_p_holm = np.column_stack(
            [holm_correction(gap_p_tost[:, 0]), holm_correction(gap_p_tost[:, 1])]
        )
        gap_p_subst_holm = np.column_stack(
            [holm_correction(gap_p_subst[:, 0]), holm_correction(gap_p_subst[:, 1])]
        )
        gap_outcome = np.empty((n_cond, 2), dtype=object)
        for gi in range(2):
            for ci in range(n_cond):
                if gap_p_holm[ci, gi] < 0.05:
                    gap_outcome[ci, gi] = "negligible"
                elif gap_p_subst_holm[ci, gi] < 0.05:
                    gap_outcome[ci, gi] = "substantial"
                else:
                    gap_outcome[ci, gi] = "inconclusive"

        # Inline PC4 optimality check: learned causal observers must not significantly beat O2.
        t_crit = float(scipy.stats.t.ppf(0.975, df=max(1, n_seed - 1)))
        pc4_exceed = 0
        pc4_max_raw = -math.inf
        pc4_max_lo95 = -math.inf
        for fam_obs_idx in (1, 2):
            for ci in range(n_cond):
                diff_ex = p_d[ci, fam_obs_idx] - p_d[ci, 0]
                finite = diff_ex[np.isfinite(diff_ex)]
                if finite.size < 2:
                    continue
                m_ex = float(np.mean(finite))
                se_ex = float(np.std(finite, ddof=1) / math.sqrt(finite.size))
                lo95_ex = m_ex - t_crit * se_ex
                pc4_max_raw = max(pc4_max_raw, m_ex)
                pc4_max_lo95 = max(pc4_max_lo95, lo95_ex)
                if lo95_ex > 0.0:
                    pc4_exceed += 1
        pc4_summary = {
            "passed": bool(pc4_exceed == 0),
            "n_significant_exceed_o2": pc4_exceed,
            "max_raw_excess": 0.0 if pc4_max_raw == -math.inf else pc4_max_raw,
            "max_lower95_excess": 0.0 if pc4_max_lo95 == -math.inf else pc4_max_lo95,
        }

        lsnn_delays = delay_arrays["delays_ms_rounded"]
        n_chan, n_branch = lsnn_delays.shape
        ds = xr.Dataset(
            data_vars={
                "p_d": (("condition", "observer", "seed"), p_d),
                "far_achieved": (("condition", "observer", "seed"), far_ach),
                "latency_median_s": (("condition", "observer", "seed"), lat_med),
                "auc_binwise": (("condition", "observer", "seed"), auc_bin),
                "threshold_calibrated": (("condition", "observer"), thresh_cal),
                "p_d_agnostic": (("condition", "learned_observer", "seed"), p_d_agn),
                "far_agnostic": (("condition", "learned_observer", "seed"), far_agn),
                "threshold_agnostic": (("learned_observer",), agn_thresholds),
                "gap_mean": (("condition", "gap"), gap_mean),
                "gap_ci95_low": (("condition", "gap"), gap_ci95_lo),
                "gap_ci95_high": (("condition", "gap"), gap_ci95_hi),
                "gap_p_tost": (("condition", "gap"), gap_p_tost),
                "gap_p_tost_holm": (("condition", "gap"), gap_p_holm),
                "gap_p_subst": (("condition", "gap"), gap_p_subst),
                "gap_p_subst_holm": (("condition", "gap"), gap_p_subst_holm),
                "gap_outcome": (("condition", "gap"), gap_outcome),
                "gap_outcome_unadjusted": (("condition", "gap"), gap_outcome_raw),
                "lsnn_delays_ms": (("channel", "branch"), lsnn_delays),
                "lsnn_delays_continuous_ms": (
                    ("channel", "branch"),
                    delay_arrays["delays_ms_continuous"],
                ),
                "lsnn_init_delays_ms": (("channel", "branch"), delay_arrays["init_delays_ms"]),
                "lsnn_delay_shift_ms": (("channel", "branch"), delay_arrays["delay_shift_ms"]),
                "lsnn_branch_weight_l2": (("channel", "branch"), delay_arrays["branch_weight_l2"]),
                "lsnn_branch_weight_signed": (
                    ("channel", "branch"),
                    delay_arrays["branch_weight_signed"],
                ),
                **_condition_coord_vars(real_conds),
            },
            coords={
                "condition": np.array([c.name for c in real_conds], dtype=object),
                "observer": np.array(obs_eval_names, dtype=object),
                "learned_observer": np.array(list(families), dtype=object),
                "gap": np.array(gap_names, dtype=object),
                "seed": np.array(eval_seeds, dtype=np.int64),
                "channel": np.arange(n_chan, dtype=np.int64),
                "branch": np.arange(n_branch, dtype=np.int64),
            },
            attrs={
                "experiment": "E5_learned_observers",
                "role": train_cfg.role,
                "alarm_mode": ev_cfg.alarm_mode,
                "in_channels": in_channels,
                "sesoi_pd": sesoi,
                "pc4_passed": pc4_summary["passed"],
            },
        )

        if report_json_path is not None:
            agn_report: dict[str, Any] = {}
            for fi, fam in enumerate(families):
                f_vals = far_agn[:, fi, :]
                f_fin = f_vals[np.isfinite(f_vals)]
                agn_report[fam] = {
                    "threshold_agnostic": float(agn_thresholds[fi]),
                    "p_d_agnostic_mean": float(np.nanmean(p_d_agn[:, fi, :])),
                    "far_agnostic_mean": float(np.mean(f_fin)) if f_fin.size else math.nan,
                    "far_agnostic_median": float(np.median(f_fin)) if f_fin.size else math.nan,
                    "far_agnostic_p90": (
                        float(np.quantile(f_fin, 0.90)) if f_fin.size else math.nan
                    ),
                    "far_agnostic_max": float(np.max(f_fin)) if f_fin.size else math.nan,
                }
            e5_report = {
                "phase": grid_cfg.phase,
                "role": train_cfg.role,
                "alarm_mode": ev_cfg.alarm_mode,
                "in_channels": in_channels,
                "n_realistic_conditions": n_cond,
                "training": train_reports,
                "delay_inspection": delay_report,
                "eval_means": {
                    o: float(np.nanmean(p_d[:, oi, :])) for oi, o in enumerate(obs_eval_names)
                },
                "condition_agnostic": agn_report,
                "pc4": pc4_summary,
                "gaps": {
                    gname: {
                        "mean_gap": float(np.nanmean(gap_mean[:, gi])),
                        "n_negligible_holm": int(np.sum(gap_outcome[:, gi] == "negligible")),
                        "n_substantial_holm": int(np.sum(gap_outcome[:, gi] == "substantial")),
                        "n_inconclusive_holm": int(np.sum(gap_outcome[:, gi] == "inconclusive")),
                        "n_negligible_raw": int(np.sum(gap_outcome_raw[:, gi] == "negligible")),
                    }
                    for gi, gname in enumerate(gap_names)
                },
            }
            report_json_path.parent.mkdir(parents=True, exist_ok=True)
            report_json_path.write_text(json.dumps(e5_report, indent=2), encoding="utf-8")

        return save_results_zarr(
            ds,
            output_path,
            phase=grid_cfg.phase,
            config_hash=_provenance_hash(grid_cfg, obs_cfg, "e5_learned"),
        )
    finally:
        torch.set_num_threads(prev_threads)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run readsync experiment blocks and aggregation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_block = sub.add_parser("run-block", help="Run a single synthetic experiment block.")
    p_block.add_argument(
        "--block",
        required=True,
        choices=[
            "e1_theory",
            "e2_readability",
            "e3_confound_lags",
            "e4_circuits",
            "e5_learned",
            "e6_robustness",
        ],
    )
    p_block.add_argument("--grid-config", type=Path, required=True)
    p_block.add_argument("--observers-config", type=Path, required=True)
    p_block.add_argument("--output", type=Path, required=True)
    p_block.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    p_block.add_argument("--allow-unfrozen", action="store_true")
    p_block.add_argument("--e2-zarr", type=Path, default=None)
    p_block.add_argument("--report-json", type=Path, default=None)
    p_block.add_argument("--checkpoint-dir", type=Path, default=None)
    p_block.add_argument("--device", type=str, default="auto")
    p_block.add_argument("--max-epochs", type=int, default=None)

    p_agg = sub.add_parser("aggregate", help="Aggregate blocks, power analysis, and benchmarks.")
    p_agg.add_argument("--grid-config", type=Path, required=True)
    p_agg.add_argument("--observers-config", type=Path, required=True)
    p_agg.add_argument("--e1", type=Path, required=True)
    p_agg.add_argument("--e2", type=Path, required=True)
    p_agg.add_argument("--e3", type=Path, required=True)
    p_agg.add_argument("--e4", type=Path, required=True)
    p_agg.add_argument("--e6", type=Path, required=True)
    p_agg.add_argument("--e5", type=Path, default=None)
    p_agg.add_argument("--output", type=Path, required=True)
    p_agg.add_argument("--report-json", type=Path, required=True)
    p_agg.add_argument("--no-benchmark", action="store_true")
    p_agg.add_argument("--strict-pc-gate", action="store_true")
    p_agg.add_argument("--allow-unfrozen", action="store_true")

    args = parser.parse_args()
    grid_cfg = load_grid_config(args.grid_config)
    obs_cfg = load_observers_config(args.observers_config)

    if args.command == "run-block":
        if args.block == "e1_theory":
            run_e1_theory(grid_cfg, obs_cfg, args.output, allow_unfrozen=args.allow_unfrozen)
        elif args.block == "e2_readability":
            run_e2_readability(
                grid_cfg, obs_cfg, args.output, workers=args.workers,
                allow_unfrozen=args.allow_unfrozen,
            )
        elif args.block == "e3_confound_lags":
            run_e3_confound_and_lags(
                grid_cfg, obs_cfg, args.output, workers=args.workers,
                allow_unfrozen=args.allow_unfrozen,
            )
        elif args.block == "e4_circuits":
            run_e4_circuits(
                grid_cfg, obs_cfg, args.output, workers=args.workers,
                allow_unfrozen=args.allow_unfrozen,
            )
        elif args.block == "e5_learned":
            run_e5_learned(
                grid_cfg,
                obs_cfg,
                args.output,
                e2_path=args.e2_zarr,
                report_json_path=args.report_json,
                checkpoint_dir=args.checkpoint_dir,
                device=args.device,
                workers=args.workers,
                max_epochs=args.max_epochs,
                allow_unfrozen=args.allow_unfrozen,
            )
        elif args.block == "e6_robustness":
            run_e6_robustness(
                grid_cfg, obs_cfg, args.output, workers=args.workers,
                allow_unfrozen=args.allow_unfrozen,
            )
    elif args.command == "aggregate":
        aggregate_results(
            grid_cfg,
            obs_cfg,
            e1_path=args.e1,
            e2_path=args.e2,
            e3_path=args.e3,
            e4_path=args.e4,
            e6_path=args.e6,
            e5_path=args.e5,
            output_path=args.output,
            report_json_path=args.report_json,
            run_benchmark=not args.no_benchmark,
            strict_pc_gate=args.strict_pc_gate,
            allow_unfrozen=args.allow_unfrozen,
        )


__all__ = [
    "aggregate_results",
    "compute_bootstrap_tost_power_analysis",
    "evaluate_pc_checks",
    "run_compute_benchmark",
    "run_e1_theory",
    "run_e2_readability",
    "run_e3_confound_and_lags",
    "run_e4_circuits",
    "run_e5_learned",
    "run_e6_robustness",
]

if __name__ == "__main__":
    main()
