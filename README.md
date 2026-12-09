# Can a Neuron Read Spike Synchrony in a Single Trial? Offline Detectability vs Online Readability

Spike-synchrony assemblies can be detected offline, by trial-averaged unitary-event analysis (UEA), yet remain unreadable by a neuron in a single trial. This project quantifies that gap. It uses a rate-compensated Markov-modulated synthetic generator with exact causal and hindsight observers (O1 smoother, O2 forward filter), delay-and-coincidence circuits, learned observers, and a held-out real-data check.

The gap between offline detectability and online readability splits into hindsight (Δ_H), rate knowledge (Δ_K) and implementation (Δ_I) terms. Detection probability is compared at a matched false-alarm rate (0.1 Hz) within a 100 ms window.

![F1: schematic](assets/img/f1_schematic.png)

## Results

Confirmatory synthetic run (seeds >= 100,000) and one held-out real-data session. All four positive controls passed.

**Theory matches simulation.** Chance-coincidence inflation matches the prediction (1.94 predicted, 1.91 measured), and the readability bound tracks the simulated causal detection probability.

![F2](assets/img/f2_theory_vs_sim.png)

**Detectable does not mean readable.** In 166 of 288 realistic conditions (57.6%), UEA power is at least 0.8 while the single-trial causal detection probability is below 0.5. Causal readability reaches 0.5 only for large, highly participating assemblies.

![F3](assets/img/f3_readability_map.png)

**The gap is mostly hindsight.**
- Hindsight costs about 0.06 to 0.08 detection probability.
- Rate knowledge costs essentially nothing (0.00 to 0.003).
- Causal lag is expensive: detection falls from 0.35 to 0.02 at 100 ms lag, while binwise AUC rises from 0.83 to 0.89. AUC therefore overstates online readability.

![F4](assets/img/f4_gap_decomposition.png)

**Simple circuits get close to the causal bound.** Mean detection probability against O2 at 0.466: tuned C-G 0.444, tuned C-S 0.408, derived circuits 0.37 to 0.39. Spiking implementations are much weaker (0.15 to 0.19, except C-G at about 0.36). Bounding the output timescale is essential. Timing jitter is damaging: 1 ms jitter cuts O2 detection from 0.35 to 0.10.

![F5](assets/img/f5_circuit_tradeoff.png)

**Learned observers underperform.** Mean detection probability in realistic conditions is 0.036 (L-SNN) and 0.081 (L-GRU), against 0.185 for O2. The L-SNN delays barely moved from initialisation and training stopped early, so these networks look undertrained and say little about what learned circuits can achieve.

![F6](assets/img/f6_learned_observers.png)

**Real data (held-out session, 30 pairs, 24 with unitary events, 126 events).**

| Observer | Readable fraction (real) | Dither null | Paired difference |
|---|---|---|---|
| O2f (fitted forward filter) | 0.42 [0.27, 0.58] | 0.03 | +0.39 [0.25, 0.53] |
| C-S circuit | 0.63 [0.48, 0.77] | 0.05 | +0.58 [0.43, 0.71] |

Held-out false-alarm rates were 0.080 and 0.098 against a 0.10 target. The fitted gain variability has a median of 0.18, inside the realistic range. An exploratory extrapolation suggests single-input assemblies plateau near 0.3 detection probability up to N = 50, while 60%-participation assemblies reach 0.5 at N = 10.

![F7](assets/img/f7_realdata.png)

## Discussion

Detectability by trial-averaged UEA does not imply single-trial readability. Most of the gap comes from causality and timing precision, not from missing rate information. A delay-and-coincidence circuit with a bounded output timescale recovers most of the achievable causal readability, and held-out real events are readable far above a dither null. Whether real assemblies are large and participatory enough to be read in a single trial remains open, because that extrapolation is exploratory.

## Limitations

- **Gap labels:** the "substantial" gap classification cannot resolve in the 288-cell realistic family (bootstrap p-values bottom out at 2e-4, and Holm gives a floor of 0.058). Point estimates and intervals are unaffected, and "negligible" labels are valid. Realistic-cell "substantial" counts should be disregarded until the test is re-run with more resamples.
- **Controls:** the aggregate control gate does not scan the learned-observer results. A separate check shows no learned observer credibly exceeds O2 (largest lower 95% bound 0.0005).
- **Process:** the confirmatory run used code that was amended after the first preregistration freeze, and no second freeze preceded it. The control-gate definitions (PC1, PC2, PC4) were re-specified after the pilot.
- **Real data:** a single held-out session with 24 usable pairs, now spent. Fitted timescales are degenerate for pairs with near-zero gain variability, so use medians.

## Reproducing

```bash
uv sync
uv run pytest -m "not slow"
uv run snakemake pilot --snakefile workflow/Snakefile --cores 4 --config workers=4
uv run snakemake confirmatory_with_e5 --snakefile workflow/Snakefile --cores 4 --config workers=4 e5_device=cpu
uv run snakemake realdata_partA --snakefile workflow/Snakefile --cores 4
```

Everything runs on the CPU except optional network training, which `e5_device=cpu` keeps on the CPU. Results and figures are written to `results/` and `figures/`, which are not tracked. The images above are copies in `assets/img/`.
