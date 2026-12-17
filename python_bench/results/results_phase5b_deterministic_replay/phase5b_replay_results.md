# Phase 5b — deterministic arbitration replay

Generated 2026-12-03 by `python_bench/phase5b_replay.py`, using the reusable engine `python_bench/replay_engine.py`. Runtime is about 2 min; no neural inference is run.

## 1. Why this phase exists

In the frozen runner, a SwiftF0 result becomes available at the end of its buffer plus the *measured* inference time for that hop (`thesis_recheck.py:303`). The guard's stale rule compares that availability time with the next onset, so run-to-run timing noise can flip individual accept/reject decisions.

For all Phase 5c and Phase 6 analyses, availability is now modelled as:

> buffer end + **1.9018 ms**

This is the Phase 4b median per-hop compute for the custom 128 ms path, taken from `../results_phase4b_timing_repeats/phase4b_modelled_inference_ms.json`. DSP availability is modelled the same way: window end + 0.0466 ms.

Measured timing stays reported separately: in Phase 4b, and in the frozen benchmark for Phase 4.

## 2. Engine and cache

`replay_engine.py` builds one compressed cache file per track in `results/replay_cache/` (64 MB in total). Each file holds:
- the MPM-1024 DSP proposals, with clarity and measured availability;
- the SwiftF0 96/128/192 ms frame results, with buffer end, measured availability and confidence;
- the spectral-flux and annotated onsets;
- the reference contour;
- the frozen scoring interval for each condition.

Each cache records the SHA-256 of the frozen CSVs it was built from. All 15 still match.

Arbitration always calls the **unmodified** `thesis_recheck.hybrid_arbitration`. Only the availability times passed into it change.

## 3. Validation

- **Measured-time replay reproduces the frozen benchmark exactly.** This covers all 12 guard variants and naive switching, in all 135 track×condition cells: 1,755 rows. The maximum metric difference is 0.0 and the accepted-correction counts are identical.
- **Determinism:** two complete runs wrote byte-identical output files (SHA-256 recorded in `phase5b_run_metadata.json`).
- **Independent check:** a separate script built the modelled-time records directly from the frozen CSVs, without the engine or cache. It checked 2 tracks × 3 conditions × 2 onset sources × 2 thresholds, 24 cells in all. RPA and accepted counts are identical to the engine.

## 4. Measured vs modelled timing

| Method | Cells with a different accepted count | Change per cell | Cells where RPA changes | Largest cell RPA change | Largest track-level RPA change |
|---|---:|---:|---:|---:|---:|
| Deployable guard (`spectral_flux`, 0.75, fallback) | 11 / 135 | 0 to +2 | 4 | 0.091 pp | 0.015 pp |
| Oracle-onset guard (0.75, fallback) | 15 / 135 | −1 to +3 | 6 | 0.113 pp | 0.013 pp |
| All 12 guard variants | ≤ 17 / 135 | −1 to +4 | ≤ 6 | ≤ 0.113 pp | ≤ 0.015 pp |
| Naive switching | n/a (no timing dependence) | n/a | 0 | 0 | 0 |

This is a different comparison from the earlier "±1–2" note, which compared two *measured* runs of one track. Here measured timing is compared with the fixed modelled time: −1 to +4 corrections per cell. The effect on accuracy is negligible either way. No track's condition-averaged RPA moves by more than 0.015 pp.

## 5. H3 re-tested on the deterministic replay

Deployable guard minus naive switching, per track averaged over conditions, n = 15. Statistics use the Phase 4 code: 10,000 bootstrap resamples, seed 20261203, re-seeded for each test. Phase 4 draws all its tests from one shared stream, so the CI edges here differ slightly from Phase 4's (RPA [−4.8, −2.9] there); point estimates and p-values are identical. Cite Phase 4's CI for H3.

| Metric | Timing | Mean diff | Median diff | 95% CI (median) | Tracks + / − | Wilcoxon p (raw) |
|---|---|---:|---:|---|---:|---:|
| RPA | measured | −4.08 pp | −3.61 pp | [−4.98, −2.88] | 0 / 15 | 6.1e-5 |
| RPA | modelled | −4.08 pp | −3.61 pp | [−4.97, −2.88] | 0 / 15 | 6.1e-5 |
| Overall accuracy | modelled | −1.53 pp | −1.55 pp | [−2.41, −0.87] | 2 / 13 | 6.1e-4 |
| Voicing false alarm | modelled | −1.21 pp | −1.23 pp | [−1.51, −1.01] | 0 / 15 | 6.1e-5 |
| Octave error | modelled | +0.52 pp | +0.30 pp | [+0.19, +1.06] | 15 / 0 | 6.1e-5 |

The Phase 4 H3 conclusion does not depend on measured timing noise.

## 6. Sensitivity to inference time

| Inference time (ms) | Deployable guard RPA | Deployable guard OA | Deployable guard accepted / cell | Oracle guard RPA | Oracle guard OA | Oracle guard accepted / cell |
|---|---:|---:|---:|---:|---:|---:|
| 0 (ideal) | 0.8343 | 0.5151 | 544.0 | 0.8305 | 0.5137 | 473.8 |
| 1.90 (median, used from now on) | 0.8343 | 0.5151 | 544.0 | 0.8300 | 0.5134 | 470.7 |
| 2.91 (P99: median over 150 runs of each run's P99) | 0.8340 | 0.5150 | 541.7 | 0.8299 | 0.5134 | 469.2 |
| 3.34 (median over 150 runs of each run's maximum) | 0.8340 | 0.5150 | 541.7 | 0.8298 | 0.5133 | 468.5 |
| 11.90 (+10 stress) | 0.8328 | 0.5145 | 534.9 | 0.8280 | 0.5125 | 454.8 |
| 26.90 (+25 stress) | 0.8310 | 0.5135 | 523.1 | 0.8240 | 0.5109 | 429.9 |
| 51.90 (+50 stress) | 0.8279 | 0.5121 | 504.6 | 0.8176 | 0.5078 | 391.0 |

RPA and OA are track-level means, condition-averaged. Naive switching (RPA 0.8751) does not depend on timing.

- **Typical range (0 ms to the median per-run maximum of 3.34 ms):** the deployable guard changes by at most 0.03 pp RPA, and the oracle guard by at most 0.07 pp. This is not the absolute maximum: Phase 4b recorded four isolated single-hop spikes of 54–69 ms in about 4.2 million hops. Those are single hops, whereas the stress levels delay *every* result, so +50 ms is a deliberately pessimistic upper bound.
- **Under the +50 ms stress level:** more results go stale before the next onset. The deployable guard loses 0.64 pp; the oracle guard, which sees more onsets, loses 1.24 pp.

This is the first link to Phase 6: delaying neural results, for example by throttling, mainly costs accuracy through the stale rule.

## 7. Consequences

- **Phase 5c and Phase 6 use `replay_engine.Cell(..., timing=1.9018)`** (modelled median) as the deterministic default. Measured-time replay remains available as a validation mode.
- **The thesis can say:** "arbitration results are computed by deterministic replay with a fixed modelled inference time; replacing it with the measured per-hop times changes no track-level RPA by more than 0.015 pp."
- **Limits:** the modelled time is one machine's median, single-threaded Python/ONNX timing on the clean condition (Phase 4b). It is not a Rust/Godot or cross-device figure.

## Files

| File | Contents |
|---|---|
| `phase5b_validation.csv` | Measured-time replay vs frozen (1,755 rows, all diffs 0) |
| `phase5b_replay_metrics.csv` | All 13 hybrids × 135 cells × {measured, modelled median}, with correction latencies |
| `phase5b_measured_vs_modelled.csv` | Per-method change summary |
| `phase5b_h3_retest.csv` | H3 paired statistics under both timings |
| `phase5b_sensitivity.csv`, `phase5b_sensitivity_summary.csv` | Inference-time sensitivity |
| `phase5b_run_metadata.json` | Timing levels, environment, output hashes |
