# Phase 4 — primary statistical results (full 15-track GuitarSet benchmark)

**Generated:** 2026-12-03, by `python_bench/phase4_statistics.py` (deterministic; two runs give byte-identical output).
**Inputs (frozen, unmodified; SHA-256 checked before and after):** `ALL_TRACKS_summary.csv` (2,970 rows), per-track `*_timing_dsp.csv` and `*_timing_swiftf0.csv`, and `../phase2_guitarset_selection_audit.csv`.
**Scope reference:** hypotheses H1–H4 in `thesis_pitch/docs/THESIS_NARROWED_SCOPE.md` §4, fixed before this analysis.

All figures below are **full-15 results**. Earlier five-track pilot figures are not used here.

---

## 1. Method in brief

| Item | Setting |
|---|---|
| Statistical unit | Recording (track), n = 15 paired tracks. No per-frame or per-note observation is treated as independent |
| Pairing | Same track and same condition only |
| Primary view | `condition_average`: each track's mean over the 9 conditions, per method, then 15 paired differences |
| Secondary view | `per_condition`: 15 paired differences in each of the 9 conditions |
| Difference | A − B (method A minus method B, as listed per hypothesis) |
| Interval | Percentile bootstrap 95% CI of the **median** paired difference (the mean's CI is also in the CSV); 10,000 resamples of tracks, `numpy.random.default_rng(20261203)`, one random stream shared by all tests in table order. Later phases re-seed per test, so a CI recomputed there for the same comparison can differ slightly at its edges; point estimates and p-values are unaffected |
| Test | Wilcoxon signed-rank, two-sided, `zero_method="wilcox"` (exact for n = 15 without ties) |
| Effect size | Matched-pairs rank-biserial r; labelled "too few non-zero pairs" when fewer than 6 tracks differ |
| Multiplicity | Holm across the 6 pre-registered primary condition-average tests; Holm within each comparison × metric over the 9 per-condition tests; secondary condition-average metrics Holm-corrected within each comparison and labelled **exploratory** |

The smallest attainable exact two-sided p with n = 15 is 2/2¹⁵ ≈ 0.00006, which is why many values show as p ≈ 0.0001.

**How accuracy is scored (read before interpreting any accuracy figure):** every method is scored at the timestamp its estimate *represents*, not when the estimate becomes available. Accuracy is therefore latency-compensated, and latency is reported separately (§3). For the hybrids this means the score describes the **corrected trace**: a neural correction is written back to the DSP frame it describes, about 66 ms in the past. A live display at time *t* would still show the uncorrected DSP value for that frame. Accuracy and latency must therefore always be read together.

**Acceptance checks (all passed):** the 15 tracks equal the locked manifest; 9 conditions; 22 methods; 2,970/2,970 rows; all 60 primary rows have 15 pairs (no missing pairs); one condition-average value per track per method; seed and repetitions recorded in `phase4_run_metadata.json`.

---

## 2. Primary results (condition-averaged, n = 15)

| ID | Comparison (A vs B) | Metric | Mean A | Mean B | Median Δ (A−B) | 95% CI | Tracks A>B / A<B | p (Holm) | r |
|---|---|---|---:|---:|---:|---|---|---:|---|
| H1 | SwiftF0 128 ms vs 96 ms | RPA | 0.868 | 0.843 | **+2.4 pp** | [+1.1, +3.1] | 14 / 1 | 0.0007 | large |
| H2a | MPM 2048 vs 1024 | RPA | 0.755 | 0.739 | **+1.7 pp** | [+1.2, +1.9] | 15 / 0 | 0.0004 | large |
| H2b | YIN 2048 vs 1024 | RPA | 0.598 | 0.604 | +0.4 pp | [−2.8, +0.8] | 9 / 6 | 0.72 | small |
| H3 | Spectral-flux guard (c 0.75, fallback) vs naive switch | RPA | 0.834 | 0.875 | **−3.6 pp** | [−4.8, −2.9] | 0 / 15 | 0.0004 | large |
| H3 | same | Overall accuracy | 0.515 | 0.530 | **−1.5 pp** | [−2.3, −1.2] | 2 / 13 | 0.0018 | large |
| H4 | SwiftF0 128 ms vs official stream | RPA | 0.868 | 0.880 | **−0.7 pp** | [−2.0, −0.4] | 3 / 12 | 0.043 | large |

pp = percentage points. Figures: `phase4_fig_paired_rpa.png` (per-condition CIs) and `phase4_fig_accuracy_latency.png` (Pareto view).

### H1: neural buffer, 128 ms vs 96 ms — **supported**
- 128 ms has higher RPA in 14 of 15 tracks. The CI lies entirely above zero.
- The gain holds in 8 of 9 conditions after Holm correction. The exception is Soft +12 dB (formula), with median Δ +0.3 pp and Holm p = 0.72. The gain is largest at AWGN 0 dB (+4.1 pp).
- **Latency cost:** the only cost is startup, 130 ms vs 98 ms (+31.8 ms). Steady-state frame-to-result is practically identical (65.9 vs 65.8 ms; Δ = +0.16 ms). The reason is that both select the frame at position [−4], whose age (about 64 ms) does not depend on buffer length.
- Exploratory secondary results: 128 ms raises voicing recall (+2.2 pp) but also voicing false alarm (+1.8 pp), so overall accuracy does not change (Δ −0.2 pp, Holm p = 1.0). Octave and gross errors do not differ significantly after Holm correction.

### H2: DSP window, 2048 vs 1024 — **MPM: 2048 is better; YIN: no evidence of a difference**
- **MPM:** 2048 is better in all 15 tracks (+1.7 pp RPA). The gain comes from noisy conditions: Holm-significant at AWGN 10 dB, AWGN 0 dB and both hard-clip + AWGN conditions (+2.0 to +4.5 pp). It is not significant in clean, soft-clip or hard-clip-only conditions (+0.2 to +0.4 pp), nor at AWGN 20 dB (+0.8 pp, Holm p = 0.051). Exploratory: GPE (−1.1 pp), octave errors (−0.2 pp) and median cents error (−2.6 cents) also fall. The cost is startup, 46.6 vs 23.4 ms, plus about 0.02 ms more compute per hop.
- **YIN:** no difference in any condition after Holm correction. YIN in this runner voices every frame (voicing recall = voicing false alarm ≈ 1.0) and collapses in heavy noise (RPA ≈ 0.07–0.10 at AWGN 0 dB for both windows). Its window comparison is therefore dominated by the missing voicing decision, not by window length.
- **The low-E2 range limit is deterministic, not empirical.** The 1,024-sample window cannot represent F0 below 86.13 Hz; 2048 reaches 43.07 Hz. But this corpus contains almost no such frames (`phase4_low_register.csv`):
  - Of 48,441 scored reference frames, only **44 (0.09%)** lie between E2 − 50 cents and 86.13 Hz.
  - A further **321 frames (0.66%)** have reference values below 70 Hz. That is physically impossible in standard tuning. They most likely come from linear interpolation of GuitarSet string contours towards 0 Hz at contour edges (`thesis_recheck.py:788`); this is not yet verified against the raw JAMS contours. They affect all methods equally.
  - **Consequence:** the MPM 2048 gain is a noise-robustness effect, not evidence about low-E2 tracking. The thesis should state the E2 limit as a mathematical constraint, and that the corpus cannot test it empirically.

### H3: deployable guard vs naive switching — **naive switching is better (negative result for the guard)**
- The guard has **lower RPA on all 15 tracks** (−3.6 pp) and lower overall accuracy on 13 of 15 (−1.5 pp median). Both survive Holm correction.
- The RPA deficit holds in all 9 conditions (Holm p ≤ 0.0005 each) and grows with noise: −2.2 to −2.6 pp in clean and clipped audio, −6.6 pp at AWGN 10 dB, −7.3 pp at AWGN 0 dB.
- Exploratory: the guard also has *more* gross pitch errors (+1.6 pp GPE) and *more* octave errors (+0.3 pp) than naive switching, on 14 and 15 of 15 tracks. It therefore fails at exactly the error type it was designed to suppress.
- The guard does reduce voicing false alarms slightly (−1.2 pp), but both hybrids stay above 0.81, because they inherit MPM's voicing decision (see §4).
- **Interpretation for Phase 5:** the octave-multiple leash and the two-confirmation hysteresis reject many correct neural estimates that are not near an octave multiple of the DSP estimate. The clarity fallback is what keeps the guard competitive in noise. Without it (`fallback0`), condition-averaged RPA falls to 0.762 and AWGN 0 dB RPA to 0.519 (from `phase4_descriptives.csv`). This motivates the Phase 5 failure diagnosis; it is not yet a confirmed mechanism. *Update (Phase 5a):* the diagnosis found the confidence threshold is the largest single cost (−1.26 pp), then the leash (−0.87), stale (−0.82), grace (−0.67) and hysteresis (−0.47, the smallest); see `../results_phase5a_diagnosis/phase5a_diagnosis_results.md`.

### H4: latency price, custom 128 ms vs official stream — **small accuracy cost for a large latency gain**
- RPA: −0.7 pp (CI −2.0 to −0.4; Holm p = 0.043; official higher on 12 of 15 tracks).
- The difference is concentrated in noise. It is not significant in clean, soft-clip, hard-clip or AWGN 20 dB conditions, and it is significant at AWGN 10/0 dB and hard + AWGN (−0.5 to −2.2 pp).
- Latency gain: steady-state frame-to-result **65.9 vs 205.8 ms (−139.9 ms)**; P95 66.4 vs 221.7 ms; startup 130.0 vs 210.9 ms (−80.9 ms).
- Exploratory: custom 128 ms has *fewer* gross errors (GPE −0.6 pp), fewer octave errors (−0.2 pp) and fewer voicing false alarms (−4.1 pp), while overall accuracy does not differ significantly.
- The official stream produces **exactly the same accuracy metrics as offline batch SwiftF0**, so it is the same estimates delivered about 206 ms later. The trade-off is therefore delay vs. context, not a different model.

---

## 3. Timing summary (from per-frame timing files; `phase4_timing_summary.csv`)

Median over 15 tracks of each track's value, pooled over 9 conditions. These are single-run Python measurements on one machine; repeated runs follow in Phase 4b.

| Path | Startup (first output) | Frame-to-result P50 | Frame-to-result P95 | Compute P50 | Compute P95 | Compute P99 |
|---|---:|---:|---:|---:|---:|---:|
| MPM 1024 | 23.4 ms | 11.7 ms | 11.7 ms | 0.047 ms | 0.083 ms | 0.098 ms |
| MPM 2048 | 46.6 ms | 23.3 ms | 23.3 ms | 0.068 ms | 0.116 ms | 0.136 ms |
| YIN 1024 | 23.3 ms | 11.7 ms | 11.7 ms | 0.048 ms | 0.085 ms | 0.102 ms |
| YIN 2048 | 46.5 ms | 23.3 ms | 23.3 ms | 0.069 ms | 0.113 ms | 0.133 ms |
| SwiftF0 custom 96 ms | 98.2 ms | 65.8 ms | 66.3 ms | 1.75 ms | 2.29 ms | 2.77 ms |
| SwiftF0 custom 128 ms | 130.0 ms | 65.9 ms | 66.4 ms | 1.92 ms | 2.40 ms | 2.95 ms |
| SwiftF0 custom 192 ms | 194.3 ms | 66.2 ms | 66.8 ms | 2.23 ms | 2.81 ms | 3.37 ms |
| SwiftF0 official stream | 210.9 ms | 205.8 ms | 221.7 ms | 2.40 ms | 2.99 ms | 3.45 ms |

- DSP frame-to-result is about half the window (the estimate represents the window centre) plus compute time.
- SwiftF0 compute includes resampling to 16 kHz.
- **Isolated outliers:** single maxima reach 46.7 ms (MPM 2048) and 98.5 ms (SwiftF0 96 ms) on individual tracks, against P99 values below 3 ms. These look like operating-system scheduling jitter in Python. Phase 4b's repeated runs should show whether they recur; they are not a property of the algorithms.
- The Exposé's "< 1 ms per DSP hop" holds in this Python benchmark (P99 ≤ 0.14 ms). It remains a Python result, not a Rust audio-thread result.

---

## 4. Additional observations (exploratory, not pre-registered)

1. **192 ms dominates in steady state.** Custom 192 ms has the highest condition-averaged RPA of all causal configurations (0.882, close to official 0.880) at the same ~66 ms steady-state availability as 128 ms. Its cost is startup (194 ms). Buffer length therefore controls startup and accuracy, not steady-state availability. This is worth a design-guideline sentence and possibly a Phase 6 policy (e.g. start with 96/128 ms, then grow the buffer).
2. **DSP voicing is the main weakness of every hybrid.** MPM, YIN and both MPM-based hybrids have voicing false-alarm rates of 0.81–1.00 (condition-averaged). SwiftF0 paths are at 0.54–0.60. This is why the hybrids' overall accuracy (0.51–0.53) is far below standalone SwiftF0 (0.64–0.65), even though hybrid RPA is competitive. The Exposé's RMS + NSDF clarity voicing gate is not part of the current runner; the thesis must say so.
3. **Naive switching is a strong baseline.** Its condition-averaged RPA (0.875) is descriptively slightly higher than standalone SwiftF0 128 ms (0.868; not tested). Because scoring is latency-compensated, this means "DSP + neural override" yields an accurate corrected trace. It does not mean the live output is more accurate than DSP before the ~66 ms correction arrives.
4. **MPM is far more noise-robust than YIN** in this implementation (condition-averaged RPA 0.74–0.75 vs 0.60).

---

## 5. Limitations of this analysis

- **n = 15 tracks, one dataset, one microphone setup, one machine.** CIs describe uncertainty across these recordings, not across guitars or rooms.
- **The 9 conditions are not independent samples.** The primary view averages over them. Per-condition tests are Holm-corrected within each family, but not across families.
- **Low register:** the corpus has too little content near E2 (0.09% of frames) to test window range empirically.
- **Reference artifacts:** 0.66% of reference frames are below 70 Hz, most likely due to contour interpolation. They are scored identically for all methods, so paired differences are unaffected in direction but every absolute RPA is slightly depressed.
- **Latency-compensated scoring** (see §1): accuracy figures do not describe the live, uncorrected output.
- **Official-stream compute in §3 is understated:** the Phase 3 runner kept timings only of `push()` calls that emitted frames, weighted per emitted frame. Phase 4b times every push.
- **Timing in §3 comes from single runs.** Phase 4b (`../results_phase4b_timing_repeats/phase4b_timing_results.md`) repeated it 10× per track; the figures agree (CV 2–7%). Guard correction counts varied by ±1–2 between two measured runs of one track; the Phase 5b deterministic replay removes this (effect on any track's RPA ≤ 0.015 pp).
- **The oracle guard variants are diagnostic only** and are not tested here.

---

## 6. Claim status after Phase 4

| Claim | Status |
|---|---|
| 128 ms beats 96 ms in accuracy | **Supported (full-15)**: +2.4 pp RPA; costs 32 ms startup; no steady-state latency difference |
| 2048 beats 1024 for MPM | **Supported (full-15)** in noisy conditions; not significant in clean or clipped audio |
| 2048 is needed for low E2 | Mathematical fact; **not testable on this corpus** (0.09% of frames) |
| Custom 128 ms is a good latency/accuracy trade-off | **Supported**: −0.7 pp RPA for −140 ms steady-state and −81 ms startup |
| Guard improves over naive switching | **Refuted on full-15**: −3.6 pp RPA, worse on all 15 tracks, more octave errors |
| DSP < 1 ms per hop | Supported in Python only (P99 ≤ 0.14 ms) |
| ≥ 85% RPA on clean stems (Exposé reference point) | Met by SwiftF0 128 ms (0.873), 192 ms (0.889), official stream (0.886), naive switching (0.892), guard (0.867) and MPM 1024/2048 (0.859/0.860). Not met by SwiftF0 96 ms (0.835) or YIN 1024/2048 (0.837/0.833) |
| 50–65 ms end-to-end correction | Still not supported; 66 ms is represented-frame availability only |

## 7. Output files

| File | Content |
|---|---|
| `phase4_statistics.csv` | One row per comparison × aggregation × condition × metric (accuracy and latency), with n, means, median/mean differences, bootstrap CIs, sign counts, Wilcoxon W, raw and Holm p, rank-biserial r |
| `phase4_descriptives.csv` | Across-track mean/median/SD/min/max for every method × condition × metric, plus `condition_average` |
| `phase4_method_labels.csv` | The 22 exact method labels with row, track and condition counts |
| `phase4_timing_summary.csv` | Track-level and aggregate timing per SwiftF0 path and DSP method/window |
| `phase4_low_register.csv` | Per-track counts of reference frames by low-frequency band |
| `phase4_run_metadata.json` | Seed, repetitions, test settings, package versions, timestamp, acceptance checks |
| `phase4_fig_accuracy_latency.png` | RPA vs startup and vs steady-state latency |
| `phase4_fig_paired_rpa.png` | Per-condition median ΔRPA with bootstrap CI for H1–H4 |

Reproduce with:

```
python_bench\.venv\Scripts\python.exe python_bench\phase4_statistics.py
```
