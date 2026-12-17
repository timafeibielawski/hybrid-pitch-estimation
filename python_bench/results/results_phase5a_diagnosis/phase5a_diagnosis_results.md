# Phase 5a — why the guard loses to naive switching

Generated 2026-12-03 by `python_bench/phase5a_diagnosis.py` (runtime about 2 min, no neural inference).
Status: **diagnostic, all 15 tracks**. Nothing here is a confirmatory test; the confirmatory guard comparison is Phase 5c (leave-one-performer-out). The ablations below must not be reported as tuned improvements.

## 1. Method

- **Input:** the frozen per-frame CSVs in `../results_recheck_guitarset_full15/` (read-only).
  - MPM-1024 DSP frames, with NSDF clarity and measured availability time.
  - SwiftF0 custom 128 ms frames, using frame [-4], with confidence and measured availability time.
- **Rebuilt from audio:** the condition signals, the spectral-flux onsets and the reference contour. All three are deterministic.
- **Replay validation (all passed):**
  - All 12 frozen guard variants, naive switching and MPM-1024 reproduce every frozen metric with a maximum absolute difference of 0.0, over 1,890 method rows.
  - The instrumented arbitration copy produces output arrays identical to `thesis_recheck.hybrid_arbitration` and the same number of accepted corrections.
  - The spectral-flux onset counts equal the frozen ones.
  - The frame-level RPA equals the frozen RPA.
- **Independent check:** a separate script reproduced three ablations with the original, unmodified `hybrid_arbitration`, changing only its inputs:
  - leash off: all clarity values set to 0, so the fallback accepts everything;
  - grace off: `grace_ms = 0`;
  - threshold 0.50.

  All 27 track×condition checks matched exactly. Its aggregation also reproduces Phase 4 H3 exactly: mean −4.081 pp, median −3.610 pp, 0/15 tracks.
- **Attribution:** for every reference frame (5 ms grid) where naive is correct and the guard is not (a *loss*), or the reverse (a *gain*), the frame is assigned to the guard's decision on the AI result written to the responsible DSP frame.
  - The responsible frame is whichever of the two bracketing DSP frames differs between guard and naive, because mir_eval interpolates between them.
  - Each frame is labelled with the first failing rule, in code order: AI unvoiced, stale, grace, low confidence, gap, streak, leash.
  - Losses minus gains decompose the RPA difference exactly; the script checks this for every track×condition.
- **Aggregation:** as in Phase 4. Each track's value is first averaged over the 9 conditions; the mean or median is then taken over the 15 tracks.

Deployable guard = `Guard_spectral_flux_onsets_c0.75_fallback1`. Naive = `Naive_switch_conf_ge_0.5`. Both sit on MPM-1024 plus SwiftF0 custom 128 ms.

## 2. Main finding: the guard protects a DSP path that is the weaker estimator

The guard is built on the premise that the DSP estimate is primary and the neural result should overwrite it only when there is strong evidence. On this corpus that premise does not hold. SwiftF0-128 is more accurate than MPM-1024 in **every** confidence band, including frames the guard would never consider:

| SwiftF0 confidence | Share of voiced frames | SwiftF0 correct | MPM-1024 correct |
|---|---:|---:|---:|
| < 0.50 | 7.1% | 40.8% | 15.1% |
| 0.50–0.55 | 0.8% | 56.6% | 26.6% |
| 0.55–0.65 | 2.2% | 62.2% | 33.8% |
| 0.65–0.75 | 3.6% | 71.8% | 45.4% |
| 0.75–0.90 | 17.3% | 87.4% | 69.9% |
| ≥ 0.90 | 69.0% | 98.1% | 85.1% |

(`phase5a_ai_confidence_bands.csv`, pooled over 15 tracks × 9 conditions. The nearest SwiftF0 frame is used for each reference frame, with a 50-cent tolerance.)

The frozen summary shows the same thing independently: SwiftF0-128 has higher RPA than MPM-1024 in 124 of 135 track×condition cells. As a result, **every guard rule that keeps the DSP value instead of a confident neural value loses accuracy on average.** No single rule has a positive net effect.

## 3. Where the −4.08 pp goes (exact decomposition)

The table shows each rule's net contribution to guard − naive RPA, in percentage points (mean over tracks of condition-averaged values):

| Guard rule that rejected the neural value | Net pp | Loss frames | Gain frames | Loss : gain |
|---|---:|---:|---:|---:|
| Confidence ≤ 0.75 (naive uses ≥ 0.5) | −1.26 | 6,050 | 818 | 7.4 : 1 |
| Octave leash (non-octave disagreement, clarity ≥ 0.70) | −0.87 | 4,901 | 864 | 5.7 : 1 |
| Stale (newer onset before the result arrives) | −0.82 | 4,178 | 693 | 6.0 : 1 |
| Onset grace (frame < 25 ms after an onset) | −0.67 | 3,085 | 348 | 8.9 : 1 |
| Hysteresis (needs 2 consecutive confident frames) | −0.47 | 2,165 | 227 | 9.5 : 1 |
| **Total** | **−4.08** | 20,379 | 2,950 | 6.9 : 1 |

The gap rule (≤ 32 ms between neural frames) and the missing 4× leash multiple contribute nothing.

**By condition** (net pp; matches the Phase 4 H3 per-condition means):

| Condition | Clean | Soft (formula) | Soft (RMS) | Hard | AWGN 20 | AWGN 10 | AWGN 0 | Hard+AWGN 10 | Hard+AWGN 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Net pp | −2.49 | −2.59 | −2.63 | −2.30 | −3.58 | −6.82 | −7.76 | −4.11 | −4.46 |
| Largest rule | grace | grace | grace | grace | low conf | leash | low conf | leash | low conf |

- **Clean and distortion:** the onset rules (grace plus stale) are the largest cost, about 1.3–1.5 pp.
- **Noise:** the confidence threshold and the leash dominate. At AWGN 0 dB, the low-confidence rule alone costs −3.97 pp. In the 0.50–0.75 band under AWGN 0 dB, SwiftF0 is correct 70% of the time against MPM's 16%.

**Which DSP errors go uncorrected** (net loss frames by the state of MPM-1024):

| DSP state | Share of net loss |
|---|---:|
| Wrong pitch that is neither an octave nor a fifth | 55% |
| DSP unvoiced | 18% |
| −1 octave | 14% |
| −(octave + fifth) | 11% |
| Other octave / fifth classes | < 5% each |

The leash is designed for octave errors, but **most MPM-1024 errors are not octave errors**. Inside the leash category, 3,030 of 4,901 loss frames are non-octave, non-fifth disagreements.

- **Onset distance:** 62% of the net loss falls ≥ 150 ms after the last annotated onset, in sustained note bodies, not at attacks.
- **Pitch range:** 56% falls in 220–440 Hz.
- **Style:** losses spread across all styles (Jazz 11% to BN 26%), with every track negative.

**Accepted corrections:**

| Route | Corrections | Share |
|---|---:|---:|
| Clarity fallback | 65,380 | 89% |
| DSP unvoiced | 4,402 | 6% |
| Octave match | 3,642 | 5% |
| **Total** | **73,424** | 100% |

Without the fallback, the guard loses another 7.3 pp. The fallback is what makes the guard work at all.

## 4. Oracle onsets do not rescue the guard

| Onset source | RPA (track mean) |
|---|---:|
| Spectral-flux onsets (deployable) | 0.834 |
| Oracle onsets (annotated) | 0.830 |

The oracle guard is 0.43 pp **worse** and beats the deployable guard on only 2/15 tracks.

The cause is the number of onsets. The annotated onsets include every note: 88 per track, including notes outside the scoring subset. Spectral flux under heavy noise finds far fewer: 33 at AWGN 0 dB and 26 at Hard + AWGN 0 dB, with F1 0.49 and 0.40. More onsets mean more grace and stale rejections. **The onset logic itself is the cost, not the detector's quality.**

## 5. Ablations: one rule removed at a time (diagnostic, all 15 tracks)

| Variant | RPA | Δ vs guard (pp, mean) | Tracks better than guard | Δ vs naive (pp) | OA | VFA |
|---|---:|---:|---:|---:|---:|---:|
| MPM-1024 alone | 0.739 | −9.57 | 0/15 | −13.65 | 0.468 | 0.810 |
| Guard without clarity fallback | 0.762 | −7.27 | 0/15 | −11.36 | 0.476 | 0.816 |
| Oracle-onset guard | 0.830 | −0.43 | 2/15 | −4.51 | 0.513 | 0.815 |
| **Deployable guard** | **0.834** | 0 | n/a | −4.08 | 0.515 | 0.816 |
| + 4× leash multiple | 0.834 | −0.01 | 2/15 | −4.10 | 0.515 | 0.816 |
| Gap rule removed | 0.834 | 0.00 | 0/15 | −4.08 | 0.515 | 0.816 |
| Grace removed | 0.837 | +0.26 | 15/15 | −3.82 | 0.516 | 0.816 |
| Hysteresis 1 frame | 0.837 | +0.30 | 15/15 | −3.78 | 0.516 | 0.817 |
| Stale rule removed | 0.838 | +0.41 | 15/15 | −3.67 | 0.517 | 0.817 |
| Leash removed | 0.843 | +0.83 | 15/15 | −3.25 | 0.520 | 0.816 |
| Threshold 0.50 | 0.848 | +1.32 | 15/15 | −2.76 | 0.518 | 0.824 |
| All rules off | 0.875 | +4.08 | 15/15 | 0.00 | 0.530 | 0.828 |
| **Naive switching** | **0.875** | +4.08 | 15/15 | 0 | 0.530 | 0.828 |

- **"All rules off" reproduces naive switching exactly.** This is an internal consistency check.
- The single-rule gains sum to 3.12 pp, less than 4.08 pp, because many frames are rejected by more than one rule.
- **No single change closes the gap. Every guard variant remains worse than naive on all 15 tracks.**

## 6. What the guard does buy: far fewer harmful revisions

RPA rewards every correct overwrite. A real-time user, however, sees the DSP value first and the neural revision about 54 ms later. A revision that turns a correct DSP value into a wrong one is a visible error. This counts revisions relative to MPM-1024. Aggregation here is **pooled frames** over all 135 cells (measured timing). Phase 5c reports the same quantity as a track mean of condition means (0.196% vs 0.899%, i.e. 78% fewer); both are correct, and the thesis should state which one it uses:

| Variant | DSP frames revised | Helpful (pp of voiced frames) | Harmful (pp of voiced frames) | Harmful per 100 helpful |
|---|---:|---:|---:|---:|
| Deployable guard | 37,562 | 9.80 | **0.21** | 2.1 |
| Oracle-onset guard | 33,074 | 9.31 | 0.14 | 1.5 |
| Threshold 0.50 | 51,110 | 11.19 | 0.32 | 2.8 |
| Leash removed | 43,063 | 10.88 | 0.40 | 3.7 |
| Naive switching | 78,755 | 14.48 | **0.87** | 6.0 |

On clean audio the contrast is sharper:

| Clean audio | Revisions | Harmful |
|---|---:|---:|
| Guard | 477 | 1 |
| Naive switching | 3,834 | 269 |

**The guard is a high-precision, low-recall corrector.** It revises half as often and breaks a correct DSP value about 4× less often (8× fewer revisions on clean audio), but it also leaves many fixable errors. Under RPA, recall wins. Whether precision matters more for an interactive instrument (fewer visible pitch flips) is a design question that RPA cannot answer. This trade-off is a reportable result for SQ2.

## 7. Voicing: no gate exists, and a simple one looks cheap

- **No gate in any hybrid:** none of the hybrids can unvoice a frame. The guard's pooled voicing false-alarm rate is 0.83: 0.97 on clean audio, 0.51 at AWGN 0 dB.
- **Counterfactual SwiftF0-confidence gate** (unvoice when the nearest SwiftF0 confidence is < 0.5):
  - It would hit **31%** of the guard's false-alarm frames: 41% on clean, 7% at AWGN 0 dB.
  - It would touch only **1.3%** of the guard's correct frames.
  - This is descriptive exposure, not a tested rule; it is a candidate for 5c.

## 8. Correction timing (step 3 of the plan)

`phase5a_correction_latency.csv` records, for each of the 73,424 accepted corrections:
- the onset time;
- the DSP proposal timestamp and its availability;
- the neural frame timestamp and its availability;
- the applied time (equal to the neural availability, written back to the frame it describes).

| Measure | p50 (ms) | p95 (ms) |
|---|---:|---:|
| Neural frame → result | 65.9 | 66.6 |
| Correction lag behind the DSP value for the same frame | 54.4 | 55.0 |
| Onset → applied correction | 232 | 936 |

The onset-to-correction distribution is wide because corrections occur anywhere in a note, not only at its start.

**Per annotated onset** (`phase5a_note_latency.csv`):

| | Notes with any write | Median time to first write |
|---|---:|---:|
| Naive switching | 99.6% | 70.5 ms (p95 75 ms) |
| Guard | 36.4% | 97 ms (p95 454 ms) |

On clean audio the guard writes in only 9% of notes, mostly because the DSP already agrees with SwiftF0 there, so no correction is needed. Coverage is therefore not an error rate.

## 9. Limits of this diagnosis

- **Diagnostic, not confirmatory:** it uses all 15 tracks. Ablation numbers are not confirmatory and carry no p-values.
- **Single-cause labels:** each loss frame gets the first failing rule. Frames rejected by several rules are counted once, which is why the per-rule shares and the ablation gains are not additive.
- **Approximate error classes:** the DSP-state and interval classes use the nearest DSP frame value; correctness uses mir_eval's interpolated value.
- **Measured availability times:** availability uses the frozen measured inference times, so accepted-correction counts can vary by ±1–2 between runs. Phase 5b replaces them with a fixed modelled time and shows the effect on any track's RPA is ≤ 0.015 pp.
- **Latency-compensated scoring:** this inflates the value of corrections that arrive about 55 ms after the DSP value. Section 6 is the first attempt to measure what a live user would see.

## 10. Implications for Phase 5c (proposals; to be fixed before 5c runs)

1. **Include naive switching in the 5c grid.** On the diagnostic data no guard setting beats it, so the held-out test must be able to select it.
2. **Make the grid axes the confidence threshold (0.50–0.75) and leash on/off.** These two rules carry the largest cost. Drop the gap rule (never binding) and the 4× multiple (no effect).
3. **Pre-register a second objective:** the harmful-revision rate (section 6). Report a two-objective result (RPA vs harmful revisions) on held-out performers instead of a single winner.
4. **Test a SwiftF0-confidence voicing gate** (section 7) as one fixed, pre-specified variant. Report RPA, OA and VFA.
5. **Treat the onset rules as optional.** Grace plus stale cost 1.48 pp, and better onsets make it worse.

## Files

| File | Contents |
|---|---|
| `phase5a_validation.csv` | Replay vs frozen metrics (1,890 rows, all diffs 0) |
| `phase5a_variant_metrics.csv` | Per track×condition metrics and revision counts for 13 variants |
| `phase5a_ablation_summary.csv` | Track-level paired summary per variant |
| `phase5a_attribution.csv` | Loss/gain frames by guard rule per track×condition |
| `phase5a_strata.csv` | One row per loss/gain frame with onset distance, F0 band, DSP state, interval class, confidence band, style |
| `phase5a_ai_confidence_bands.csv` | SwiftF0 vs MPM accuracy by confidence band |
| `phase5a_voicing_gate.csv` | Voicing-gate exposure |
| `phase5a_correction_latency.csv` | Per-correction timestamps |
| `phase5a_note_latency.csv` | Per-onset first-correction latency |
| `phase5a_run_metadata.json` | Environment, variants, validation statement |
