# Phase 5c pre-registration: guard confirmation by leave-one-performer-out cross-validation

Fixed 2026-12-03, **before any Phase 5c code was written or run.** The user adopted the grid proposed in Phase 5a §10. `phase5c_lopo.py` records the SHA-256 of this file in its run metadata; any later change to this file must be logged as a deviation.

This design replaces the original Phase 5c grid (confidence threshold × grace period × fallback on/off). Phase 5a showed the deciding rules are the confidence threshold, the octave leash and the onset rules, while the gap rule and the 4× leash multiple have no effect.

## 1. Data, folds, timing

- **Corpus:** the locked 15 GuitarSet tracks × 9 conditions, using the frozen inputs via the Phase 5b replay engine (`replay_engine.py`).
- **Folds:** 6, one per performer. Each fold holds out one performer and trains on the other five.

  | Held-out performer | Tracks |
  |---|---|
  | 00 | BN1, Funk1, Jazz3 |
  | 01 | Funk3, Jazz2, Rock3 |
  | 02 | Jazz1, Rock2, SS3 |
  | 03 | Rock1, SS2 |
  | 04 | BN3, SS1 |
  | 05 | BN2, Funk2 |

- **Hybrid base:** MPM-1024 + SwiftF0 custom 128 ms, frame [-4].
- **Timing:** deterministic replay. SwiftF0 availability = buffer end + 1.9018 ms (Phase 4b median).
- **Onset detector:** spectral flux (deployable). Oracle onsets are not used.

## 2. Candidate grid (17 rules, fixed)

All guard candidates use the unmodified `thesis_recheck.hybrid_arbitration`, with:
- clarity fallback on (threshold 0.70);
- grace 25 ms;
- hysteresis 2;
- the octave leash ×2 / ×0.5 / ×0.25.

Axes are switched only by changing the function's inputs.

| Axis | Levels | How it is switched |
|---|---|---|
| Confidence threshold (accept if confidence > t) | 0.50, 0.55, 0.65, 0.75 | `confidence_threshold` |
| Octave leash | on, off | off = every DSP clarity value set to 0, so the fallback accepts any disagreement |
| Onset rules (grace + stale) | on, off | off = an empty onset list |

That gives 4 × 2 × 2 = 16 guard rules, plus **naive switching** (accept SwiftF0 whenever confidence ≥ 0.5 and f0 > 0): 17 candidates.

The current deployable guard (t = 0.75, leash on, onsets on) is one of the 16. It is also the fixed reference.

## 3. Measures (track level, averaged over the 9 conditions)

- **RPA:** mir_eval raw pitch accuracy, as in Phases 4–5b.
- **Harmful-revision rate:** reference-voiced frames where MPM-1024 alone is correct and the hybrid is not, as a percentage of reference-voiced frames. This uses the same mir_eval frame scoring as Phase 5a §6.
- Also reported:
  - OA, voicing recall and voicing false-alarm rate;
  - octave error rate;
  - helpful-revision rate;
  - accepted corrections;
  - correction frame-to-result p50.

## 4. Selection rules, applied inside each fold on the 5 training performers only

- **S1 (accuracy).** Choose the candidate with the highest mean training RPA (mean over training tracks). Ties within 1e-9 go to the lower training harmful-revision rate, then to the earlier grid order (naive first).
- **S2 (constrained).** Choose the candidate with the highest mean training RPA among candidates whose mean training harmful-revision rate is ≤ the deployable guard's rate on the same training tracks. The deployable guard is always eligible. Ties are broken as in S1.

Each held-out track is scored with the rule selected without its performer. This yields 15 held-out track values per selection rule.

## 5. Voicing gate (one fixed variant)

**Rule.** Apply the gate to the S1-selected rule of each fold. For every DSP frame, look at the SwiftF0-128 frame nearest in time. If that frame's confidence is < 0.5, the output is marked unvoiced. Following the mir_eval convention, the frame's f0 is sign-flipped: unvoiced, with the pitch guess kept. Frames are otherwise unchanged.

**Consequence.** RPA cannot change. The gate affects only voicing recall, voicing false alarm and OA. It uses the same latency-compensated scoring as the hybrid corrections: the gate decision for a frame is available when that frame's SwiftF0 result is.

## 6. Confirmatory tests (held-out, n = 15 tracks)

All paired differences are held-out A − B per track. Statistics use the Phase 4 code: bootstrap with 10,000 resamples and seed 20261203 (median and mean CIs), and a two-sided Wilcoxon signed-rank test (zero_method = wilcox) with rank-biserial r.

**Primary family** (Holm-adjusted together):

| ID | A | B | Metric |
|---|---|---|---|
| C1 | S1-selected | deployable guard | RPA |
| C2 | S2-selected | deployable guard | RPA |
| C3a | S2-selected | naive switching | RPA |
| C3b | S2-selected | naive switching | harmful-revision rate |
| C4 | gated S1-selected | S1-selected | OA |

**Secondary, not Holm-adjusted:**
- S1-selected vs naive (RPA);
- the gate's VFA and VR changes;
- harmful rates for C1 and C2.

If S1 selects naive switching in every fold, then S1 vs naive is identically zero and is reported as such.

## 7. Success criteria (fixed now)

1. **Guard redesign confirmed (accuracy).** C2 shows a Holm-significant RPA gain over the deployable guard, with a median gain ≥ 1.0 pp. This means a guard that is no more harmful than the current one is more accurate on unseen performers.
2. **Useful compromise vs naive.** C3b shows a Holm-significant reduction in harmful-revision rate, **and** C3a has a median RPA difference ≥ −1.0 pp. This means fewer harmful revisions at nearly naive accuracy.
3. **Voicing gate useful.** C4 shows a Holm-significant OA gain.
4. **If no criterion is met,** the guard is reported as a negative result and naive switching is retained as the simpler baseline (development plan, Phase 5 step 6).

Thresholds, the grid, the folds and the tests are not to be changed after seeing held-out results. Any exploratory analysis added afterwards is labelled exploratory.

## 8. Not in scope for 5c

- Oracle onsets.
- Buffer sizes other than 128 ms.
- DSP windows other than 1024.
- Any change to `thesis_recheck.py`.
- Any rerun of SwiftF0.
