# Phase 5c — leave-one-performer-out confirmation

Generated 2026-12-03 by `python_bench/phase5c_lopo.py`; runtime about 1 min.

It follows `PHASE5C_PREREGISTRATION.md`, which was fixed before any 5c code was written. Its SHA-256 `456a6fb1…` was recorded at 17:21 UTC and is unchanged at run time (checked in `phase5c_run_metadata.json`).

Setup:
- **Replay:** deterministic replay, with SwiftF0-128 availability = buffer end + 1.9018 ms.
- **Onsets:** spectral flux.
- **Folds:** 6, each holding out one performer.
- **Candidates:** 17 rules — naive switching plus 4 confidence thresholds × leash on/off × onset rules on/off.

## 1. Selections

| Held-out performer | S1 (max training RPA) | S2 (max training RPA with harmful revisions ≤ current guard) |
|---|---|---|
| 00 | naive switching | current guard (t 0.75, leash on, onsets on) |
| 01 | naive switching | current guard |
| 02 | naive switching | current guard |
| 03 | naive switching | current guard |
| 04 | naive switching | current guard |
| 05 | naive switching | current guard |

The selections are identical in every fold. Under S2 the current guard was the **only** eligible candidate in every fold: all 16 other candidates make more harmful revisions on every training set. The pre-registered S2 constraint therefore left nothing to choose (see §5).

## 2. Confirmatory tests (held-out, n = 15 tracks, Holm over the 5 primary tests)

*Correction 2026-12-03 (recheck):* the first run dropped the untestable C2 from the Holm family (m = 4, Holm p 2.4e-4). As pre-registered, the family is all 5 primary tests; C2 now enters as p = 1, giving Holm p 3.1e-4 for the other four. No conclusion changes.

| Test | A − B | Metric | Mean A | Mean B | Mean diff | Median diff [95% CI] | Tracks + / − | Holm p |
|---|---|---|---:|---:|---:|---|---:|---:|
| C1 | S1 − current guard | RPA (%) | 87.51 | 83.43 | +4.08 | +3.61 [+2.88, +4.97] | 15 / 0 | 3.1e-4 |
| C2 | S2 − current guard | RPA (%) | 83.43 | 83.43 | 0 | 0 (identical rules) | 0 / 0 | n/a |
| C3a | S2 − naive | RPA (%) | 83.43 | 87.51 | −4.08 | −3.61 [−4.97, −2.88] | 0 / 15 | 3.1e-4 |
| C3b | S2 − naive | harmful revisions (% of voiced frames) | 0.196 | 0.899 | −0.70 | −0.67 [−0.80, −0.46] | 0 / 15 | 3.1e-4 |
| C4 | gated S1 − S1 | OA (%) | 64.40 | 53.03 | +11.37 | +10.57 [+8.73, +14.55] | 15 / 0 | 3.1e-4 |

Because S1 is naive switching in every fold, C4 is effectively "naive + voicing gate − naive".

**Secondary results:**
- **Voicing gate:** voicing false alarms fall by 26.9 pp (82.8% → 55.9%, 15/15 tracks); voicing recall falls by 4.7 pp (97.7% → 93.1%); RPA is unchanged by construction.
- **S1 vs naive:** identical, since S1 is naive switching.
- **S2 vs naive:** OA −1.53 pp, with 2 tracks better and 13 worse.

## 3. Outcome against the pre-registered success criteria

| Criterion | Result |
|---|---|
| 1. Guard redesign beats the current guard on accuracy without more harm | **Not met.** No redesigned rule satisfies the harm constraint on any training set, so S2 always returns the current guard. |
| 2. Useful compromise vs naive (significantly less harm, RPA within 1 pp) | **Not met.** Harm is significantly lower: 0.20% vs 0.90% of voiced frames, a 78% reduction on 15/15 held-out tracks. The RPA cost is −3.61 pp (median), beyond the −1.0 pp bound. |
| 3. Voicing gate improves OA | **Met.** +11.4 pp OA (Holm p = 3.1e-4, 15/15 held-out tracks), at a cost of −4.7 pp voicing recall. |

**Conclusion for SQ2.** On unseen performers, no arbitration rule in the grid beats naive switching on pitch accuracy. The guarded hybrid is confirmed as a negative result for accuracy, and naive switching is retained as the accuracy baseline.

The guard's real property is also confirmed out of sample: it makes 78% fewer harmful revisions. That is a precision/recall trade-off, not an improvement.

The one confirmed improvement is the SwiftF0-confidence **voicing gate** added to naive switching. It removes about a third of the hybrid's voicing false alarms and raises OA by 11 pp, without changing RPA.

## 4. Exploratory: the accuracy–harm frontier (not confirmatory)

Ranking all 17 rules on all 15 tracks gives a clear trade-off curve. These are the Pareto-efficient rules (`phase5c_exploratory_frontier.csv`):

| Rule | RPA | Harmful % | OA | On the frontier in how many of 6 training sets |
|---|---:|---:|---:|---:|
| t 0.75, leash on, onsets on (current guard) | 0.834 | 0.196 | 0.515 | 6 |
| t 0.75, leash on, onsets off | 0.842 | 0.234 | 0.518 | 6 |
| t 0.65, leash on, onsets on | 0.842 | 0.255 | 0.518 | 4 |
| t 0.55, leash on, onsets on | 0.846 | 0.306 | 0.518 | 4 |
| t 0.65, leash on, onsets off | 0.851 | 0.309 | 0.522 | 6 |
| t 0.55, leash on, onsets off | 0.857 | 0.381 | 0.523 | 6 |
| t 0.50, leash on, onsets off | 0.860 | 0.418 | 0.523 | 6 |
| t 0.65, leash off, onsets off | 0.863 | 0.678 | 0.528 | 6 |
| t 0.55, leash off, onsets off | 0.870 | 0.802 | 0.530 | 6 |
| t 0.50, leash off, onsets off | 0.873 | 0.863 | 0.530 | 6 |
| naive switching | 0.875 | 0.899 | 0.530 | 6 |

The frontier is stable across training sets: 9 of the 11 rules sit on it in all 6. It is computed by `phase5c_lopo.py` (exploratory section), not by hand.

- **Onset rules on:** dominated, apart from the current guard and two mid points.
- **Leash on, onsets off:** the efficient low-harm family.
- **Example mid point:** t 0.50 with the leash on and the onset rules off gives up 1.5 pp RPA against naive and halves the harmful revisions (0.42% vs 0.90%). It was not pre-registered, so it is a design option to state as a hypothesis, not a confirmed result.

## 5. Notes and limitations

- **The S2 constraint was too strict.** "No more harmful than the current guard" admitted only the current guard, because it is the minimum-harm corner of the frontier. With hindsight a looser bound would have produced a real choice. Changing the bound now, after seeing held-out results, would not be confirmatory. §4 is therefore reported as exploratory and the pre-registered result stands.
- **Origin of the gate.** The voicing-gate idea came from the Phase 5a exposure analysis on the same 15 tracks. Its threshold (0.5) is the existing naive-switching threshold, so it was not tuned. Even so, its confirmation is out-of-sample with respect to rule selection only, not with respect to how the idea was generated.
- **OA is driven by unvoiced frames.** All hybrids carry the DSP path's very high voicing false-alarm rate, and 47% of frames are reference-unvoiced. A stronger voicing decision would raise OA further; that is future work.
- **Scope.** This is single-corpus (GuitarSet, 6 performers) and single-machine timing. Scoring is latency-compensated, so corrections and gate decisions reach the user about 66 ms after the frame they describe.
- **Checks passed.**
  - Selections and all primary statistics were re-derived independently from the per-cell table with plain SciPy, and match.
  - The current-guard and naive values equal the Phase 5b replay exactly.
  - The gate leaves RPA bit-identical.
  - The current guard's harmful rate equals Phase 5a's 0.196%.

## Files

| File | Contents |
|---|---|
| `PHASE5C_PREREGISTRATION.md` | Design fixed before running |
| `phase5c_candidate_cells.csv` | 17 rules × gated/ungated × 135 cells |
| `phase5c_candidate_tracks.csv` | Condition-averaged track values |
| `phase5c_fold_selection.csv` | Training scores, eligibility and S1/S2 choice per fold |
| `phase5c_heldout_tracks.csv` | Held-out values per arm |
| `phase5c_tests.csv` | Primary (Holm) and secondary tests |
| `phase5c_exploratory_frontier.csv` | Exploratory accuracy–harm frontier |
| `phase5c_run_metadata.json` | Pre-registration hash, timing, environment, output hashes |
