# Phase 6 design: trace-driven governor simulation

Fixed 2026-12-03, before `phase6_governor_sim.py` was written. This implements `THESIS_NARROWED_SCOPE.md` §6. Where §6 leaves a mechanism open, the choice made here is stated, together with the reason.

**Status:** this is a **simulation of policy behaviour under a modelled compute budget.** It is not an engine measurement; that is Phase 7.

## 1. Inputs

- **Replay data:** the Phase 5b replay engine (`replay_engine.py`), giving the frozen MPM-1024 DSP frames and the SwiftF0 custom 128 ms frame results. There are 15 tracks × 9 conditions.
- **Inference cost:** fixed at **c = 1.9018 ms** per SwiftF0 request (the Phase 4b median).
- **DSP cost:** 0.047 ms per hop. This is not budgeted; DSP always runs.
- **Engine frame budget:** **F = 33.33 ms** (30 fps), as in §6.
- **Audio hop:** 384 samples = 8.707 ms. A SwiftF0 request becomes possible at the buffer end of every hop (one request per hop at k = 1).

## 2. Execution model

- **Background load.** In engine frame *f* (spanning [f·F, (f+1)·F)), the simulated main-thread load occupies the first L(f)·F ms.
- **Inference worker.** Inference runs on one worker that may use only the rest of each frame, because the main thread has priority.
- **Queue.** Requests are served first-in, first-out. Each needs c ms of free CPU time, which may span several frames.
- **Availability.** A result is available at the moment its computation completes.

This is the architecture in the Exposé: inference off the audio thread, at lower priority than the engine. If a result cannot complete before the end of the track plus 5 s, it is counted as never delivered.

## 3. Usefulness deadline

A correction that arrives very late no longer helps a live display. The rule:

> A SwiftF0 result is **dropped** if its availability is more than **D = 100 ms** after the frame it describes.

- **Why 100 ms:** at zero load the frame-to-result time is about 66 ms, so D does not change the unloaded results. Phase 5c is reproduced exactly at L = 0.
- **Sensitivity:** D = 250 ms.
- **Guard stale rule:** the guard keeps its own stale rule (a newer onset before availability) as well. Naive switching keeps none, exactly as in Phase 5c.

## 4. Policies

| Policy | Request rule |
|---|---|
| DSP only | No requests (lower bound) |
| Always-on (= fixed k = 1) | Request at every hop |
| Fixed decimation k = 2, 4, 8 | Request at every k-th hop |
| Budget governor | At each hop, request only if both hold: (a) in the current engine frame, L(f)·F + (requests already admitted in this frame + 1)·c ≤ F; and (b) outstanding requests (admitted, not yet completed) ≤ 1 |

## 5. Arbitration on top of each request stream

Results that were never requested, never completed or dropped by the deadline simply do not exist, so those DSP frames keep the DSP value. Three arbitration variants run on each stream:

- **Naive switching** (the Phase 5c winner).
- **Naive switching + voicing gate.**
  - A DSP frame is marked unvoiced (sign-flipped f0) if a delivered SwiftF0 result lies within ±½ hop of it and that result's confidence is < 0.5.
  - Frames with no delivered result keep the DSP voicing decision.
- **Current guard** (t 0.75, leash on, onsets on), using the unmodified `hybrid_arbitration`.

## 6. Load profiles

- **Constant:** L ∈ {0, 25, 50, 75, 90}% from §6, plus 80, 85, 95 and 100% added to locate breaking points.
- **Ramp:** L rises linearly from 0 to 100% over **each track's own duration**.
  - *Deviation from §6's fixed 60 s ramp:* track lengths differ, and a fixed 60 s ramp would never reach high load on short tracks.
  - Ramp accuracy is reported per load decile. Musical content differs between deciles, so every decile is shown against DSP-only and unloaded naive switching on the same frames, as the share of the unloaded gain that is retained.

## 7. Measures (track level, averaged over the 9 conditions)

**Accuracy:** RPA, OA (also with the voicing gate), VFA and octave error.

**Compute and delivery:**
- inference requests executed per audio second (CPU = executed × c);
- results delivered (completed and within D);
- wasted computations (executed but dropped or never delivered);
- p50 and p95 frame-to-result latency of delivered results;
- maximum queue depth.

**Retained gain (RG)** = (RPA_policy − RPA_DSP) / (RPA_naive,L=0 − RPA_DSP). This is computed on the same frames.

**Breaking point** (the §6 definition, made operational): the lowest tested constant load at which the track-mean RG falls below 10%, i.e. accuracy is effectively back at the DSP-only level. The **half-gain load** (RG < 50%) is reported as well.

## 8. Analytical expectations, written down before running

Per engine frame, demand at k = 1 is 3.83 requests × 1.90 ms = 7.28 ms. The worker therefore saturates when (1 − L)·F < 7.28 ms, i.e. at L > 78%. The queue then grows without bound, latency passes D, and always-on should collapse towards DSP-only.

| Policy | Expected saturation load |
|---|---|
| k = 1 (always-on) | > 78% |
| k = 2 | > 89% |
| k = 4 | > 95% |
| k = 8 | > 97% |
| Governor | Never saturates; degrades gradually (at L = 90% it admits about 1 request per frame) |

The guard's 32 ms gap rule (inert in Phase 5) should block every correction once requests are more than 32 ms apart: at k ≥ 4, and for the governor under heavy load.
