# Phase 6: governor simulation results

Generated 2026-12-03 by `python_bench/phase6_governor_sim.py`, following `PHASE6_DESIGN.md`. The design's sha256 (a5e289d4…) was recorded at 17:56:08Z, before the code was written. A full run takes about 35 s.

**Status:** this is a **simulation** of policy behaviour under a modelled compute budget:
- one machine's median inference time, 1.9018 ms;
- an idealised single worker that gets the free tail of each 33.3 ms engine frame.

It is **not** an engine measurement; that is Phase 7. All numbers are track-level means over 15 tracks, averaged over the 9 conditions, with deadline D = 100 ms unless stated.

## 1. Validation

| Check | Result |
|---|---|
| Unloaded always-on (k1, L = 0) vs Phase 5c naive switching and the current guard | Identical, max difference 0.0 (asserted in the script) |
| Queue simulator vs an independent frame-by-frame FIFO simulation (`python_bench/phase6_verify_queue.py`, synthetic 8.7 ms request stream, L ∈ {0…90%}, k ∈ {1, 2, 4}) | Completion times identical, max \|diff\| = 0.000 ms |
| Analytic saturation loads (design §8) vs observed collapse | See §2; all inside the predicted bracket |
| Bug found during implementation | `run_work` recomputed the frame index from a float time, which could round back into the previous frame and loop forever. It now carries an integer frame counter. The fault only made the run hang; it never produced a result. |

## 2. Breaking points under constant load

The saturation load is the analytic value 1 − (requests per frame × c) / F from design §8. Breaking point and half-gain load use retained gain (RG): the lowest tested load with track-mean RG < 10% and < 50% respectively.

| Policy | CPU at L = 0 (ms per audio s) | RG at L = 0 (naive) | Predicted saturation | Breaking point, naive | Breaking point, guard | Half-gain load, naive |
|---|---:|---:|---:|---:|---:|---:|
| Always-on (k1) | 217.6 | 100% | > 78.2% | **80%** | **80%** | 80% |
| k2 | 108.8 | 50.4% | > 89.1% | 90% | 90% | 90% |
| k4 | 54.4 | 25.1% | > 94.5% | 95% | **0% (never useful)** | below 50% from the start |
| k8 | 27.2 | 12.8% | > 97.3% | 95%¹ | **0% (never useful)** | below 50% from the start |
| Budget governor | 217.6 | 100% | stops admitting above 94.3%² | **95%** | **90%** | 90% |

¹ k8 at 95% is not saturated (queue depth 1). Each request needs 1.90 ms of CPU but a frame has only 1.67 ms free, so every request spans two frames. Delivery then lands at about 98 ms (p50), right at the 100 ms deadline. With D = 250 ms k8 keeps its full gain at 95%. This is a deadline effect, not a saturation effect, and §8 did not anticipate it.

² The governor admits only if L·F + c ≤ F, i.e. it stops at L > 1 − c/F = 94.3%. At L = 90% its frame cap is ⌊3.33 / 1.90⌋ = 1 request per frame, i.e. 30 requests per second. The simulation shows 29.9.

**Always-on collapses like a cliff, and on the predicted side of 78%.** Between 75% and 80% load:
- RPA falls from 87.5% to 74.0%, effectively the DSP-only level of 73.9%;
- the worker still executes 114 requests per second, but 113.6 of them (99%) are wasted: completed after the deadline;
- the queue grows to about 300 requests;
- **CPU keeps being spent while accuracy is already gone.**

## 3. Always-on vs governor: a crossover, not dominance

| Load | Always-on RPA | Governor RPA | Governor − always-on | Tracks where governor is better |
|---:|---:|---:|---:|---:|
| 0% | 87.51 | 87.51 | 0.00 pp | tie |
| 50% | 87.51 | 86.29 | −1.22 pp | 0 / 15 |
| 75% | 87.51 | 82.95 | −4.56 pp | **0 / 15** |
| 80% | 73.97 | 82.19 | **+8.22 pp** | **15 / 15** |
| 85% | 73.86 | 81.10 | +7.24 pp | 15 / 15 |
| 90% | 73.86 | 77.48 | +3.62 pp | 15 / 15 |
| 95% and up | 73.86 | 73.86 | 0 | tie (both DSP only) |

- **Below the saturation load (≤ 75%), the pre-registered governor is too conservative.**
  - Its rule (b), at most one outstanding request, rejects hops that arrive while the main thread is busy, even though the worker could clear them in the frame's free tail before the deadline.
  - At 75% load it executes 75.7 requests per second against a demand of 114, and gives up 4.6 pp RPA.
- **Above saturation (80–90%) it keeps 26–61% of the gain where always-on keeps about 0, with 0 wasted computations at every load.**
  - Its frame-to-result latency stays bounded: p95 ≤ 95.4 ms against ≤ 98.8 ms (and a growing queue) for always-on.
- **Ramp profile (load rises 0 → 100% over each track):**
  - the two are tied on average (naive: governor − always-on = +0.01 pp, 7/15 tracks better; guard: −0.06 pp, 6/15);
  - always-on wins the 40–80% load deciles and the governor wins the 80–100% deciles;
  - always-on wastes 11 requests per audio second on the ramp, the governor 0.

**Statement the thesis can make:** a budget-aware admission rule removes the always-on cliff and all wasted inference above saturation. The specific rule pre-registered here pays for this with up to 4.6 pp RPA below saturation. The ideal policy would match always-on up to about 78% load and the governor above it. That suggests an admission rule based on predicted completion time against the deadline, rather than a fixed outstanding cap of 1. This is noted as a design implication; it was **not** tested here, because it was not pre-registered.

## 4. Fixed decimation and the guard's gap rule

- **Naive switching scales with the share of hops it corrects:** k2 keeps 50% of the gain at half the CPU, k4 25%, k8 13%. Decimation buys robustness: k2 survives to 85% load, k4 to 90%.
- **The current guard gets nothing from k ≥ 4, at any load: 0 accepted corrections.** This confirms the design §8 prediction.
  - The 32 ms gap rule rejects any correction whose neighbouring SwiftF0 results are more than 32 ms apart.
  - At k4 they are 34.8 ms apart.
  - The rule was inert in Phases 4–5, where results arrive every 8.7 ms. Under throttling it becomes the dominant failure.
- **The same mechanism zeroes the guard+governor at 90% load** (1 request per frame, i.e. 33 ms apart), while naive+governor still keeps 26%.
- **Consequence:** the guard and a decimating or budget-limited scheduler are **not composable as built.** The gap threshold would have to scale with the request interval.

## 5. Deadline sensitivity (D = 250 ms)

- Every value below saturation is identical.
- Above saturation, D = 250 recovers at most 0.7 pp (k1 at 80%: 73.97 → 74.69). The queue grows without bound, so a longer deadline only rescues the first seconds of the track.
- The only material change is k8 at 95%, which returns to its full 12.8% retained gain (footnote 1).
- The conclusions do not depend on the choice of D.

## 6. Voicing gate on top of the throttled stream

The gated overall accuracy (OA) follows the same shape as RPA:
- always-on: 64.4% at ≤ 75% load, then 46.9% at 80%;
- governor: 58.4% at 75%, 57.5% at 80% and 51.3% at 90%.

The +11.4 pp OA from Phase 5c's gate is therefore kept in proportion to the delivered neural results, and it degrades with them.

## 7. Limits

- **One worker, a strict-priority main thread, and a fixed 1.90 ms per request.**
  - Real schedulers preempt, use several cores and show the timing spikes seen in Phase 4b.
  - The saturation loads scale with c: always-on would saturate at about 56% load on a 2× slower device.
- **The load is synthetic:** constant, or a linear ramp, occupying the start of each frame. Real game load is bursty.
- **Only the naive, voicing-gate and current-guard arbitrations** were run. The Phase 5c frontier variants were not re-run under load.
- **Phase 7 must measure** whether the saturation and cliff behaviour appear in the Godot/Rust prototype. *Update: Phase 7 (`../results_phase7_engine/phase7_engine_results.md`) confirms the cliff on one device at 80–85% load (with the engine's 1.22 ms inference), and finds the governor over-conservative in the engine as well: it delivers half the service, because requests are issued once per frame.*

## Files

| File | Contents |
|---|---|
| `PHASE6_DESIGN.md` | Fixed design (hash in metadata) |
| `phase6_cells.csv` | Every track × condition × profile × policy × arbitration × D row |
| `phase6_tracks.csv`, `phase6_summary.csv` | Condition-averaged track rows; track means |
| `phase6_breaking_points.csv` | Retained gain per constant load, breaking and half-gain loads |
| `phase6_ramp_bins.csv`, `phase6_ramp_retained_gain.csv` | Ramp per load decile |
| `phase6_fig_accuracy_vs_load.png`, `phase6_fig_accuracy_vs_compute.png`, `phase6_fig_ramp_retained_gain.png` | Figures (the ramp figure shows naive switching) |
| `phase6_run_metadata.json` | Constants, environment, output hashes |
