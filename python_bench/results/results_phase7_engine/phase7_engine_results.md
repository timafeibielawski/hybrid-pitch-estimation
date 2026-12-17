# Phase 7 results: Rust/Godot feasibility run

Generated 2026-12-03.

- **Design:** fixed in `PHASE7_DESIGN.md` before any engine code (sha256 3a3201b5… at 18:50:35Z), with Amendment 1 added after two smoke runs and before any result run (final sha256 db6bdcc8…).
- **Engine:** `rust/hybrid_pitch_gdext/src/engine.rs` (node `HybridPitchEngine`, scene `godot/phase7.tscn`).
- **Scripts:** `phase7_export.py` (engine inputs), `phase7_run.py` (51 runs, 24.5 min), `phase7_analysis.py`, and `phase7_verify.py` (independent cross-check).

**Status:** a **single-device feasibility result**.
- Hardware and software: one Windows 11 desktop, Godot 4.4-stable (headless), Rust 1.100, ort 2.0.0-rc.15 on the CPU.
- Input: file-driven audio (03_SS2-88-F_solo, Clean condition, looped).
- Load: synthetic main-thread busy-wait.
- Inference: shares a core with the main thread at lower priority (a deliberate stress model).
- It is not a cross-device, microphone-latency or real-game-workload claim.

All values are medians over 3 repeats, with the range where it matters. Constant-load values cover the 15 s after a 5 s warm-up.

## 1. Does the system work? (§7 implementation checks)

| Check | Result |
|---|---|
| Builds and runs headless in Godot 4.4 | Yes. 51 / 51 runs completed |
| **Consistency with the Python reference** (3 reference runs, first pass of the clip) | MPM: **100%** of 5,008 frames within 1 cent; voicing 100%; timestamps identical. SwiftF0: **100%** of 4,996 results within 1 cent; maximum confidence difference 8 × 10⁻⁶; voiced/unvoiced decision 100%. **Passes** the ≥ 99% threshold |
| Audio thread bounded | 0 block overruns in all 51 runs. Worst block took 737 µs of the 8,707 µs budget; 1 late wake-up in one run |
| Rings | No ring overflowed (DSP, audio, request or result) |
| DSP service | A DSP pitch for every hop in every run, no gaps |
| Timestamp propagation | send ≤ start ≤ done ≤ drain for every result |
| Inference cost in the engine | **1.22 ms** median (p95 ≈ 1.7 ms), against 1.90 ms in Python |
| Resources | Peak working set ≈ 122 MB. Process CPU 0.29 s per s unloaded (always-on), 0.25 (governor on) |

`phase7_verify.py` re-derives the following from the raw logs with separate code and agrees in all 51 runs:
- RPA via `mir_eval.melody.evaluate`, within 0.0001;
- queue depth from timestamps;
- timestamp ordering;
- DSP coverage.

## 2. Frame-synchronous scheduling adds a frame of latency (Amendment 1)

Latency components of results, unloaded reference runs:

| Component | p50 | p95 |
|---|---:|---:|
| Buffer end → request sent (waits for the next main-thread frame) | 19.9 ms | 34.9 ms |
| Sent → inference starts | 1.9 ms | 4.2 ms |
| Inference | 1.2 ms | 1.7 ms |
| Done → drained by the main thread (waits for the next frame) | 30.1 ms | 32.3 ms |
| **Frame → done** (the Phase 6 definition) | **87.0 ms** | **100.4 ms** |
| **Frame → drained** (when the game can use it) | **117.2 ms** | **132.2 ms** |

**What this means:**
- Phase 6 modelled about 66 ms. A 30 fps engine that issues and collects requests once per frame adds **two frame quantisations, about 50 ms at the median.**
- The pre-registered deadline (age ≤ 100 ms when drained) rejects **96.9–100% of results in every run that returned any**. Its retained gain is 0 everywhere, as Amendment 1 anticipated.
- Below, the Phase 6 definition (deadline at completion) is primary.
- The display-aware variant (at drain, 133 ms) gives nearly the same numbers (see `phase7_summary.csv`).

**Design implication:** issue requests from the audio side, when a buffer completes, and let the game read the latest result, rather than polling once per frame.

## 3. Constant load: breaking point in the engine

"Fresh" means hops whose neural result completed within 100 ms of the frame it describes, as a share of all hops (114.8 per second). Wasted results are completed but too late.

| Load | Always-on fresh | Always-on max queue | Always-on wasted / s | Governor fresh | Governor max queue | Governor wasted / s |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 93.3% | 5 | 7.0 | 46.0% | 2 | 6.8 |
| 50% | 94.3% | 6 | 5.9 | 47.0% | 2 | 5.7 |
| 75% | 94.3% | 7 | 6.0 | 46.4% | 2 | 6.3 |
| 80% | 93.0% | 7 | 7.5 | 46.3% | 2 | 6.5 |
| **85%** | **0%** | **124** | **106.3** | **45.1%** | **2** | **7.0** |
| 90% | 0% | 668 | 70.0 | 25.0% | 2 | 17.6 |
| 95% | 0% | 1,726 | 0 (none completed) | 0%³ | 2³ | 0 |

**Prediction check (design §6 + Amendment 1).** With the measured ĉ = 1.22 ms, always-on should saturate at L* = 1 − 3.83 × 1.22 / 33.33 = **86.0%**. The engine breaks **between 80% and 85%**.
- That is about 1–6 points earlier than predicted.
- This fits the main thread's own per-frame overhead and pacing slack, which the model ignores.
- At 95% the worker is starved completely: 0 completions in 15 s while the queue grows to 1,726. Godot's frame limiter appears to busy-wait for very short remainders, leaving the worker no CPU at all.
- ³ The same starvation explains the governor row. Its budget rule would still admit one request per frame (31.7 + 1.2 ≤ 33.3 ms). But the 2 requests in flight when the load starts never complete, so outstanding stays at 2 and the outstanding-request rule blocks every new admission. The "queue 2" in that row is those two stuck requests.

**Breaking point** (lowest load with retained gain < 10%, primary deadline): **always-on 85%**, **governor 95%**. The governor ranks above always-on, as in Phase 6.

## 4. Ramp 0 → 100% over 60 s (§7 primary experiment)

Share of hops with a fresh neural result, per load decile:

| Load decile | 0–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–60 | 60–70 | 70–80 | **80–90** | **90–100** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-on | 94.5% | 94.6% | 93.5% | 94.0% | 94.6% | 94.0% | 94.3% | 93.5% | **20.5%** | **0%** |
| Governor | 47.0% | 46.4% | 46.6% | 46.9% | 46.3% | 46.6% | 46.9% | 46.3% | **38.7%** | **4.4%** |

| Whole ramp | Always-on | Governor |
|---|---:|---:|
| Fresh results | 77.4% of hops | 41.6% of hops |
| Max queue depth | **738** (range 632–759) | **2** (all repeats) |
| Wasted results / s | 13.6 | 7.0 |
| Retained gain (RPA) | 0.81 | 0.41 |
| Frame time p50 / p95 / p99 / max | 33.3 / 34.6 / 36.1 / 48.1 ms | 33.3 / 34.4 / 35.7 / 39.3 ms |
| Frames > 34.33 ms | 6.3% | 6.0% |

Figures: `phase7_fig_ramp.png` and `phase7_fig_constant.png`.

**Frame time does not depend on the governor.**
- Frames over budget run at 4–7% (median over repeats) in every condition, including the unloaded reference runs (6.5%). This is Godot's frame-pacing jitter, not inference. The exceptions are the 95% runs: 0%, because pacing becomes exact under near-full load, and the disturbed runs in §6a.
- With the worker at lower priority on the same core, inference never pushed the main thread past its budget. The priority separation holds, as predicted in §6.
- The governor therefore cannot show a frame-time benefit on this setup, and none is claimed.

**Accuracy differences here are small and noisy.**
- On this clip (Clean condition) neural switching adds only about 1.6 pp RPA over DSP: 89.4% → 91.0% in the unloaded reference runs.
- Retained gain per 6 s decile is dominated by noise; values range from 0 to 1.5 between neighbouring deciles. It is reported in `phase7_ramp_deciles_summary.csv` but not interpreted per decile.
- The fresh-result share is the robust service measure.

## 5. Why the governor halves service below saturation

At 0% load the governor sends **exactly 2 requests in 450 of 451 frames**, out of 3–4 opportunities. The Phase 6 rule "≤ 1 outstanding request" is applied when a frame issues its whole batch at once, so at most 2 get through per frame: about 60 per second against 114.8.

In Phase 6 the requests arrived one hop apart and finished in between, so the same rule cost only up to 4.6 pp RPA, and only from 50% load. In the frame-synchronous engine the cap binds at every load. The same mechanism, amplified, is behind Phase 6's "too conservative below saturation" finding.

## 6a. Frame-pacing disturbance in 7 runs (found on recheck)

7 of the 51 runs show irregular frame pacing: more than 10% of frames over budget, against 4–7% normally.
- **Affected runs:** `ramp_on_r2`, `const_000_off_r2`, `const_085_off_r2`, `const_085_on_r2`, `const_090_off_r2`, `const_090_on_r2` and `ref_off_r3`, all between run 19 and run 34 of the 51.
- **What happens:** frames alternate between about 28 ms and 46 ms. The mean stays at 33.33 ms, because Godot's limiter shortens a frame after a long one.
- **Cause, identified in the full recheck:** Windows 11 power throttling. Since Windows 10 2004, timer resolution is set per process, and Windows 11 may ignore `timeBeginPeriod(1)` from a process without a visible window. The headless engine has none, so in those periods its sleeps fall back to 15.6 ms granularity.
  - That predicts the pattern. A frame needing a short wait overshoots to about 46 ms, and Godot's limiter then shortens the next frame to about 28 ms.
  - It is intermittent because whether Windows treats the process as visible, or another process holds a fine timer, changes over time (for example when the display sleeps).
  - **A/B test, same machine state, interleaved:** with the engine's new `--timer-fix on` (opt-out via `SetProcessInformation(ProcessPowerThrottling, IGNORE_TIMER_RESOLUTION | EXECUTION_SPEED)`), frames over budget fell from 11.1% to 6.0% at 0% load (governor off) and from 31.0% to 2.4% at 85% load (governor on). Fresh neural service at 85% with the governor went from 10.5% to 46.6% (`runs_retest_timerfix/`).
  - A rerun of the 7 configurations without the fix, in the same period, was disturbed in all 7 (`runs_retest/`, `phase7_retest_check.csv`). The reference run's DSP and SwiftF0 outputs were bit-identical to the primary run's.

**Effect.** At 85–90% load the synthetic load is a fixed 28.3–30 ms. The short frames then leave the worker almost no CPU, so neural service collapses in those runs:
- governor at 85%: 9.9% fresh instead of about 45%;
- governor ramp, 80–90% decile: 8.9% instead of about 40%.

The governor still kept the queue at 2 or below in all of them. Every affected condition has 2 unaffected repeats. Excluding the 7 runs moves no median above by more than 2.8 points (governor at 90%: 25.0% → 27.8% fresh), and no conclusion changes.

The runs are kept: the design has no exclusion rule. This is also a real limitation: a governor that budgets in absolute milliseconds against a fixed frame length is exposed to pacing irregularity. A deployed engine on Windows should opt out of timer-resolution throttling.

## 6c. Replication with the timer fix (full recheck)

The complete 51-run series was repeated with `--timer-fix on`; it is otherwise identical (`phase7_run.py --timer-fix on --runs-dir runs_v2_timerfix`). Its analysis is in `v2_timerfix/`, with the same scripts. The primary series above remains the pre-registered result; this series is a replication.

| Check | Primary (v1) | Replication (v2, timer fix) |
|---|---|---|
| Runs with > 10% frames over budget | 7 of 51 (disturbance) | 1 of 51 (11.1%, ordinary jitter, no frames > 37 ms) |
| Consistency with Python (MPM / SwiftF0 within 1 cent) | 100% / 100% | 100% / 100% |
| Audio overruns; ring overflows | 0; 0 | 0; 0 |
| `phase7_verify.py` mismatches | 0 | 0 |
| Engine inference p50 (reference runs) | 1.22 ms | 1.01 ms |
| Breaking point, always-on / governor | 85% / 95% | 85% / 95% |
| Fresh service ≤ 80% load, always-on / governor | 93.0–94.3% / 46.0–47.0% | 93.6–94.4% / 46.2–46.8% |
| At 85%, always-on / governor | 0% (queue 124) / 45.1% | 5.4% (queue 28) / 46.0% |
| At 90%, always-on / governor | 0% (queue 668) / 25.0% | 0% (queue 600) / 31.2% |
| Ramp: fresh share, always-on / governor | 77.4% / 41.6% | 80.8% / 42.9% |
| Ramp: max queue, always-on / governor | 738 / 2 | 596 / 2 |
| Ramp: 80–90% decile, always-on / governor | 20.5% / 38.7% | 45.1% / 44.0% |
| Frames over budget (median per condition) | 4.0–7.3% | 2.7–10.0% |
| Frame → usable result, p50 (reference) | 117.2 ms | 117.0 ms |

**Every conclusion replicates.**
- Always-on still collapses between 80% and 85% load with an unbounded queue.
- The governor keeps the queue at 2 or below, keeps about 46% neural service to 85% load, and halves service below saturation.
- Frame time does not depend on the governor.
- Frame-synchronous scheduling adds about 50 ms.

Inference was about 17% faster in the replication (1.01 against 1.22 ms; the predicted saturation moves from 86.0% to 88.4%), so always-on held on slightly longer: 5.4% service at 85%, and 45% in the 80–90% ramp decile. This variation in the machine's speed between sessions should be stated with the result.

## 6b. Design §6 predictions vs outcome

| Prediction | Outcome |
|---|---|
| Always-on saturates at L ≈ 1 − 3.83·ĉ/F ≈ 86% (ĉ = 1.22 ms) | **Met, slightly early:** breaks between 80% and 85% |
| Beyond it: unbounded queue, stale share → 100%, retained gain → 0 | **Met** (queue 124 → 1,726; stale 100%; retained gain 0) |
| …with no large frame-time change | **Met** (no on/off difference) |
| Governor: queue ≤ 2 | **Met** in all runs |
| Governor: 0 or almost no stale results at all loads | **Not met.** 9.5–12% of completed results miss the 100 ms deadline below saturation, because requests leave up to 35 ms after the buffer completes (frame quantisation; always-on loses 5–7% the same way). At 90% load the miss share is 38% |
| Governor: retained gain between 0 and 1, decreasing gradually | **Partly met.** Service is flat at about 46% up to 85% load, then drops (25% at 90%, 0% at 95%). Retained gain itself is too noisy on this clip to show a shape |
| Governor admits nothing once L·F + ĉ > F | **Not the operative cause.** At 95% it admits nothing because of worker starvation plus the outstanding rule (footnote ³) |
| Frame deadlines are missed only near 100% load | **Not met as worded:** 4–7% of frames miss at every load from Godot pacing jitter. The intended point, that inference does not cause misses, **holds** |

## 6. Governor conclusion (plan rule)

> The governor is useful only if telemetry shows it limits missed deadlines, queue growth, or severe frame-time degradation while keeping a documented minimum level of pitch-estimation service.

| Criterion | Result |
|---|---|
| Limits queue growth | **Yes.** Max depth 2 in every run, against 124–1,726 for always-on at ≥ 85% load and 738 on the ramp |
| Limits wasted inference | **Yes, above saturation:** 7.0 vs 106.3 wasted results per second at 85% load. Equal below it (about 6–7 / s for both, all from frame quantisation) |
| Limits frame-time degradation | **Not shown.** No degradation in either mode |
| Keeps a minimum service | **Yes.** A DSP pitch every hop in all runs; fresh neural results on 45–47% of hops up to 85% load, 25% at 90% |
| Cost | Half the neural service of always-on at every load below 85% |

**Statement the thesis can make:**

> On one desktop, the Rust/Godot prototype reproduces the Python pitch outputs exactly. It keeps the audio thread within budget, and confirms the Phase 6 cliff: always-on stops delivering usable neural results between 80% and 85% main-thread load, while its queue grows without bound. The budget governor bounds the queue at 2 and keeps neural service up to 90% load. Because requests are issued once per frame, the pre-registered admission rule halves neural service below saturation, and frame-synchronous scheduling adds about 50 ms of latency.

Both points lead to the same design change: issue requests when a buffer completes, and admit them by predicted completion time against the deadline. That change was not tested here.

## 7. Limits

- One device and one OS; desktop-class CPU.
- A file-driven audio emulator, not a sound-card callback. Driver and buffer latency are not included.
- Synthetic load, constant or ramp, as a busy-wait at the start of each frame. Real game load is bursty and multi-threaded.
- Inference pinned to the main thread's core at lower priority. With a free core, always-on would not saturate at these loads; on a mobile device with slower inference it would saturate earlier.
- One clip, one condition. The neural gain is small (1.8 pp), so accuracy-based retained gain is noisy; the service measures are the robust result.
- Only naive switching runs in the engine; the guard arbitration and the voicing gate were not ported.

## Files

| File | Contents |
|---|---|
| `PHASE7_DESIGN.md` | Fixed design + Amendment 1 |
| `runs/<run_id>/` | Raw engine logs per run: `frames.csv`, `hops_dsp.csv`, `hops_ai.csv`, `run.json` |
| `phase7_run_plan.json` | Run order (interleaved by repeat), total time |
| `phase7_run_metrics.csv`, `phase7_summary.csv` | Per run / median-min-max over repeats |
| `phase7_ramp_deciles.csv`, `phase7_ramp_deciles_summary.csv` | Ramp per load decile |
| `phase7_constant.csv`, `phase7_breaking_points.csv` | Constant-load block and breaking points |
| `phase7_latency.csv` | Latency components per run |
| `phase7_consistency.csv` | Engine vs frozen Python outputs |
| `phase7_fig_ramp.png`, `phase7_fig_constant.png` | Figures |
| `phase7_analysis_metadata.json` | Definitions, design hash, output hashes |
| `runs_retest/`, `phase7_retest_check.csv` | Full recheck: 7 disturbed configurations rerun without the fix (sensitivity only) |
| `runs_retest_timerfix/` | Full recheck: A/B test of the timer fix |
| `runs_v2_timerfix/`, `v2_timerfix/`, `phase7_run_plan_runs_v2_timerfix.json` | Full recheck: replication series with the timer fix and its analysis |
| `../../../godot/phase7_data/` | Exported clip and resampling filter (`resample_meta.json` records the checks) |
