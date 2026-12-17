# Phase 7 design: Rust/Godot feasibility run

This design was fixed on 2026-12-03, before the engine code was written. It implements `THESIS_NARROWED_SCOPE.md` §7. Where §7 leaves a mechanism open, the choice made is stated with its reason.

**Status:** extended tier. The result is a **single-device feasibility result**: one Windows 11 desktop with Godot 4.4-stable (headless), Rust 1.100 and ort 2.0.0-rc.15 (ONNX Runtime CPU). It is not a cross-device performance claim.

## 1. System under test

The engine is extended from the existing smoke test in `rust/hybrid_pitch_gdext/` with a new Godot node, `HybridPitchEngine` (scene `godot/phase7.tscn`). The smoke-test class is kept.

### Audio thread (audio-callback emulator)

**Input source.** Audio comes from a file, not a microphone. A dedicated thread delivers one 384-sample block every 8.707 ms of wall time, paced by absolute deadlines with a short spin at the end.
- *Deviation:* §7 says "audio input". A file makes runs repeatable and allows the consistency check below.
- The input is the frozen **Clean** condition of `03_SS2-88-F_solo`, the longest track at 43.6 s, exported by Python as the exact float32 samples the benchmark used.
- The clip is looped for as long as the run lasts.

**Per block, the thread:**
1. Appends the block to a preallocated history.
2. Runs MPM on every 1,024-sample window that has just completed. The windows end at 1024 + i·384 samples, the same grid as the Python runner.
3. Pushes the DSP result, timed, into an `rtrb` SPSC ring to the main thread.
4. Pushes the raw block into a second SPSC ring to the inference worker.

There is no allocation, lock or blocking call in the loop. A full ring is counted as an overflow, never waited on.

**MPM implementation.** The same NSDF / peak-picking rule as `thesis_recheck.mpm_frame`: lag ≤ N/2, peaks > 0.2, first peak ≥ 0.85 × the maximum, parabolic refinement. The autocorrelation is computed directly in the time domain in f64; Python uses an FFT.

**Scheduling.** The audio thread is pinned to its own core at time-critical priority.

### Inference worker

There is one `ort` worker thread, configured as:
- intra-op threads 1, inter-op threads 1, spinning off;
- **below-normal priority**;
- **pinned to the same core as the Godot main thread**.

This reproduces the Phase 6 execution model in a real OS scheduler: inference may use only what the main thread leaves free. It also stands in for a device without spare cores.

**Request handling.** Requests arrive through an SPSC ring, tagged with a sequence number and a hop index j. For each request the worker:
1. Takes the 128 ms window (5,645 samples) ending at sample 5645 + j·384, the Python grid.
2. Resamples it 44.1 → 16 kHz with the exact `scipy.signal.resample_poly(160, 441)` polyphase filter. The filter coefficients are exported from SciPy; the convolution is in f64.
3. Runs `swiftf0.onnx`. Its sha256 is identical to the Python package's model.
4. Takes output frame index 4 (= [-4] of 8, at window start + 64 ms) and applies the package's silence rule: a hop whose peak is below 1e-3 gets confidence 0.
5. Pushes the result, with its measured inference time, into a result ring.

### Main thread (Godot `_process`, `max_fps = 30` → F = 33.33 ms)

Each frame, in this order:
1. Record the frame delta.
2. **Synthetic load:** busy-wait until L(t)·F ms have passed since the frame started.
3. Drain the DSP ring and the result ring.
   - A neural result is **applied** (naive switching: confidence ≥ 0.5 and f0 > 0 overwrites the nearest DSP frame) only if, at the moment it is drained, its age relative to the frame it describes is ≤ **D = 100 ms**, as in Phase 6.
   - Otherwise it is counted as **stale**.
   - Results with a sequence number lower than the last applied one are also stale (sequence-tag rejection).
4. **Request issue.** Every hop whose 128 ms buffer has completed since the last frame is a request opportunity.
   - **Governor off** (= always-on): send every one.
   - **Governor on:** the Phase 6 rule, with measured inputs. Admit the next opportunity only if both hold:
     - busy_ms_this_frame + (admitted_this_frame + 1) · ĉ ≤ F, where busy is the measured main-thread time of this frame so far and ĉ is the running median of the last 32 measured inference times (initially 1.9018 ms);
     - outstanding requests (sent, not yet returned) ≤ 1.
   - Opportunities that are not admitted are counted as **skipped**.
5. Append one telemetry row to a preallocated buffer. All CSVs are written once, at exit.

## 2. Telemetry

**Per frame:**
- time, delta, target load, measured busy time;
- DSP results received and max DSP time;
- request opportunities, sent and skipped;
- outstanding (queue depth);
- results received, applied and stale;
- mean inference time of results, and ĉ;
- audio-thread overruns so far (block processing > 8.707 ms, or a late wake-up of more than one block).

**Per hop:**
- DSP f0, clarity and execution time;
- neural request state (requested / skipped), sequence number, send time, completion time, drain time, f0, confidence, inference time, applied or stale.

**Per run:**
- process CPU time, peak working set;
- Godot, Rust, ort and OS versions;
- core assignment;
- clip and run parameters.

## 3. Runs (one device, 3 repeats each)

The runs are executed in interleaved order (repeat 1 of everything, then repeat 2, then repeat 3), so slow drift on the machine does not line up with one condition.

| Block | Load profile | Governor | Repeats | Purpose |
|---|---|---|---:|---|
| **Primary: ramp** | 5 s at L = 0 (warm-up, discarded) + **60 s linear ramp 0 → 100%** | off / on | 3 + 3 | §7 experiment |
| Reference | 65 s at L = 0 | off | 3 | Unloaded output for retained gain; consistency check |
| **Secondary: constant** | 5 s warm-up at L = 0, then 15 s at L ∈ {0, 50, 75, 80, 85, 90}% | off / on | 3 + 3 each | Engine breaking point vs the Phase 6 prediction |

## 4. Measures

**Per run (the primary block reports the median of the 3 repeats, plus the range):**
- frame time median / P95 / P99 / max;
- deadline misses (delta > 33.33 ms + 1 ms tolerance);
- inference rate (requests sent, results applied per second);
- stale results and skipped requests;
- maximum queue depth;
- audio-thread overruns;
- DSP and inference time;
- CPU time and memory.

**Per load decile of the ramp:**
- the same frame and queue measures;
- **retained gain** (RG) of naive switching on the engine's own output: (RPA_run − RPA_DSP) / (RPA_reference − RPA_DSP), using the same frames and the reference contour of the clip. The clip time is the run time modulo the clip length; scoring uses mir_eval semantics with a 50-cent tolerance.

**Constant block:**
- RG and delivery at each load;
- engine breaking point: the lowest load with RG < 10%, as in Phase 6.

## 5. Consistency check (functional, not performance)

This uses the reference runs, first pass of the clip only (t < 43.6 s), and compares the engine with the frozen Python per-frame outputs of the same track and condition:
- **MPM:** the share of DSP frames whose f0 agrees within 1 cent, and the voiced/unvoiced agreement. The time-domain f64 and FFT f32 autocorrelations can flip a peak choice in rare frames; those frames are reported, not hidden.
- **SwiftF0:** for every delivered hop, the share agreeing within 1 cent, plus the maximum confidence difference.
- **Pass threshold:** ≥ 99% of frames agree for each estimator. Missing it is reported as a failed consistency check, and accuracy claims from the engine are then withdrawn.

## 6. Predictions, written down before running

Let ĉ_engine be the measured median inference time.

- **Always-on saturation.** It is predicted where (1 − L)·F < 3.83·ĉ_engine; for ĉ = 1.90 ms that is L ≈ 78%. Beyond it, governor-off should show:
  - unbounded queue growth;
  - stale results rising towards 100% of results;
  - RG falling towards 0;
  - with **no** large frame-time change. The worker has lower priority, so the main thread's frame time should be set by the synthetic load, not by inference.
- **Governor on** should show:
  - queue depth ≤ 2;
  - 0 or almost no stale results at all loads;
  - RG between 0 and 1, decreasing gradually, as in Phase 6;
  - it admits nothing once L·F + ĉ > F.
- **Frame time.** Both modes should miss frame deadlines only when the synthetic load itself reaches about 100%. A frame-time difference between governor on and off would therefore mean the priority separation leaks, and it is reported as such.

**Governor conclusion rule** (from the development plan): the governor is called useful only if telemetry shows that it limits queue growth, stale or wasted inference, or frame-time degradation while keeping a documented minimum of pitch service (DSP output at every hop, and RG > 0 below its admission limit).

## 7. What is not claimed

- No microphone or audio-driver latency: the input is file-driven.
- No other devices, no GPU, no mobile.
- No real game workload: the load is a synthetic busy-wait at the start of each frame.
- The guard arbitration is not run in the engine; the engine uses naive switching, the Phase 5c winner.
- The single-core pinning is a deliberate stress model, not the default Godot scheduling.

---

## Amendment 1 (2026-12-03T18:56:32Z), before any result run

The original text above had sha256 3a3201b5c81a78107aa04ed23bfe9a52597849739cafa321f4fa6533b6260f6b, recorded at 2026-12-03T18:50:35Z. Two smoke runs were made to test the build; they are not result runs and are not reported as results:
- 12 s, unloaded;
- 20 s at L = 85%, governor off and on.

They showed two things.

1. **The deadline as pre-registered rejects every result.** "Age ≤ 100 ms when the main thread drains it" cannot be met at 30 fps, even unloaded: frame → drain age was 102–135 ms (p5–max).
   - Requests are issued at the start of a frame, 5–35 ms after their buffer completes.
   - Results are only drained at the next frame, about 30 ms after they complete.
   - With frame-synchronous request and drain, every neural result is at least one frame older than in the Phase 6 model.

   **Change:** the engine keeps counting stale results by the pre-registered rule; its online "applied" flag is only a counter and feeds back into nothing. **Retained gain is computed offline** from the logged timestamps under three deadline definitions:
   - **(a) pre-registered:** at drain, D = 100 ms. Reported in full.
   - **(b) Phase 6 equivalent (primary for retained gain):** at completion, D = 100 ms. This is the availability definition of Phase 6 and isolates the governor's effect from frame quantisation.
   - **(c) display-aware:** at drain, D = 100 ms + one frame = 133.3 ms.

   Frame-quantisation latency (buffer end → send, done → drain) is reported as a result in its own right.

2. **The engine's inference time is about 1.3 ms, not 1.9 ms.** Rust/ort on a 2,049-sample window, against Python/ONNX. The §6 prediction is restated with the measured value, as §6 already allowed: always-on saturates at L ≈ 1 − 3.83 × ĉ / F, which is about 85% for ĉ = 1.3 ms. The constant-load levels are therefore extended to {0, 50, 75, 80, 85, 90, 95}%.

Nothing else changes.
