"""Phase 4b: repeated timing-only runs on the locked 15-track corpus (clean condition).

Measures timing only; it computes no accuracy metric and never writes into the frozen
results/results_recheck_guitarset_full15/ folder. It reuses the frozen runner's own functions
(thesis_recheck.py, unchanged) so the timed code is the code that produced Phase 3.

Per repeat x track it times:
  * DSP: MPM and YIN at 1024 and 2048 samples, 384-sample hop (per-hop compute).
  * SwiftF0 custom rolling buffers 96/128/192 ms, frame [-4] (per-hop inference incl. resampling).
  * SwiftF0 official stream: every push() is timed, including pushes that emit no frame
    (the Phase 3 runner only kept timings of pushes that emitted frames).

Repeats are the outer loop and the track order is shuffled per repeat (fixed seed), so slow
drift on the machine is spread across tracks rather than confounded with one track.

Usage:
    .venv\\Scripts\\python.exe phase4b_timing.py [--repeats 10] [--tracks ID ...] [--output-dir DIR]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import thesis_recheck as tr  # noqa: E402  (frozen runner, imported unchanged)

SEED = 20261203
HOP_MS = tr.HOP / tr.SR * 1000.0  # 8.707 ms: the per-hop real-time deadline


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def exec_stats(prefix: str, ex: np.ndarray) -> dict:
    return {f"{prefix}_n": int(len(ex)), f"{prefix}_mean_ms": float(np.mean(ex)) if len(ex) else float("nan"),
            f"{prefix}_p50_ms": pct(ex, 50), f"{prefix}_p95_ms": pct(ex, 95), f"{prefix}_p99_ms": pct(ex, 99),
            f"{prefix}_max_ms": float(np.max(ex)) if len(ex) else float("nan"),
            f"{prefix}_over_hop_count": int(np.sum(ex > HOP_MS)),
            f"{prefix}_rtf_p50": pct(ex, 50) / HOP_MS, f"{prefix}_rtf_p99": pct(ex, 99) / HOP_MS}


def official_stream_all_pushes(detector, audio):
    """Same loop as tr.run_swiftf0_official_stream, but every push() duration is kept."""
    stream = detector.stream(fmin=tr.FMIN, fmax=tr.FMAX)
    push_ms, frames = [], []
    for start in range(0, len(audio), tr.HOP):
        end = min(len(audio), start + tr.HOP)
        block = np.asarray(audio[start:end], dtype=np.float32)
        t0 = time.perf_counter()
        result = stream.push(block, tr.SR)
        elapsed = (time.perf_counter() - t0) * 1000.0
        push_ms.append(elapsed)
        if result is None or len(result.timestamps) == 0:
            continue
        available = end / tr.SR + elapsed / 1000.0
        for ts in result.timestamps:
            frames.append((float(ts), end / tr.SR, available))
    return np.asarray(push_ms), frames


def time_track(track_id: str, audio_clean: np.ndarray, repeat: int):
    from swift_f0 import SwiftF0
    rows = []
    base = {"repeat": repeat, "track": track_id, "condition": "Clean",
            "audio_seconds": len(audio_clean) / tr.SR}

    for window in (1024, 2048):
        for method in ("mpm", "yin"):
            recs = tr.run_dsp(audio_clean, window, method)
            ex = np.asarray([r[4] for r in recs])
            ftr = np.asarray([(r[1] - r[0]) * 1000.0 for r in recs])
            rows.append({**base, "family": "DSP", "path": f"{method.upper()}_{window}",
                         **exec_stats("exec", ex),
                         "frame_to_result_p50_ms": pct(ftr, 50), "frame_to_result_p95_ms": pct(ftr, 95),
                         "frame_age_p50_ms": window / 2 / tr.SR * 1000.0,
                         "first_output_ms": recs[0][1] * 1000.0})

    detector = SwiftF0(threads=1, spin=False)
    for buffer_ms in (96, 128, 192):
        recs = tr.run_swiftf0_rolling(detector, audio_clean, buffer_ms)  # includes its own warm-up
        ex = np.asarray([r["exec_ms"] for r in recs])
        ftr = np.asarray([r["frame_to_result_ms"] for r in recs])
        age = np.asarray([r["frame_age_ms"] for r in recs])
        rows.append({**base, "family": "SwiftF0", "path": f"custom_buffer_{buffer_ms}ms",
                     **exec_stats("exec", ex),
                     "frame_to_result_p50_ms": pct(ftr, 50), "frame_to_result_p95_ms": pct(ftr, 95),
                     "frame_age_p50_ms": pct(age, 50), "first_output_ms": recs[0]["available_time"] * 1000.0})

    stream_detector = SwiftF0(threads=1, spin=False)
    push_ms, frames = official_stream_all_pushes(stream_detector, audio_clean)
    ftr = np.asarray([(a - f) * 1000.0 for f, _, a in frames])
    age = np.asarray([(b - f) * 1000.0 for f, b, _ in frames])
    rows.append({**base, "family": "SwiftF0", "path": "official_stream",
                 **exec_stats("exec", push_ms),  # per push, all pushes
                 "frame_to_result_p50_ms": pct(ftr, 50), "frame_to_result_p95_ms": pct(ftr, 95),
                 "frame_age_p50_ms": pct(age, 50), "first_output_ms": frames[0][2] * 1000.0 if frames else float("nan"),
                 "first_push_ms": float(push_ms[0]),
                 "stream_compute_ms_per_audio_second": float(push_ms.sum() / (len(audio_clean) / tr.SR))})
    # Total compute per second of audio, comparable across paths (CPU load proxy).
    for r in rows:
        if "stream_compute_ms_per_audio_second" not in r:
            r["stream_compute_ms_per_audio_second"] = r["exec_mean_ms"] * r["exec_n"] / r["audio_seconds"]
    return rows


def write_csv(path: Path, rows: list[dict]):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def aggregate(rows):
    """Per path: median over all repeat x track values, plus spread of per-repeat medians."""
    metrics = ["exec_p50_ms", "exec_p95_ms", "exec_p99_ms", "exec_max_ms", "exec_rtf_p99",
               "frame_to_result_p50_ms", "frame_to_result_p95_ms", "frame_age_p50_ms", "first_output_ms",
               "stream_compute_ms_per_audio_second"]
    out = []
    for path in sorted({r["path"] for r in rows}):
        sub = [r for r in rows if r["path"] == path]
        repeats = sorted({r["repeat"] for r in sub})
        rec = {"path": path, "family": sub[0]["family"], "n_repeats": len(repeats),
               "n_tracks": len({r["track"] for r in sub}), "n_runs": len(sub),
               "exec_over_hop_total": int(sum(r["exec_over_hop_count"] for r in sub)),
               "exec_samples_total": int(sum(r["exec_n"] for r in sub))}
        for m in metrics:
            vals = np.asarray([r[m] for r in sub if not np.isnan(r[m])])
            per_rep = np.asarray([np.median([r[m] for r in sub if r["repeat"] == k]) for k in repeats])
            rec[f"{m}_median"] = float(np.median(vals))
            rec[f"{m}_per_repeat_min"] = float(per_rep.min())
            rec[f"{m}_per_repeat_max"] = float(per_rep.max())
            rec[f"{m}_per_repeat_cv"] = float(per_rep.std(ddof=1) / per_rep.mean()) if len(per_rep) > 1 and per_rep.mean() else float("nan")
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--tracks", nargs="*")
    ap.add_argument("--manifest", default=str(HERE / "phase2_guitarset_selection_audit.csv"))
    ap.add_argument("--data-home", default=str(HERE.parent / "data" / "guitarset"))
    ap.add_argument("--output-dir", default=str(HERE / "results" / "results_phase4b_timing_repeats"))
    args = ap.parse_args()

    out = Path(args.output_dir)
    if out.resolve() == (HERE / "results" / "results_recheck_guitarset_full15").resolve():
        raise SystemExit("Refusing to write into the frozen Phase 3 folder.")
    out.mkdir(parents=True, exist_ok=True)
    tracks = args.tracks or [r["track"] for r in csv.DictReader(open(args.manifest, encoding="utf-8"))]

    tr.ensure_optional_dependencies()
    clean = {}
    for t in tracks:
        audio, *_ = tr.guitarset_track_data(args.data_home, t)
        clean[t] = tr.build_conditions(audio)["Clean"][0]  # identical to Phase 3's Clean signal

    rng = np.random.default_rng(SEED)
    rows, order_log = [], []
    started = time.time()
    for k in range(1, args.repeats + 1):
        order = list(rng.permutation(tracks))
        order_log.append({"repeat": k, "order": order})
        for t in order:
            t0 = time.time()
            rows.extend(time_track(t, clean[t], k))
            print(f"repeat {k}/{args.repeats} {t}: {time.time() - t0:.1f}s", flush=True)
        write_csv(out / "phase4b_timing_runs.csv", rows)  # checkpoint after each repeat

    agg = aggregate(rows)
    write_csv(out / "phase4b_timing_aggregate.csv", agg)
    modelled = {r["path"]: r["exec_p50_ms_median"] for r in agg}
    (out / "phase4b_modelled_inference_ms.json").write_text(json.dumps({
        "description": "Per path: median over all 150 repeat x track runs of each run's median per-hop compute (ms), "
                       "clean condition (= exec_p50_ms_median in phase4b_timing_aggregate.csv). Fixed modelled "
                       "inference time for the Phase 5b deterministic replay.",
        "values_ms": modelled}, indent=2), encoding="utf-8")
    meta = {
        "generated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": "python_bench/phase4b_timing.py", "runner_imported_unchanged": "python_bench/thesis_recheck.py",
        "repeats": args.repeats, "tracks": tracks, "condition": "Clean", "shuffle_seed": SEED,
        "track_order_per_repeat": order_log, "wall_clock_seconds": round(time.time() - started, 1),
        "hop_deadline_ms": HOP_MS,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                        "numpy": np.__version__, "scipy": version("scipy"), "swift-f0": version("swift-f0"),
                        "onnxruntime": version("onnxruntime")},
        "notes": ["Single machine; other processes were not controlled.",
                  "SwiftF0 rolling paths run the runner's own warm-up; official stream has no warm-up, "
                  "its first push is reported separately as first_push_ms.",
                  "official_stream exec_* statistics are per push over ALL pushes."],
    }
    (out / "phase4b_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("done", out)


if __name__ == "__main__":
    main()
