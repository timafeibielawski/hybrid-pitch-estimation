#!/usr/bin/env python3
"""Phase 5b: deterministic arbitration replay with a fixed modelled inference time.

1. Validation: replay every frozen hybrid (12 guards + naive) with the *measured*
   availability times from the frozen run; all metrics and accepted-correction
   counts must equal the frozen summary exactly.
2. Deterministic replay: the same hybrids with SwiftF0 availability =
   buffer end + Phase 4b median inference time (1.9018 ms for 128 ms).
   Compared cell by cell with the measured-time results.
3. H3 re-test (deployable guard vs naive) on the deterministic results, using the
   Phase 4 statistics code (10,000 bootstrap resamples, seed 20261203).
4. Sensitivity of the guards to inference time: 0 ms, median, P99, max-median
   from Phase 4b, and +10/+25/+50 ms stress levels (bridges to Phase 6).

Output: results/results_phase5b_deterministic_replay/ (never the frozen folder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import replay_engine as re_
import phase4_statistics as p4

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results" / "results_phase5b_deterministic_replay"
AGG = HERE / "results" / "results_phase4b_timing_repeats" / "phase4b_timing_aggregate.csv"
METRICS = ["RPA", "RCA", "VoicingRecall", "VoicingFalseAlarm", "OverallAccuracy",
           "GPE20_joint_voiced", "OctErr_1or2_oct_joint_voiced", "MedianAbsCents_joint_voiced"]
SENS_METHODS = [("spectral_flux", 0.75, True), ("oracle", 0.75, True)]


def timing_levels():
    agg = pd.read_csv(AGG).set_index("path").loc["custom_buffer_128ms"]
    med = re_.modelled_ms()["custom_buffer_128ms"]
    return {
        "zero_0ms": 0.0,
        "median": med,
        "p99": float(agg["exec_p99_ms_median"]),
        "max": float(agg["exec_max_ms_median"]),
        "stress_+10ms": med + 10.0,
        "stress_+25ms": med + 25.0,
        "stress_+50ms": med + 50.0,
    }


def correction_summary(corrections):
    ftr = [c["frame_to_result_ms"] for c in corrections]
    o2r = [c["onset_to_result_ms"] for c in corrections if np.isfinite(c["onset_to_result_ms"])]
    q = lambda a, p: float(np.percentile(a, p)) if a else float("nan")
    return {"accepted_corrections": len(corrections),
            "correction_frame_to_result_p50_ms": q(ftr, 50),
            "correction_frame_to_result_p95_ms": q(ftr, 95),
            "correction_onset_to_result_p50_ms": q(o2r, 50),
            "correction_onset_to_result_p95_ms": q(o2r, 95)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--tracks", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.output_dir).resolve()
    if out == re_.FROZEN.resolve():
        sys.exit("Refusing to write into the frozen benchmark folder.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    levels = timing_levels()
    tracks = args.tracks or re_.tracks()
    frozen = pd.read_csv(re_.FROZEN / "ALL_TRACKS_summary.csv").set_index(["track", "condition", "method"])

    validation, rows, sens = [], [], []
    for track in tracks:
        print(f"[{time.time()-t0:5.0f}s] {track}", flush=True)
        for cond in re_.Cell.conditions(track):
            cell = re_.Cell(track, cond)
            naive_m = cell.evaluate(cell.naive())
            for timing_label in ("measured", "median"):
                rows.append({"track": track, "condition": cond, "method": re_.NAIVE,
                             "timing": timing_label, "inference_ms": np.nan if timing_label == "measured" else levels["median"],
                             **{k: naive_m[k] for k in METRICS}})
            fz = frozen.loc[(track, cond, re_.NAIVE)]
            validation.append({"track": track, "condition": cond, "method": re_.NAIVE,
                               "max_abs_metric_diff": max(abs(naive_m[k] - fz[k]) for k in METRICS if np.isfinite(fz[k])),
                               "accepted_diff": 0})
            for onsets, thr, fb in re_.GUARD_GRID:
                name = re_.guard_name(onsets, thr, fb)
                fz = frozen.loc[(track, cond, name)]
                for timing_label, timing in (("measured", "measured"), ("median", levels["median"])):
                    est, corr = cell.guard(thr, fb, onsets, timing=timing)
                    m = cell.evaluate(est)
                    cs = correction_summary(corr)
                    rows.append({"track": track, "condition": cond, "method": name, "timing": timing_label,
                                 "inference_ms": np.nan if timing == "measured" else timing,
                                 **{k: m[k] for k in METRICS}, **cs})
                    if timing_label == "measured":
                        diffs = [abs(m[k] - fz[k]) for k in METRICS if np.isfinite(fz[k])]
                        validation.append({"track": track, "condition": cond, "method": name,
                                           "max_abs_metric_diff": max(diffs),
                                           "accepted_diff": cs["accepted_corrections"] - int(fz["accepted_corrections"])})
            for label, ms in levels.items():
                for onsets, thr, fb in SENS_METHODS:
                    est, corr = cell.guard(thr, fb, onsets, timing=ms)
                    m = cell.evaluate(est)
                    sens.append({"track": track, "condition": cond, "method": re_.guard_name(onsets, thr, fb),
                                 "timing": label, "inference_ms": ms,
                                 **{k: m[k] for k in ("RPA", "OverallAccuracy", "VoicingFalseAlarm")},
                                 **correction_summary(corr)})

    val = pd.DataFrame(validation)
    val.to_csv(out / "phase5b_validation.csv", index=False)
    bad = val[(val.max_abs_metric_diff > 1e-12) | (val.accepted_diff != 0)]
    if len(bad):
        print(bad.head(20).to_string())
        sys.exit(f"VALIDATION FAILED: {len(bad)} rows differ from the frozen run")

    df = pd.DataFrame(rows)
    df.to_csv(out / "phase5b_replay_metrics.csv", index=False)
    sdf = pd.DataFrame(sens)
    sdf.to_csv(out / "phase5b_sensitivity.csv", index=False)

    # measured vs deterministic, cell by cell
    key = ["track", "condition", "method"]
    a = df[df.timing == "measured"].set_index(key)
    b = df[df.timing == "median"].set_index(key)
    cmp_rows = []
    for method, g in b.groupby(level="method"):
        ga = a.xs(method, level="method"); gb = g.xs(method, level="method")
        row = {"method": method, "cells": len(gb)}
        if gb["accepted_corrections"].notna().all():
            dacc = (gb.accepted_corrections - ga.accepted_corrections)
            row.update({"cells_accepted_changed": int((dacc != 0).sum()),
                        "accepted_diff_min": float(dacc.min()), "accepted_diff_max": float(dacc.max()),
                        "accepted_total_measured": float(ga.accepted_corrections.sum()),
                        "accepted_total_modelled": float(gb.accepted_corrections.sum())})
        for k in ("RPA", "OverallAccuracy", "VoicingFalseAlarm"):
            dk = gb[k] - ga[k]
            row[f"cells_{k}_changed"] = int((dk.abs() > 1e-12).sum())
            row[f"max_abs_{k}_diff_pp"] = float(dk.abs().max() * 100)
        tl_a = ga.groupby(level="track")["RPA"].mean(); tl_b = gb.groupby(level="track")["RPA"].mean()
        row["max_abs_track_RPA_diff_pp"] = float((tl_b - tl_a).abs().max() * 100)
        cmp_rows.append(row)
    pd.DataFrame(cmp_rows).to_csv(out / "phase5b_measured_vs_modelled.csv", index=False)

    # H3 on deterministic results (same estimator as Phase 4, condition-averaged per track)
    rng_seed = p4.SEED
    stat_rows = []
    for timing_label in ("measured", "median"):
        t = df[df.timing == timing_label]
        for metric in ("RPA", "OverallAccuracy", "VoicingFalseAlarm", "OctErr_1or2_oct_joint_voiced"):
            A = t[t.method == re_.DEPLOYABLE].groupby("track")[metric].mean()
            B = t[t.method == re_.NAIVE].groupby("track")[metric].mean()
            d = (A - B.reindex(A.index)).to_numpy()
            st = p4.paired_stats(d, np.random.default_rng(rng_seed))
            stat_rows.append({"comparison": "H3 deployable guard vs naive", "timing": timing_label,
                              "metric": metric, "mean_A": float(A.mean()), "mean_B": float(B.mean()), **st})
    pd.DataFrame(stat_rows).to_csv(out / "phase5b_h3_retest.csv", index=False)

    # sensitivity summary (track-level, condition-averaged)
    s_sum = (sdf.groupby(["method", "timing", "inference_ms", "track"])
             [["RPA", "OverallAccuracy", "VoicingFalseAlarm", "accepted_corrections"]].mean()
             .groupby(level=[0, 1, 2]).mean().reset_index().sort_values(["method", "inference_ms"]))
    s_sum.to_csv(out / "phase5b_sensitivity_summary.csv", index=False)

    files = ["phase5b_validation.csv", "phase5b_replay_metrics.csv", "phase5b_sensitivity.csv",
             "phase5b_measured_vs_modelled.csv", "phase5b_h3_retest.csv", "phase5b_sensitivity_summary.csv"]
    meta = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "script": "python_bench/phase5b_replay.py (engine: python_bench/replay_engine.py)",
        "inputs": ["results/results_recheck_guitarset_full15/ (read-only)",
                   "results/results_phase4b_timing_repeats/phase4b_modelled_inference_ms.json",
                   "results/results_phase4b_timing_repeats/phase4b_timing_aggregate.csv",
                   "results/replay_cache/ (built from the two above plus data/guitarset)"],
        "timing_levels_ms": levels,
        "dsp_modelled_ms": re_.modelled_ms()["MPM_1024"],
        "validation": f"{len(val)} rows: measured-time replay equals frozen metrics (<=1e-12) and accepted corrections exactly",
        "bootstrap": {"n": p4.N_BOOT, "seed": p4.SEED},
        "output_sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "phase5b_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
