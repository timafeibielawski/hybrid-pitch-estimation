"""Phase 4: track-paired statistical analysis of the frozen full-15 GuitarSet benchmark.

Reads only the frozen outputs in results/results_recheck_guitarset_full15/ and writes new phase4_* files
next to them. It never modifies the frozen inputs.

Usage:
    .venv\\Scripts\\python.exe phase4_statistics.py [--results-dir DIR] [--data-home DIR] [--skip-low-register]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy import stats

SEED = 20261203
N_BOOT = 10_000
EXPECTED_TRACKS = 15
EXPECTED_CONDITIONS = 9
DSP_1024_FLOOR_HZ = 44_100 / 512  # half-window lag floor, 86.1328125 Hz
E2_HZ = 82.41

ACCURACY_METRICS = [
    # (column, higher_is_better)
    ("RPA", True),
    ("RCA", True),
    ("OverallAccuracy", True),
    ("VoicingRecall", True),
    ("VoicingFalseAlarm", False),
    ("GPE20_joint_voiced", False),
    ("OctErr_1or2_oct_joint_voiced", False),
    ("MedianAbsCents_joint_voiced", False),
]
LATENCY_METRICS = [
    ("frame_to_result_p50_ms", False),
    ("frame_to_result_p95_ms", False),
    ("first_output_after_stream_start_ms", False),
    ("exec_p50_ms", False),
    ("exec_p95_ms", False),
]

# Pre-registered comparisons (THESIS_NARROWED_SCOPE.md §4). Difference = A - B.
COMPARISONS = [
    {"id": "H1", "name": "Neural buffer: custom 128 ms vs custom 96 ms",
     "A": "SwiftF0_custom_buffer128_frame_minus4", "B": "SwiftF0_custom_buffer96_frame_minus4",
     "primary": ["RPA"]},
    {"id": "H2a", "name": "DSP window: MPM 2048 vs MPM 1024",
     "A": "MPM_2048", "B": "MPM_1024", "primary": ["RPA"]},
    {"id": "H2b", "name": "DSP window: YIN 2048 vs YIN 1024",
     "A": "YIN_2048", "B": "YIN_1024", "primary": ["RPA"]},
    {"id": "H3", "name": "Arbitration: deployable spectral-flux guard vs naive switching",
     "A": "Guard_spectral_flux_onsets_c0.75_fallback1", "B": "Naive_switch_conf_ge_0.5",
     "primary": ["RPA", "OverallAccuracy"]},
    {"id": "H4", "name": "Latency price: custom 128 ms vs official SwiftF0 stream",
     "A": "SwiftF0_custom_buffer128_frame_minus4", "B": "SwiftF0_official_stream",
     "primary": ["RPA"]},
]


def to_float(value: str) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjustment; NaN p-values are ignored and stay NaN."""
    idx = [i for i, p in enumerate(pvalues) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvalues[i])
    m = len(order)
    adjusted = [float("nan")] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def rank_biserial(d: np.ndarray) -> float:
    nz = d[d != 0]
    if len(nz) == 0:
        return float("nan")
    ranks = stats.rankdata(np.abs(nz))
    w_plus = ranks[nz > 0].sum()
    w_minus = ranks[nz < 0].sum()
    return float((w_plus - w_minus) / (w_plus + w_minus))


def effect_label(r: float) -> str:
    if math.isnan(r):
        return "no difference"
    a = abs(r)
    if a < 0.1:
        return "negligible"
    if a < 0.3:
        return "small"
    if a < 0.5:
        return "medium"
    return "large"


def paired_stats(d: np.ndarray, rng: np.random.Generator) -> dict:
    n = len(d)
    out = {"n_pairs": n, "mean_diff": float("nan"), "median_diff": float("nan"),
           "boot_median_ci_low": float("nan"), "boot_median_ci_high": float("nan"),
           "boot_mean_ci_low": float("nan"), "boot_mean_ci_high": float("nan"),
           "n_diff_positive": 0, "n_diff_negative": 0, "n_ties": 0,
           "wilcoxon_W": float("nan"), "p_raw": float("nan"), "wilcoxon_note": "",
           "rank_biserial_r": float("nan"), "effect": "no data"}
    if n == 0:
        out["wilcoxon_note"] = "no paired data"
        return out
    out["mean_diff"] = float(np.mean(d))
    out["median_diff"] = float(np.median(d))
    idx = rng.integers(0, n, size=(N_BOOT, n))
    samples = d[idx]
    meds = np.median(samples, axis=1)
    means = np.mean(samples, axis=1)
    out["boot_median_ci_low"], out["boot_median_ci_high"] = (float(x) for x in np.percentile(meds, [2.5, 97.5]))
    out["boot_mean_ci_low"], out["boot_mean_ci_high"] = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    # Sign counts of A - B; whether positive is "better" depends on higher_is_better.
    out["n_diff_positive"] = int(np.sum(d > 0))
    out["n_diff_negative"] = int(np.sum(d < 0))
    out["n_ties"] = int(np.sum(d == 0))
    if np.all(d == 0):
        out["wilcoxon_note"] = "all paired differences are zero; test not applicable"
        out["effect"] = "no difference"
        return out
    res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    out["wilcoxon_W"] = float(res.statistic)
    out["p_raw"] = float(res.pvalue)
    if out["n_ties"]:
        out["wilcoxon_note"] = f"{out['n_ties']} zero differences dropped (zero_method=wilcox)"
    out["rank_biserial_r"] = rank_biserial(d)
    nonzero = n - out["n_ties"]
    # With fewer than 6 non-zero pairs a two-sided exact Wilcoxon cannot reach p < .05 and r is unstable.
    out["effect"] = "too few non-zero pairs" if nonzero < 6 else effect_label(out["rank_biserial_r"])
    return out


def load_summary(results_dir: Path):
    rows = list(csv.DictReader((results_dir / "ALL_TRACKS_summary.csv").open(encoding="utf-8")))
    table = {}
    for r in rows:
        key = (r["track"], r["condition"], r["method"])
        if key in table:
            raise RuntimeError(f"Duplicate summary row: {key}")
        table[key] = r
    return rows, table


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def method_labels(rows, out: Path):
    counts = defaultdict(int)
    tracks = defaultdict(set)
    conds = defaultdict(set)
    for r in rows:
        counts[r["method"]] += 1
        tracks[r["method"]].add(r["track"])
        conds[r["method"]].add(r["condition"])
    labels = [{"method": m, "rows": counts[m], "tracks": len(tracks[m]), "conditions": len(conds[m])}
              for m in sorted(counts)]
    write_csv(out, labels)
    return labels


def descriptives(rows, tracks, conditions, methods, out: Path):
    """Across-track mean/median/SD for every method x condition x metric, plus condition_average."""
    metrics = [m for m, _ in ACCURACY_METRICS + LATENCY_METRICS]
    by = defaultdict(dict)
    for r in rows:
        by[(r["method"], r["condition"])][r["track"]] = r
    result = []
    for method in methods:
        for cond in conditions + ["condition_average"]:
            for metric in metrics:
                if cond == "condition_average":
                    vals = []
                    for t in tracks:
                        per = [to_float(by[(method, c)][t][metric]) for c in conditions if t in by[(method, c)]]
                        per = [v for v in per if not math.isnan(v)]
                        if len(per) == len(conditions):
                            vals.append(float(np.mean(per)))
                else:
                    vals = [to_float(by[(method, cond)][t][metric]) for t in tracks if t in by[(method, cond)]]
                    vals = [v for v in vals if not math.isnan(v)]
                if not vals:
                    continue
                a = np.asarray(vals)
                result.append({"method": method, "condition": cond, "metric": metric, "n_tracks": len(a),
                               "mean": float(a.mean()), "median": float(np.median(a)),
                               "sd": float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
                               "min": float(a.min()), "max": float(a.max())})
    write_csv(out, result)
    return result


def run_comparisons(table, tracks, conditions):
    rng = np.random.default_rng(SEED)
    results = []
    for comp in COMPARISONS:
        for metric, higher_better in ACCURACY_METRICS + LATENCY_METRICS:
            is_latency = metric in dict(LATENCY_METRICS)
            # per-condition values for both methods
            per_cond = {}
            for cond in conditions:
                pairs = []
                missing = []
                for t in tracks:
                    a = to_float(table.get((t, cond, comp["A"]), {}).get(metric))
                    b = to_float(table.get((t, cond, comp["B"]), {}).get(metric))
                    if math.isnan(a) or math.isnan(b):
                        missing.append(t)
                    else:
                        pairs.append((t, a, b))
                per_cond[cond] = (pairs, missing)
            if all(len(p) == 0 for p, _ in per_cond.values()):
                continue  # metric not defined for this pair of methods
            family = []
            for cond in conditions:
                pairs, missing = per_cond[cond]
                d = np.asarray([a - b for _, a, b in pairs], dtype=float)
                s = paired_stats(d, rng)
                row = {"comparison_id": comp["id"], "comparison": comp["name"], "method_A": comp["A"],
                       "method_B": comp["B"], "metric": metric,
                       "metric_kind": "latency" if is_latency else "accuracy",
                       "higher_is_better": higher_better,
                       "role": "primary" if metric in comp["primary"] else "secondary",
                       "aggregation": "per_condition", "condition": cond,
                       "mean_A": float(np.mean([a for _, a, _ in pairs])) if pairs else float("nan"),
                       "mean_B": float(np.mean([b for _, _, b in pairs])) if pairs else float("nan"),
                       **s, "missing_tracks": ";".join(missing)}
                family.append(row)
            adjusted = holm([r["p_raw"] for r in family])
            for r, p in zip(family, adjusted):
                r["p_holm"] = p
                r["holm_family"] = f"{comp['id']}|{metric}|9 per-condition tests"
            results.extend(family)

            # condition_average: one mean over the nine conditions per track per method
            pairs, missing = [], []
            for t in tracks:
                av = [to_float(table.get((t, c, comp["A"]), {}).get(metric)) for c in conditions]
                bv = [to_float(table.get((t, c, comp["B"]), {}).get(metric)) for c in conditions]
                if any(math.isnan(x) for x in av + bv):
                    missing.append(t)
                    continue
                pairs.append((t, float(np.mean(av)), float(np.mean(bv))))
            d = np.asarray([a - b for _, a, b in pairs], dtype=float)
            s = paired_stats(d, rng)
            results.append({"comparison_id": comp["id"], "comparison": comp["name"], "method_A": comp["A"],
                            "method_B": comp["B"], "metric": metric,
                            "metric_kind": "latency" if is_latency else "accuracy",
                            "higher_is_better": higher_better,
                            "role": "primary" if metric in comp["primary"] else "secondary",
                            "aggregation": "condition_average", "condition": "condition_average",
                            "mean_A": float(np.mean([a for _, a, _ in pairs])) if pairs else float("nan"),
                            "mean_B": float(np.mean([b for _, _, b in pairs])) if pairs else float("nan"),
                            **s, "missing_tracks": ";".join(missing),
                            "p_holm": float("nan"), "holm_family": ""})

    # Holm across the pre-registered primary condition-average tests.
    prim = [r for r in results if r["aggregation"] == "condition_average" and r["role"] == "primary"]
    for r, p in zip(prim, holm([r["p_raw"] for r in prim])):
        r["p_holm"] = p
        r["holm_family"] = f"primary condition_average family ({len(prim)} tests)"
    # Secondary condition-average tests: exploratory, Holm within comparison across metrics.
    for comp in COMPARISONS:
        sec = [r for r in results if r["aggregation"] == "condition_average" and r["role"] == "secondary"
               and r["comparison_id"] == comp["id"]]
        for r, p in zip(sec, holm([r["p_raw"] for r in sec])):
            r["p_holm"] = p
            r["holm_family"] = f"{comp['id']} secondary condition_average metrics ({len(sec)} tests, exploratory)"
    return results


def percentile(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def timing_summary(results_dir: Path, tracks, out: Path):
    rows = []
    for t in tracks:
        sw = list(csv.DictReader((results_dir / f"{t}_timing_swiftf0.csv").open(encoding="utf-8")))
        by_path = defaultdict(list)
        for r in sw:
            by_path[r["path"]].append(r)
        for path, recs in sorted(by_path.items()):
            first = defaultdict(lambda: float("inf"))
            for r in recs:
                first[r["condition"]] = min(first[r["condition"]], to_float(r["available_time"]))
            ftr = np.asarray([to_float(r["frame_to_result_ms"]) for r in recs])
            age = np.asarray([to_float(r["frame_age_ms"]) for r in recs])
            ex = np.asarray([to_float(r["exec_ms"]) for r in recs])
            rows.append({"level": "track", "track": t, "family": "SwiftF0", "path": path,
                         "n_records": len(recs), "n_conditions": len(first),
                         "first_output_ms_median_over_conditions": float(np.median(list(first.values()))) * 1000.0,
                         "frame_age_p50_ms": percentile(age, 50),
                         "frame_to_result_p50_ms": percentile(ftr, 50), "frame_to_result_p95_ms": percentile(ftr, 95),
                         "exec_p50_ms": percentile(ex, 50), "exec_p95_ms": percentile(ex, 95),
                         "exec_p99_ms": percentile(ex, 99), "exec_max_ms": float(np.max(ex))})
        ds = list(csv.DictReader((results_dir / f"{t}_timing_dsp.csv").open(encoding="utf-8")))
        by_m = defaultdict(list)
        for r in ds:
            by_m[f"{r['method']}_{r['window']}"].append(r)
        for path, recs in sorted(by_m.items()):
            first = defaultdict(lambda: float("inf"))
            for r in recs:
                first[r["condition"]] = min(first[r["condition"]], to_float(r["available_time"]))
            ex = np.asarray([to_float(r["exec_ms"]) for r in recs])
            # Same definition as SwiftF0: available_time minus the timestamp the estimate represents.
            ftr = np.asarray([(to_float(r["available_time"]) - to_float(r["frame_time"])) * 1000.0 for r in recs])
            rows.append({"level": "track", "track": t, "family": "DSP", "path": path,
                         "n_records": len(recs), "n_conditions": len(first),
                         "first_output_ms_median_over_conditions": float(np.median(list(first.values()))) * 1000.0,
                         "frame_to_result_p50_ms": percentile(ftr, 50), "frame_to_result_p95_ms": percentile(ftr, 95),
                         "exec_p50_ms": percentile(ex, 50), "exec_p95_ms": percentile(ex, 95),
                         "exec_p99_ms": percentile(ex, 99), "exec_max_ms": float(np.max(ex))})
    agg = []
    paths = sorted({(r["family"], r["path"]) for r in rows})
    for fam, path in paths:
        sub = [r for r in rows if r["path"] == path]
        rec = {"level": "aggregate_over_tracks", "track": f"median of {len(sub)} tracks [min-max]",
               "family": fam, "path": path, "n_records": sum(r["n_records"] for r in sub),
               "n_conditions": min(r["n_conditions"] for r in sub)}
        for k in ["first_output_ms_median_over_conditions", "frame_age_p50_ms", "frame_to_result_p50_ms",
                  "frame_to_result_p95_ms", "exec_p50_ms", "exec_p95_ms", "exec_p99_ms", "exec_max_ms"]:
            vals = [r[k] for r in sub if k in r and not math.isnan(r[k])]
            if vals:
                rec[k] = float(np.median(vals))
                rec[k + "_track_min"] = float(np.min(vals))
                rec[k + "_track_max"] = float(np.max(vals))
        agg.append(rec)
    write_csv(out, rows + agg)
    return rows, agg


def low_register(data_home: str, tracks, out: Path):
    """Deterministic range check: share of scored reference frames below the 1024-sample lag floor."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from thesis_recheck import guitarset_track_data
    # Bands: below the 70 Hz search floor (physically implausible in standard tuning; these come
    # from linear interpolation of string contours towards 0 Hz at contour edges), between 70 Hz
    # and E2-50 cents, the E2 region (+-50 cents), and E2+50 cents up to the 1024-sample floor.
    # (The interpolation explanation for the <70 Hz band is a working hypothesis, not yet verified.)
    e2_lo, e2_hi = E2_HZ * 2 ** (-50 / 1200), E2_HZ * 2 ** (50 / 1200)
    bands = [("frames_below_70Hz_interp_artifact", 0.0, 70.0),
             ("frames_70Hz_to_E2_minus_50c", 70.0, e2_lo),
             ("frames_E2_pm_50c", e2_lo, e2_hi),
             ("frames_E2_plus_50c_to_86_13Hz", e2_hi, DSP_1024_FLOOR_HZ)]
    rows = []
    for t in tracks:
        _, _, ref_f0, _, _ = guitarset_track_data(data_home, t)
        voiced = ref_f0[ref_f0 > 0]
        rec = {"track": t, "eligible_voiced_frames_5ms": int(len(voiced)),
               "frames_below_86_13Hz": int(np.sum(voiced < DSP_1024_FLOOR_HZ))}
        for name, lo, hi in bands:
            rec[name] = int(np.sum((voiced >= lo) & (voiced < hi)))
        rec["share_below_86_13Hz"] = rec["frames_below_86_13Hz"] / len(voiced)
        rec["share_E2_region_to_86_13Hz"] = (rec["frames_E2_pm_50c"] + rec["frames_E2_plus_50c_to_86_13Hz"]) / len(voiced)
        rows.append(rec)
    total = {"track": "ALL"}
    for k in rows[0]:
        if k != "track" and not k.startswith("share"):
            total[k] = sum(r[k] for r in rows)
    total["share_below_86_13Hz"] = total["frames_below_86_13Hz"] / total["eligible_voiced_frames_5ms"]
    total["share_E2_region_to_86_13Hz"] = (total["frames_E2_pm_50c"] + total["frames_E2_plus_50c_to_86_13Hz"]) / total["eligible_voiced_frames_5ms"]
    rows.append(total)
    write_csv(out, rows)
    return rows


def figures(results_dir: Path, table, tracks, conditions, stats_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def cond_avg(method, metric):
        vals = []
        for t in tracks:
            v = [to_float(table[(t, c, method)][metric]) for c in conditions]
            vals.append(np.mean(v))
        return np.asarray(vals)

    # Accuracy vs latency (Pareto view). Two panels so that one latency definition is used per axis:
    # (a) startup = first output after stream start, (b) steady-state frame-to-result (P50).
    timing = {r["path"]: r for r in csv.DictReader((results_dir / "phase4_timing_summary.csv").open(encoding="utf-8"))
              if r["level"] == "aggregate_over_tracks"}
    pts = [("MPM_1024", "MPM 1024", "MPM_1024"), ("MPM_2048", "MPM 2048", "MPM_2048"),
           ("YIN_1024", "YIN 1024", "YIN_1024"), ("YIN_2048", "YIN 2048", "YIN_2048"),
           ("SwiftF0_custom_buffer96_frame_minus4", "SwiftF0 96 ms", "custom_buffer_96ms"),
           ("SwiftF0_custom_buffer128_frame_minus4", "SwiftF0 128 ms", "custom_buffer_128ms"),
           ("SwiftF0_custom_buffer192_frame_minus4", "SwiftF0 192 ms", "custom_buffer_192ms"),
           ("SwiftF0_official_stream", "SwiftF0 official", "official_stream")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, key, xlabel in [(axes[0], "first_output_ms_median_over_conditions", "Startup: first output after stream start (ms)"),
                            (axes[1], "frame_to_result_p50_ms", "Steady state: frame-to-result P50 (ms)")]:
        for method, label, path in pts:
            rpa = cond_avg(method, "RPA")
            latency = float(timing[path][key])
            lo, hi = np.percentile(rpa, [25, 75])
            ax.errorbar(latency, np.median(rpa), yerr=[[np.median(rpa) - lo], [hi - np.median(rpa)]],
                        fmt="o", capsize=3, color="#1f4e79" if "SwiftF0" in method else "#b45309")
            ax.annotate(label, (latency, np.median(rpa)), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("RPA, condition-averaged (median, IQR over 15 tracks)")
    fig.suptitle("Accuracy vs. latency, full-15 GuitarSet, 9 conditions (median of track-level timing)", fontsize=10)
    fig.tight_layout()
    fig.savefig(results_dir / "phase4_fig_accuracy_latency.png", dpi=160)
    plt.close(fig)

    # Paired-difference plot for primary RPA comparisons, per condition.
    prim = [r for r in stats_rows if r["metric"] == "RPA" and r["aggregation"] == "per_condition"]
    ids = [c["id"] for c in COMPARISONS]
    fig, axes = plt.subplots(1, len(ids), figsize=(3.0 * len(ids), 4.2), sharey=True)
    for ax, cid in zip(axes, ids):
        sub = [r for r in prim if r["comparison_id"] == cid]
        y = np.arange(len(sub))
        med = [r["median_diff"] * 100 for r in sub]
        lo = [(r["median_diff"] - r["boot_median_ci_low"]) * 100 for r in sub]
        hi = [(r["boot_median_ci_high"] - r["median_diff"]) * 100 for r in sub]
        ax.errorbar(med, y, xerr=[lo, hi], fmt="o", capsize=2, color="#1f4e79")
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(cid, fontsize=10)
        ax.set_xlabel("ΔRPA A−B (pp)")
        ax.grid(alpha=0.3)
    axes[0].set_yticks(np.arange(len(conditions)))
    axes[0].set_yticklabels([r["condition"] for r in prim if r["comparison_id"] == ids[0]], fontsize=8)
    fig.suptitle("Median paired RPA difference with bootstrap 95% CI (n = 15 tracks)", fontsize=10)
    fig.tight_layout()
    fig.savefig(results_dir / "phase4_fig_paired_rpa.png", dpi=160)
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(here / "results" / "results_recheck_guitarset_full15"))
    ap.add_argument("--manifest", default=str(here / "phase2_guitarset_selection_audit.csv"))
    ap.add_argument("--data-home", default=str(here.parent / "data" / "guitarset"))
    ap.add_argument("--skip-low-register", action="store_true")
    args = ap.parse_args()
    results_dir = Path(args.results_dir)

    rows, table = load_summary(results_dir)
    manifest_tracks = [r["track"] for r in csv.DictReader(Path(args.manifest).open(encoding="utf-8"))]
    tracks = sorted({r["track"] for r in rows})
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    methods = sorted({r["method"] for r in rows})

    checks = {
        "tracks_equal_manifest": sorted(manifest_tracks) == tracks,
        "n_tracks": len(tracks), "n_conditions": len(conditions), "n_methods": len(methods),
        "summary_rows": len(rows), "expected_rows": len(tracks) * len(conditions) * len(methods),
    }
    if not checks["tracks_equal_manifest"] or len(tracks) != EXPECTED_TRACKS or len(conditions) != EXPECTED_CONDITIONS:
        raise RuntimeError(f"Input integrity check failed: {checks}")
    if checks["summary_rows"] != checks["expected_rows"]:
        raise RuntimeError(f"Missing or extra summary rows: {checks}")
    for comp in COMPARISONS:
        for m in (comp["A"], comp["B"]):
            if m not in methods:
                raise RuntimeError(f"Method label not found in output: {m}")

    labels = method_labels(rows, results_dir / "phase4_method_labels.csv")
    descriptives(rows, tracks, conditions, methods, results_dir / "phase4_descriptives.csv")
    stats_rows = run_comparisons(table, tracks, conditions)
    write_csv(results_dir / "phase4_statistics.csv", stats_rows)
    timing_summary(results_dir, tracks, results_dir / "phase4_timing_summary.csv")
    low = None
    if not args.skip_low_register:
        low = low_register(args.data_home, tracks, results_dir / "phase4_low_register.csv")
    figures(results_dir, table, tracks, conditions, stats_rows)

    # Acceptance checks recorded alongside the outputs.
    prim = [r for r in stats_rows if r["role"] == "primary"]
    checks.update({
        "primary_rows": len(prim),
        "primary_rows_with_15_pairs": sum(1 for r in prim if r["n_pairs"] == EXPECTED_TRACKS),
        "primary_rows_missing_pairs": [f"{r['comparison_id']}|{r['metric']}|{r['condition']}|{r['missing_tracks']}"
                                       for r in prim if r["n_pairs"] != EXPECTED_TRACKS],
        "statistical_unit": "track (15 paired recordings); no per-frame or per-note observations tested",
        "condition_average": "one mean over 9 conditions per track per method",
    })
    meta = {
        "generated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": "python_bench/phase4_statistics.py",
        "inputs": ["ALL_TRACKS_summary.csv", "*_timing_dsp.csv", "*_timing_swiftf0.csv",
                   "python_bench/phase2_guitarset_selection_audit.csv"],
        "bootstrap": {"type": "percentile, resampling tracks", "repetitions": N_BOOT, "seed": SEED,
                      "rng": "numpy.random.default_rng"},
        "wilcoxon": "scipy.stats.wilcoxon, two-sided, zero_method='wilcox'",
        "effect_size": "matched-pairs rank-biserial r (|r|<.1 negligible, <.3 small, <.5 medium, else large)",
        "multiplicity": "Holm within each comparison x metric over 9 per-condition tests; Holm across the "
                        "pre-registered primary condition_average tests; secondary condition_average tests "
                        "Holm within comparison and labelled exploratory",
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "scipy": version("scipy"), "matplotlib": version("matplotlib")},
        "checks": checks,
        "method_labels": labels,
    }
    (results_dir / "phase4_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if low:
        print("low-register ALL:", low[-1])


if __name__ == "__main__":
    main()
