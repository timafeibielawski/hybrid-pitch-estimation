#!/usr/bin/env python3
"""Phase 6: trace-driven governor simulation (policy behaviour under a modelled budget).

Implements results/results_phase6_governor_sim/PHASE6_DESIGN.md (hash recorded in
the run metadata). Inputs come from the Phase 5b replay engine; inference cost is
the Phase 4b median (1.9018 ms). Simulation only -- not an engine measurement.

Outputs (results/results_phase6_governor_sim/):
  phase6_cells.csv        policy x load profile x arbitration x track x condition
  phase6_ramp_bins.csv    per load decile counts under the ramp profile
  phase6_tracks.csv       condition-averaged track values
  phase6_summary.csv      track-mean curves per policy x load x arbitration
  phase6_breaking_points.csv
  phase6_ramp_retained_gain.csv
  phase6_fig_*.png, phase6_run_metadata.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import replay_engine as re_
import thesis_recheck as tr
from phase5a_diagnosis import frame_scores

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "results_phase6_governor_sim"
DESIGN = OUT / "PHASE6_DESIGN.md"
DESIGN_SHA_BEFORE_CODE = "a5e289d4d035b5ea9cb8afd69af81c348ccd3c7384ebb22f302ce4012514f5a8"

F_MS = 1000.0 / 30.0
C_MS = re_.modelled_ms()["custom_buffer_128ms"]
HOP_MS = 1000.0 * tr.HOP / tr.SR
D_PRIMARY, D_SENS = 100.0, 250.0
CONST_LOADS = (0.0, 0.25, 0.50, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
PROFILES = [f"const_{int(round(L*100)):03d}" for L in CONST_LOADS] + ["ramp"]
POLICIES = ("k1", "k2", "k4", "k8", "governor")
N_BINS = 10


def load_fn(profile: str, end_ms: float):
    if profile == "ramp":
        return lambda f: min(1.0, max(0.0, (f * F_MS) / end_ms))
    L = int(profile.split("_")[1]) / 100.0
    return lambda f: L


def run_work(t: float, work: float, L, horizon: float) -> float:
    """Advance `work` ms of worker CPU from time t (ms), using only the part of each
    engine frame not taken by background load. Returns the completion time or nan."""
    # The frame index is tracked as an integer: recomputing it from t with floor
    # division can fall back into the previous frame through rounding and never advance.
    f = int(t // F_MS)
    if (f + 1) * F_MS <= t:
        f += 1
    while True:
        fs = f * F_MS
        busy_end = fs + L(f) * F_MS
        if t < busy_end:
            t = busy_end
        free = fs + F_MS - t
        if free >= work:
            return t + work
        if free > 0:
            work -= free
        f += 1
        t = f * F_MS
        if t > horizon:
            return math.nan


def simulate(req_ms: np.ndarray, policy: str, L, horizon: float):
    n = len(req_ms)
    comp = np.full(n, np.nan)
    admitted = np.zeros(n, dtype=bool)
    worker_free = 0.0
    outstanding: deque = deque()
    per_frame: dict[int, int] = {}
    max_depth = 0
    k = int(policy[1:]) if policy.startswith("k") else None
    for i, r in enumerate(req_ms):
        while outstanding and outstanding[0] <= r:
            outstanding.popleft()
        if k is not None:
            if i % k:
                continue
        else:
            f = int(r // F_MS)
            used = per_frame.get(f, 0)
            if L(f) * F_MS + (used + 1) * C_MS > F_MS + 1e-9 or len(outstanding) > 1:
                continue
            per_frame[f] = used + 1
        admitted[i] = True
        if not math.isfinite(worker_free):
            outstanding.append(math.inf)
            max_depth = max(max_depth, len(outstanding))
            continue
        c = run_work(max(r, worker_free), C_MS, L, horizon)
        comp[i] = c
        worker_free = c if math.isfinite(c) else math.inf
        outstanding.append(c if math.isfinite(c) else math.inf)
        max_depth = max(max_depth, len(outstanding))
    return admitted, comp, max_depth


def delivered_records(cell, idx, comp, deadline_ms):
    a = cell.ai[128]
    recs = []
    for i in idx:
        avail_ms = comp[i]
        if not math.isfinite(avail_ms):
            continue
        ft = float(a["frame_time"][i])
        if avail_ms - ft * 1000.0 > deadline_ms:
            continue
        at = avail_ms / 1000.0
        recs.append({"frame_time": ft, "buffer_end_time": float(a["buffer_end_time"][i]),
                     "available_time": at, "f0": float(a["f0"][i]),
                     "confidence": float(a["confidence"][i]),
                     "frame_to_result_ms": (at - ft) * 1000.0})
    return recs


def naive_from(cell, recs):
    out = cell.dsp_f0.copy()
    for r in recs:
        if r["confidence"] >= 0.5 and r["f0"] > 0:
            out[tr.nearest_index(cell.dsp_t, r["frame_time"])] = r["f0"]
    return out


def gate_from(cell, est, recs):
    out = est.copy()
    half = HOP_MS / 2000.0
    for r in recs:
        if r["confidence"] < 0.5:
            j = tr.nearest_index(cell.dsp_t, r["frame_time"])
            if abs(cell.dsp_t[j] - r["frame_time"]) <= half and out[j] > 0:
                out[j] = -out[j]
    return out


def metrics(cell, est):
    m = cell.evaluate(est)
    return {k: m[k] for k in ("RPA", "OverallAccuracy", "VoicingRecall", "VoicingFalseAlarm",
                              "OctErr_1or2_oct_joint_voiced")}


def run_track(track: str):
    rows, bins = [], []
    for cond in re_.Cell.conditions(track):
        cell = re_.Cell(track, cond)
        a = cell.ai[128]
        req_ms = a["buffer_end_time"] * 1000.0
        end_ms = float(cell.dsp_t[-1] * 1000.0)
        horizon = end_ms + 5000.0
        audio_s = cell.interval[1] - cell.interval[0]
        dur_s = end_ms / 1000.0
        base = {"track": track, "condition": cond}
        dsp_m = metrics(cell, cell.dsp_f0)
        rows.append({**base, "policy": "dsp_only", "profile": "any", "arbitration": "none",
                     "deadline_ms": np.nan, **dsp_m, "requests_per_s": 0.0, "executed_per_s": 0.0,
                     "delivered_per_s": 0.0, "wasted_per_s": 0.0, "cpu_ms_per_s": 0.0})
        ok_dsp = frame_scores(cell.ref_t, cell.ref_f0, cell.dsp_t, cell.dsp_f0, cell.interval)
        ref_times, ref_v, ok_dsp_v = ok_dsp[0], ok_dsp[2], ok_dsp[4]
        ref_load_bin = np.minimum((ref_times * 1000.0 / end_ms * N_BINS).astype(int), N_BINS - 1)
        ref0 = {}
        for profile in PROFILES:
            L = load_fn(profile, end_ms)
            for policy in POLICIES:
                admitted, comp, max_depth = simulate(req_ms, policy, L, horizon)
                idx = np.flatnonzero(admitted)
                executed = np.isfinite(comp[idx])
                stats = {"requests_per_s": len(idx) / dur_s,
                         "executed_per_s": int(executed.sum()) / dur_s,
                         "cpu_ms_per_s": int(executed.sum()) * C_MS / dur_s,
                         "max_queue_depth": max_depth}
                for D in (D_PRIMARY, D_SENS):
                    recs = delivered_records(cell, idx, comp, D)
                    lat = [r["frame_to_result_ms"] for r in recs]
                    dstats = {**stats, "delivered_per_s": len(recs) / dur_s,
                              "wasted_per_s": (int(executed.sum()) - len(recs)) / dur_s,
                              "latency_p50_ms": float(np.median(lat)) if lat else np.nan,
                              "latency_p95_ms": float(np.percentile(lat, 95)) if lat else np.nan}
                    est_n = naive_from(cell, recs)
                    mn = metrics(cell, est_n)
                    mg = metrics(cell, gate_from(cell, est_n, recs))
                    rows.append({**base, "policy": policy, "profile": profile, "arbitration": "naive",
                                 "deadline_ms": D, **mn, "OA_gated": mg["OverallAccuracy"],
                                 "VFA_gated": mg["VoicingFalseAlarm"], "VR_gated": mg["VoicingRecall"], **dstats})
                    if D != D_PRIMARY:
                        continue
                    est_g, corr = tr.hybrid_arbitration(cell.dsp_records("modelled"), recs, cell.sf_onsets,
                                                        confidence_threshold=0.75, use_clarity_fallback=True)
                    rows.append({**base, "policy": policy, "profile": profile, "arbitration": "guard",
                                 "deadline_ms": D, **metrics(cell, est_g),
                                 "accepted_corrections": len(corr), **dstats})
                    if profile == "const_000" and policy == "k1":
                        ref0 = {"naive": est_n, "guard": est_g}
                    if profile == "ramp":
                        for arb, est in (("naive", est_n), ("guard", est_g)):
                            okp = frame_scores(cell.ref_t, cell.ref_f0, cell.dsp_t, est, cell.interval)[4]
                            ok0 = frame_scores(cell.ref_t, cell.ref_f0, cell.dsp_t, ref0[arb], cell.interval)[4]
                            for b in range(N_BINS):
                                sel = (ref_load_bin == b) & ref_v
                                bins.append({**base, "policy": policy, "arbitration": arb, "load_bin": b,
                                             "voiced": int(sel.sum()), "correct_policy": int(okp[sel].sum()),
                                             "correct_dsp": int(ok_dsp_v[sel].sum()),
                                             "correct_unloaded": int(ok0[sel].sum())})
    return rows, bins


def figures(summary: pd.DataFrame, dsp_rpa: float, ramp: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"k1": "#534AB7", "k2": "#7F77DD", "k4": "#AFA9EC", "k8": "#CECBF6", "governor": "#0F6E56"}
    labels = {"k1": "Always-on (k=1)", "k2": "Every 2nd hop", "k4": "Every 4th hop", "k8": "Every 8th hop",
              "governor": "Budget governor"}
    c = summary[(summary.profile != "ramp") & (summary.deadline_ms == D_PRIMARY)].copy()
    c["load"] = c.profile.str[-3:].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for arb, ax in zip(("naive", "guard"), axes):
        for p in POLICIES:
            d = c[(c.arbitration == arb) & (c.policy == p)].sort_values("load")
            ax.plot(d.load, d.RPA * 100, marker="o", ms=3.5, lw=1.8 if p in ("k1", "governor") else 1.2,
                    color=colors[p], label=labels[p])
        ax.axhline(dsp_rpa * 100, color="#888780", ls="--", lw=1, label="DSP only")
        ax.set_title(f"{'Naive switching' if arb == 'naive' else 'Current guard'}: accuracy vs background load",
                     fontsize=10, loc="left")
        ax.set_xlabel("Constant background load (% of 33.3 ms frame)")
        ax.set_ylabel("RPA (%, track mean)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "phase6_fig_accuracy_vs_load.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    d = c[c.arbitration == "naive"]
    for p in POLICIES:
        dd = d[d.policy == p].sort_values("load")
        ax.plot(dd.cpu_ms_per_s, dd.RPA * 100, marker="o", ms=3.5, color=colors[p], label=labels[p], lw=1.2)
    ax.axhline(dsp_rpa * 100, color="#888780", ls="--", lw=1, label="DSP only")
    ax.set_xlabel("Inference CPU actually executed (ms per audio second)")
    ax.set_ylabel("RPA (%, track mean)")
    ax.set_title("Naive switching: accuracy vs compute (points = load levels)", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "phase6_fig_accuracy_vs_compute.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    r = ramp[ramp.arbitration == "naive"]
    for p in POLICIES:
        rr = r[r.policy == p].sort_values("load_bin")
        ax.plot((rr.load_bin + 0.5) * 10, rr.retained_gain_pct, marker="o", ms=3.5, color=colors[p],
                label=labels[p], lw=1.2)
    ax.axhline(0, color="#888780", ls="--", lw=1)
    ax.set_xlabel("Background load during the ramp (decile midpoint, %)")
    ax.set_ylabel("Retained gain over DSP (%)")
    ax.set_title("Ramp 0→100%: share of the unloaded neural gain kept", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "phase6_fig_ramp_retained_gain.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output-dir", default=str(OUT))
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.output_dir).resolve()
    if out == re_.FROZEN.resolve():
        sys.exit("Refusing to write into the frozen benchmark folder.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tracks = args.tracks or re_.tracks()
    for t in tracks:                      # build caches serially before forking
        re_.load_track(t)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(run_track, tracks))
    rows = [r for rs, _ in results for r in rs]
    bins = [b for _, bs in results for b in bs]
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "phase6_cells.csv", index=False)
    bdf = pd.DataFrame(bins)
    bdf.to_csv(out / "phase6_ramp_bins.csv", index=False)

    # validation: unloaded always-on equals Phase 5c naive / Phase 5b modelled guard exactly
    p5c = pd.read_csv(HERE / "results" / "results_phase5c_lopo" / "phase5c_candidate_cells.csv")
    p5c = p5c[~p5c.gated].set_index(["track", "condition", "candidate"]).RPA
    v = cells[(cells.policy == "k1") & (cells.profile == "const_000") & (cells.deadline_ms == D_PRIMARY)]
    worst = 0.0
    for _, r in v.iterrows():
        ref = p5c.loc[(r.track, r.condition, "naive" if r.arbitration == "naive" else "guard_t0.75_leashOn_onsetsOn")]
        worst = max(worst, abs(r.RPA - ref))
    if worst > 1e-12:
        sys.exit(f"VALIDATION FAILED: unloaded always-on differs from Phase 5c by {worst}")

    keys = ["policy", "profile", "arbitration", "deadline_ms"]
    num = [c for c in cells.columns if c not in keys + ["track", "condition"]]
    tracks_df = cells.groupby(keys + ["track"], dropna=False)[num].mean().reset_index()
    tracks_df.to_csv(out / "phase6_tracks.csv", index=False)
    summary = tracks_df.groupby(keys, dropna=False)[num].mean().reset_index()
    summary.to_csv(out / "phase6_summary.csv", index=False)

    # breaking points (constant loads, primary deadline), retained gain per track then mean
    dsp_tr = tracks_df[tracks_df.policy == "dsp_only"].set_index("track").RPA
    bp_rows = []
    const = tracks_df[(tracks_df.profile.str.startswith("const")) & (tracks_df.deadline_ms == D_PRIMARY)].copy()
    const["load"] = const.profile.str[-3:].astype(int)
    for arb in ("naive", "guard"):
        ref0 = const[(const.arbitration == arb) & (const.policy == "k1") & (const.load == 0)].set_index("track").RPA
        for p in POLICIES:
            d = const[(const.arbitration == arb) & (const.policy == p)]
            curve = []
            for L, g in d.groupby("load"):
                g = g.set_index("track")
                rg = ((g.RPA - dsp_tr.reindex(g.index)) / (ref0.reindex(g.index) - dsp_tr.reindex(g.index))).mean()
                curve.append((L, rg))
            curve.sort()
            half = next((L for L, rg in curve if rg < 0.5), None)
            brk = next((L for L, rg in curve if rg < 0.1), None)
            bp_rows.append({"arbitration": arb, "policy": p,
                            **{f"retained_gain_at_{L:03d}": rg for L, rg in curve},
                            "half_gain_load_pct": half, "breaking_point_load_pct": brk})
    pd.DataFrame(bp_rows).to_csv(out / "phase6_breaking_points.csv", index=False)

    g = bdf.groupby(["policy", "arbitration", "load_bin", "track"])[["voiced", "correct_policy", "correct_dsp", "correct_unloaded"]].sum()
    g["rg"] = (g.correct_policy - g.correct_dsp) / (g.correct_unloaded - g.correct_dsp).replace(0, np.nan)
    ramp = g.groupby(level=[0, 1, 2]).rg.mean().mul(100).rename("retained_gain_pct").reset_index()
    ramp.to_csv(out / "phase6_ramp_retained_gain.csv", index=False)

    figures(summary, float(summary[summary.policy == "dsp_only"].RPA.iloc[0]), ramp, out)

    files = ["phase6_cells.csv", "phase6_ramp_bins.csv", "phase6_tracks.csv", "phase6_summary.csv",
             "phase6_breaking_points.csv", "phase6_ramp_retained_gain.csv"]
    meta = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "script": "python_bench/phase6_governor_sim.py",
        "design": {"file": "PHASE6_DESIGN.md", "sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
                   "sha256_recorded_before_code": DESIGN_SHA_BEFORE_CODE, "recorded_at_utc": "2026-12-03T17:56:08Z"},
        "frame_budget_ms": F_MS, "inference_ms": C_MS, "hop_ms": HOP_MS,
        "deadlines_ms": [D_PRIMARY, D_SENS], "profiles": PROFILES, "policies": list(POLICIES),
        "validation": f"unloaded always-on equals Phase 5c naive and current guard exactly (max diff {worst})",
        "output_sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__},
        "status": "simulation of policy behaviour under a modelled budget; not an engine measurement",
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "phase6_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
