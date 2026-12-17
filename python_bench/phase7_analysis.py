"""Phase 7 analysis of the Rust/Godot engine runs (PHASE7_DESIGN.md + Amendment 1).

Reads results/results_phase7_engine/runs/<run_id>/ and writes to results/results_phase7_engine/:
  phase7_run_metrics.csv       one row per run (and per ramp decile): frame time, queue, delivery, RG
  phase7_summary.csv           median / min / max over repeats
  phase7_ramp_deciles.csv      ramp per load decile, governor on vs off
  phase7_constant.csv          constant-load block, incl. engine breaking points
  phase7_consistency.csv       engine vs frozen Python outputs (functional check)
  phase7_latency.csv           latency components of delivered results
  phase7_fig_ramp.png, phase7_fig_constant.png
  phase7_analysis_metadata.json

Usage: .venv/Scripts/python.exe phase7_analysis.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import replay_engine as re_
from phase5a_diagnosis import frame_scores

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "results_phase7_engine"
RUNS = OUT / "runs"
W = OUT  # where outputs are written; --runs-dir/--out-subdir redirect both (replication series)
TRACK, COND = "03_SS2-88-F_solo", "Clean"
SR, HOP = 44_100.0, 384
F_MS = 1000.0 / 30.0
MISS_MS = F_MS + 1.0
D_S = 0.100
DEFS = {"a_drain_100": ("t_drain", D_S), "b_done_100": ("t_done", D_S), "c_drain_133": ("t_drain", D_S + F_MS / 1000)}
PRIMARY = "b_done_100"
N_BINS = 10


def parse(rid):
    m = re.match(r"(ref|ramp|const)_(?:(\d{3})_)?(on|off)_r(\d)", rid)
    mode, load, gov, rep = m.group(1), m.group(2), m.group(3), int(m.group(4))
    return mode, (int(load) / 100 if load else np.nan), gov, rep


class Ref:
    """Looped reference contour of the Phase 7 clip, scored with mir_eval semantics."""

    def __init__(self):
        self.cell = re_.Cell(TRACK, COND)
        self.clip_s = 1924048 / SR
        self.cache = {}

    def looped(self, t_end):
        n = int(np.ceil(t_end / self.clip_s)) + 1
        rt = np.concatenate([self.cell.ref_t + p * self.clip_s for p in range(n)])
        rf = np.concatenate([self.cell.ref_f0 for _ in range(n)])
        return rt, rf


def load_run(d: Path):
    f = pd.read_csv(d / "frames.csv")
    dsp = pd.read_csv(d / "hops_dsp.csv")
    ai = pd.read_csv(d / "hops_ai.csv")
    meta = json.loads((d / "run.json").read_text())
    return f, dsp, ai, meta


def estimate(dsp, ai, definition):
    """DSP contour with naive switching from results that meet the deadline definition."""
    est_t = dsp.frame_time.to_numpy()
    est_f = dsp.f0.to_numpy().astype(float).copy()
    if definition is not None:
        col, D = DEFS[definition]
        r = ai[(ai.state == 3)]
        ok = (r[col] - r.frame_time <= D + 1e-12) & (r.conf >= 0.5) & (r.f0 > 0)
        r = r[ok]
        idx = np.searchsorted(est_t, r.frame_time.to_numpy())
        idx = np.clip(idx, 1, len(est_t) - 1)
        left = est_t[idx - 1]
        idx = np.where(np.abs(r.frame_time.to_numpy() - left) <= np.abs(est_t[idx] - r.frame_time.to_numpy()), idx - 1, idx)
        # results arrive in sequence order; later results overwrite earlier ones on the same frame
        est_f[idx] = r.f0.to_numpy()
    return est_t, est_f


def correctness(ref: Ref, est_t, est_f, t_end):
    rt, rf = ref.looped(t_end)
    interval = (ref.cell.interval[0], t_end - 0.2)
    rtt, _, rv, _, ok, _, _ = frame_scores(rt, rf, est_t, est_f, interval)
    return rtt, rv, ok


def frame_stats(f, sel):
    d = f.loc[sel, "delta_ms"].dropna()
    return {"frames": int(len(d)), "delta_p50": d.median(), "delta_p95": d.quantile(0.95),
            "delta_p99": d.quantile(0.99), "delta_max": d.max(), "miss_rate": float((d > MISS_MS).mean()),
            "busy_p50": f.loc[sel, "busy_ms"].median(), "max_queue": int(f.loc[sel, "outstanding"].max()),
            "skipped": int(f.loc[sel, "skipped"].sum()), "sent": int(f.loc[sel, "sent"].sum()),
            "stale_online": int(f.loc[sel, "stale"].sum()), "dsp_max_us": f.loc[sel, "dsp_max_us"].max()}


def delivery_stats(ai, lo, hi):
    r = ai[(ai.frame_time >= lo) & (ai.frame_time < hi)]
    dur = hi - lo
    ret = r[r.state == 3]
    out = {"requests_per_s": float((r.state >= 2).sum()) / dur, "returned_per_s": len(ret) / dur,
           "infer_p50_ms": ret.infer_ms.median() if len(ret) else np.nan,
           "infer_p95_ms": ret.infer_ms.quantile(0.95) if len(ret) else np.nan}
    for k, (col, D) in DEFS.items():
        good = (ret[col] - ret.frame_time <= D + 1e-12).sum()
        out[f"delivered_per_s_{k}"] = good / dur
        out[f"stale_share_{k}"] = float(1 - good / len(ret)) if len(ret) else np.nan
    return out


def main():
    import argparse
    global RUNS, W
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-subdir", default="")
    a = ap.parse_args()
    RUNS = OUT / a.runs_dir
    W = OUT / a.out_subdir if a.out_subdir else OUT
    W.mkdir(parents=True, exist_ok=True)
    t_start = datetime.now(timezone.utc)
    ref = Ref()
    run_dirs = sorted(d for d in RUNS.iterdir() if (d / "run.json").exists())
    data = {d.name: load_run(d) for d in run_dirs}

    # ---------------- per-run correctness under each deadline definition
    corr = {}
    for rid, (f, dsp, ai, meta) in data.items():
        t_end = float(meta["duration_s"])
        rtt, rv, ok_dsp = correctness(ref, *estimate(dsp, ai, None), t_end)
        corr[rid] = {"ref_t": rtt, "voiced": rv, "dsp": ok_dsp}
        for k in DEFS:
            corr[rid][k] = correctness(ref, *estimate(dsp, ai, k), t_end)[2]

    refs = [r for r in data if r.startswith("ref_")]

    def unloaded_gain_mask(n):
        """Mean correct count of the reference runs (primary definition) on the first n ref frames."""
        return np.mean([corr[r][PRIMARY][:n].astype(float) for r in refs], axis=0)

    def rg(rid, k, sel):
        c = corr[rid]
        n = len(c["ref_t"])
        u = unloaded_gain_mask(n)
        v = sel & c["voiced"]
        dsp_c, run_c, ref_c = c["dsp"][v].sum(), c[k][v].sum(), u[v].sum()
        denom = ref_c - dsp_c
        return {"voiced": int(v.sum()), "rpa_dsp": dsp_c / v.sum(), f"rpa_{k}": run_c / v.sum(),
                f"rpa_ref_{PRIMARY}": ref_c / v.sum(), f"rg_{k}": (run_c - dsp_c) / denom if denom > 0 else np.nan}

    # ---------------- per-run metrics
    rows, dec_rows = [], []
    for rid, (f, dsp, ai, meta) in data.items():
        mode, load, gov, rep = parse(rid)
        base = {"run_id": rid, "mode": mode, "load": load, "governor": gov, "repeat": rep,
                "audio_overruns": meta["audio_overruns"], "audio_late_blocks": meta["audio_late_blocks"],
                "audio_max_block_us": meta["audio_max_block_us"], "ring_full": meta["dsp_ring_full"] + meta["ai_ring_full"] + meta["req_ring_full"],
                "cpu_s_per_s": meta["process_cpu_s"] / meta["duration_s"], "peak_ws_mb": meta["peak_working_set_mb"]}
        lo, hi = (1.0, meta["duration_s"]) if mode == "ref" else (5.0, meta["duration_s"])
        c = corr[rid]
        sel_t = (c["ref_t"] >= lo) & (c["ref_t"] < hi)
        row = {**base, "window": f"{lo:g}-{hi:g}s", **frame_stats(f, (f.t >= lo) & (f.t < hi)), **delivery_stats(ai, lo, hi)}
        for k in DEFS:
            row.update(rg(rid, k, sel_t))
        rows.append(row)
        if mode == "ramp":
            for b in range(N_BINS):
                blo, bhi = 5.0 + 6.0 * b, 5.0 + 6.0 * (b + 1)
                sel_b = (c["ref_t"] >= blo) & (c["ref_t"] < bhi)
                drow = {**base, "decile": b, "load_lo": b / 10, "load_hi": (b + 1) / 10,
                        **frame_stats(f, (f.t >= blo) & (f.t < bhi)), **delivery_stats(ai, blo, bhi)}
                for k in DEFS:
                    drow.update(rg(rid, k, sel_b))
                dec_rows.append(drow)
    runs = pd.DataFrame(rows).sort_values(["mode", "load", "governor", "repeat"])
    dec = pd.DataFrame(dec_rows).sort_values(["governor", "decile", "repeat"])
    runs.to_csv(W / "phase7_run_metrics.csv", index=False)
    dec.to_csv(W / "phase7_ramp_deciles.csv", index=False)

    num = [c for c in runs.columns if c not in ("run_id", "mode", "governor", "window", "load", "repeat")]

    def agg(df, keys):
        g = df.groupby(keys, dropna=False)[num]
        med, lo_, hi_ = g.median(), g.min(), g.max()
        out = med.add_suffix("_median").join(lo_.add_suffix("_min")).join(hi_.add_suffix("_max"))
        out["repeats"] = g.size()
        return out.reset_index()

    summary = agg(runs, ["mode", "load", "governor"])
    summary.to_csv(W / "phase7_summary.csv", index=False)
    dsum = agg(dec.rename(columns={}), ["governor", "decile"]) if len(dec) else pd.DataFrame()
    if len(dsum):
        dsum.to_csv(W / "phase7_ramp_deciles_summary.csv", index=False)

    # ---------------- constant block + breaking points
    const = summary[summary["mode"] == "const"].copy()
    bp = []
    for gov, g in const.groupby("governor"):
        g = g.sort_values("load")
        below10 = g[g[f"rg_{PRIMARY}_median"] < 0.10]
        below50 = g[g[f"rg_{PRIMARY}_median"] < 0.50]
        bp.append({"governor": gov, "breaking_point_load": below10.load.min() if len(below10) else np.nan,
                   "half_gain_load": below50.load.min() if len(below50) else np.nan})
    const.to_csv(W / "phase7_constant.csv", index=False)
    pd.DataFrame(bp).to_csv(W / "phase7_breaking_points.csv", index=False)

    # ---------------- latency components (delivered under the primary definition)
    lat = []
    for rid, (f, dsp, ai, meta) in data.items():
        mode, load, gov, rep = parse(rid)
        r = ai[(ai.state == 3) & (ai.frame_time >= (1.0 if mode == "ref" else 5.0))]
        be = r.frame_time + 0.064
        comps = {"buffer_end_to_send": r.t_send - be, "send_to_start": r.t_start - r.t_send,
                 "inference": r.t_done - r.t_start, "done_to_drain": r.t_drain - r.t_done,
                 "frame_to_done": r.t_done - r.frame_time, "frame_to_drain": r.t_drain - r.frame_time}
        for k, v in comps.items():
            v = v.to_numpy() * 1000
            lat.append({"run_id": rid, "mode": mode, "load": load, "governor": gov, "repeat": rep, "component": k,
                        "n": len(v), "p50_ms": np.median(v) if len(v) else np.nan,
                        "p95_ms": np.percentile(v, 95) if len(v) else np.nan, "max_ms": v.max() if len(v) else np.nan})
    pd.DataFrame(lat).to_csv(W / "phase7_latency.csv", index=False)

    # ---------------- consistency vs the frozen Python outputs (reference runs, first pass)
    cell = ref.cell
    cons = []
    for rid in refs:
        f, dsp, ai, meta = data[rid]
        d = dsp[dsp.i < len(cell.dsp_f0)]
        py = np.abs(cell.dsp_f0[d.i.to_numpy()])  # frozen sign-flips are voicing marks; RPA pitch is |f0|
        en = d.f0.to_numpy()
        both = (py > 0) & (en > 0)
        cents = np.full(len(d), np.inf)
        cents[both] = np.abs(1200 * np.log2(en[both] / py[both]))
        agree = ((py == 0) & (en == 0)) | (cents <= 1.0)
        a = ai[(ai.state == 3) & (ai.j < len(cell.ai[128]["f0"]))]
        pf = cell.ai[128]["f0"][a.j.to_numpy()]
        pc = cell.ai[128]["confidence"][a.j.to_numpy()]
        ft_ok = np.allclose(cell.ai[128]["frame_time"][a.j.to_numpy()], a.frame_time.to_numpy(), atol=1e-6)
        ef = a.f0.to_numpy()
        both2 = (pf > 0) & (ef > 0)
        c2 = np.full(len(a), np.inf)
        c2[both2] = np.abs(1200 * np.log2(ef[both2] / pf[both2]))
        agree2 = ((pf <= 0) & (ef <= 0)) | (c2 <= 1.0)
        dsp_ft_ok = np.allclose(cell.dsp_t[d.i.to_numpy()], d.frame_time.to_numpy(), atol=1e-6)
        cons.append({"run_id": rid, "dsp_frames": len(d), "dsp_timestamps_match": bool(dsp_ft_ok),
                     "dsp_agree_1cent": float(agree.mean()),
                     "dsp_voicing_agree": float(((py > 0) == (en > 0)).mean()),
                     "dsp_disagree_frames": int((~agree).sum()),
                     "ai_results": len(a), "ai_timestamps_match": bool(ft_ok),
                     "ai_agree_1cent": float(agree2.mean()),
                     "ai_conf_max_abs_diff": float(np.max(np.abs(a.conf.to_numpy() - pc))) if len(a) else np.nan,
                     "ai_voiced_decision_agree": float(((a.conf.to_numpy() >= 0.5) == (pc >= 0.5)).mean()) if len(a) else np.nan})
    cons = pd.DataFrame(cons)
    cons["pass_99pct"] = (cons.dsp_agree_1cent >= 0.99) & (cons.ai_agree_1cent >= 0.99)
    cons.to_csv(W / "phase7_consistency.csv", index=False)

    figures(dsum, summary, data)

    outs = ["phase7_run_metrics.csv", "phase7_summary.csv", "phase7_ramp_deciles.csv", "phase7_ramp_deciles_summary.csv",
            "phase7_constant.csv", "phase7_breaking_points.csv", "phase7_latency.csv", "phase7_consistency.csv"]
    meta = {"generated": t_start.isoformat(), "script": "python_bench/phase7_analysis.py",
            "design_sha256": hashlib.sha256((OUT / "PHASE7_DESIGN.md").read_bytes()).hexdigest(),
            "runs": len(data), "runs_dir": str(RUNS.name), "primary_deadline_definition": PRIMARY, "deadline_definitions": {k: [c, d] for k, (c, d) in DEFS.items()},
            "frame_miss_threshold_ms": MISS_MS, "python": platform.python_version(),
            "output_sha256": {o: hashlib.sha256((W / o).read_bytes()).hexdigest() for o in outs if (W / o).exists()}}
    (W / "phase7_analysis_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(cons.to_string())
    print(pd.read_csv(W / "phase7_breaking_points.csv").to_string())


def figures(dsum, summary, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"off": "#534AB7", "on": "#0F6E56"}
    lab = {"off": "Governor off (always-on)", "on": "Governor on"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for gov in ("off", "on"):
        d = dsum[dsum.governor == gov].sort_values("decile")
        x = (d.decile + 0.5) * 10
        ax = axes[0]
        cov = lambda q: 100 * d[f"delivered_per_s_{PRIMARY}_{q}"] / (SR / HOP)
        ax.plot(x, cov("median"), marker="o", ms=3.5, color=col[gov], label=lab[gov])
        ax.fill_between(x, cov("min"), cov("max"), color=col[gov], alpha=0.15, lw=0)
        axes[1].plot(x, d["max_queue_median"], marker="o", ms=3.5, color=col[gov], label=lab[gov])
        axes[2].plot(x, d["delta_p99_median"], marker="o", ms=3.5, color=col[gov], label=lab[gov])
    axes[0].set_ylabel("Hops with a fresh neural result (%)")
    axes[0].set_title("Ramp: neural service (result within 100 ms)", fontsize=10, loc="left")
    axes[0].set_ylim(0, 100)
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 2, 5, 10, 100, 1000], ["1", "2", "5", "10", "100", "1000"])
    axes[1].set_ylim(1, 2000)
    axes[1].set_ylabel("Max inference queue depth")
    axes[1].set_title("Ramp: queue depth", fontsize=10, loc="left")
    axes[2].axhline(F_MS, color="#888888", ls="--", lw=1)
    axes[2].set_ylabel("P99 frame time (ms)")
    axes[2].set_title("Ramp: P99 frame time (dashed = 33.3 ms)", fontsize=10, loc="left")
    for ax in axes:
        ax.set_xlabel("Synthetic main-thread load (ramp decile midpoint, %)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(W / "phase7_fig_ramp.png", dpi=150); plt.close(fig)

    c = summary[summary["mode"] == "const"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for gov in ("off", "on"):
        d = c[c.governor == gov].sort_values("load")
        x = d.load * 100
        cov = lambda q: 100 * d[f"delivered_per_s_{PRIMARY}_{q}"] / (SR / HOP)
        axes[0].plot(x, cov("median"), marker="o", ms=4, color=col[gov], label=lab[gov])
        axes[0].fill_between(x, cov("min"), cov("max"), color=col[gov], alpha=0.15, lw=0)
        axes[1].plot(x, 100 * d[f"stale_share_{PRIMARY}_median"], marker="o", ms=4, color=col[gov], label=lab[gov])
    axes[0].set_ylabel("Hops with a fresh neural result (%)")
    axes[0].set_title("Constant load: neural service (result within 100 ms)", fontsize=10, loc="left")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("Completed results that missed the deadline (%)")
    axes[1].set_title("Constant load: wasted inference", fontsize=10, loc="left")
    for ax in axes:
        ax.set_xlabel("Constant synthetic main-thread load (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(W / "phase7_fig_constant.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
