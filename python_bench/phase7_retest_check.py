"""Phase 7 retest (full recheck, 2026-12-03): the 7 run configurations affected by the
frame-pacing disturbance were rerun once into results/results_phase7_engine/runs_retest/.
This is a sensitivity check only; the primary 51 runs are unchanged and remain the reported result.

Compares each retest run with the unaffected primary repeats of the same configuration, and
checks that the retest reference run reproduces the primary reference outputs bit for bit.
Writes phase7_retest_check.csv.

Usage: .venv/Scripts/python.exe phase7_retest_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import phase7_analysis as pa

OUT = pa.OUT
RT = OUT / "runs_retest"
H = pa.SR / pa.HOP


def metrics(d: Path, mode: str):
    f, dsp, ai, meta = pa.load_run(d)
    lo, hi = (1.0, meta["duration_s"]) if mode == "ref" else (5.0, meta["duration_s"])
    fs = pa.frame_stats(f, (f.t >= lo) & (f.t < hi))
    ds = pa.delivery_stats(ai, lo, hi)
    return {"miss_rate": fs["miss_rate"], "delta_p99": fs["delta_p99"], "max_queue": fs["max_queue"],
            "fresh_pct": 100 * ds[f"delivered_per_s_{pa.PRIMARY}"] / H,
            "audio_overruns": meta["audio_overruns"], "infer_p50_ms": ds["infer_p50_ms"]}


def main():
    prim = pd.read_csv(OUT / "phase7_run_metrics.csv")
    rows = []
    for d in sorted(RT.iterdir()):
        cfg = d.name.removesuffix("_rt")
        mode = cfg.split("_")[0]
        m = metrics(d, mode)
        base = prim[prim.run_id.str.startswith(cfg + "_r")]
        clean = base[base.miss_rate <= 0.10]
        rows.append({"config": cfg, **{f"retest_{k}": v for k, v in m.items()},
                     "primary_clean_n": len(clean),
                     "primary_clean_fresh_pct": list((100 * clean[f"delivered_per_s_{pa.PRIMARY}"] / H).round(1)),
                     "primary_clean_max_queue": list(clean.max_queue),
                     "primary_clean_miss_rate": list(clean.miss_rate.round(3))})
    out = pd.DataFrame(rows)
    # bit-identity of the reference outputs (deterministic part of the engine)
    a = pd.read_csv(OUT / "runs" / "ref_off_r1" / "hops_dsp.csv")
    b = pd.read_csv(RT / "ref_off_rt" / "hops_dsp.csv")
    n = min(len(a), len(b))
    dsp_same = bool(np.array_equal(a.f0[:n], b.f0[:n]) and np.array_equal(a.clarity[:n], b.clarity[:n]))
    a = pd.read_csv(OUT / "runs" / "ref_off_r1" / "hops_ai.csv").set_index("j")
    b = pd.read_csv(RT / "ref_off_rt" / "hops_ai.csv").set_index("j")
    j = a.index.intersection(b.index)
    j = j[(a.loc[j, "state"] == 3) & (b.loc[j, "state"] == 3)]
    ai_same = bool(np.array_equal(a.loc[j, "f0"], b.loc[j, "f0"]) and np.array_equal(a.loc[j, "conf"], b.loc[j, "conf"]))
    out["ref_dsp_bit_identical"] = dsp_same
    out["ref_ai_bit_identical"] = ai_same
    out.to_csv(OUT / "phase7_retest_check.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())
    print(f"reference outputs bit-identical: DSP {dsp_same} ({n} frames), SwiftF0 {ai_same} ({len(j)} results)")


if __name__ == "__main__":
    main()
