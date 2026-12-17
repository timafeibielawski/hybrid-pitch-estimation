"""Independent cross-check of phase7_analysis.py from the raw engine logs (no shared helpers
except the frozen reference contour): queue depth from timestamps, RPA with mir_eval.melody.evaluate,
timestamp ordering, DSP coverage, and the analytic always-on saturation load."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, mir_eval
import replay_engine as re_

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "results_phase7_engine"
cell = re_.Cell("03_SS2-88-F_solo", "Clean")
clip_s = 1924048 / 44100
RUNS_DIR = sys.argv[1] if len(sys.argv) > 1 else "runs"          # e.g. runs_v2_timerfix
MET_DIR = OUT / sys.argv[2] if len(sys.argv) > 2 else OUT          # e.g. v2_timerfix
runs = pd.read_csv(MET_DIR / "phase7_run_metrics.csv").set_index("run_id")
bad = 0
for rid in sorted(p.name for p in (OUT / RUNS_DIR).iterdir()):
    d = OUT / RUNS_DIR / rid
    meta = json.loads((d / "run.json").read_text())
    dsp, ai, fr = pd.read_csv(d / "hops_dsp.csv"), pd.read_csv(d / "hops_ai.csv"), pd.read_csv(d / "frames.csv")
    T = meta["duration_s"]; lo = 1.0 if rid.startswith("ref") else 5.0
    # 1. timestamp ordering of returned results
    r = ai[ai.state == 3]
    order_ok = bool(((r.t_send <= r.t_start + 1e-6) & (r.t_start <= r.t_done) & (r.t_done <= r.t_drain + 1e-6)).all())
    # 2. DSP coverage: every hop up to the end of the run produced a DSP result, in order
    cov = bool(dsp.i.iloc[0] == 0 and (np.diff(dsp.i) == 1).all() and dsp.frame_time.iloc[-1] >= T - 0.05)
    # 3. queue depth from timestamps, sampled at every send
    s = ai[ai.state >= 2]
    done = np.sort(np.where(s.state == 3, s.t_done, np.inf))
    sends = np.sort(s.t_send.to_numpy())
    sel = sends >= lo
    depth = (np.arange(len(sends)) + 1) - np.searchsorted(done, sends, side="right")
    q_ts = int(depth[sel].max()) if sel.any() else 0
    # 4. RPA, Phase-6-equivalent deadline, via mir_eval.melody.evaluate on the measured window
    est_t = dsp.frame_time.to_numpy(); est_f = dsp.f0.to_numpy().astype(float).copy()
    g = r[(r.t_done - r.frame_time <= 0.1 + 1e-12) & (r.conf >= 0.5) & (r.f0 > 0)]
    for ft, f0 in zip(g.frame_time, g.f0):
        est_f[int(np.argmin(np.abs(est_t - ft)))] = f0
    n = int(np.ceil(T / clip_s)) + 1
    rt = np.concatenate([cell.ref_t + p * clip_s for p in range(n)]); rf = np.tile(cell.ref_f0, n)
    m = (rt >= lo) & (rt < min(T, T - 0.2)) & (rt >= cell.interval[0])
    rpa = mir_eval.melody.evaluate(rt[m], rf[m], est_t, est_f)["Raw Pitch Accuracy"]
    row = runs.loc[rid]
    # frame telemetry samples once per frame, after issuing; timestamps also see the peak inside a
    # frame's burst of up to 4 request opportunities, so they may exceed it by at most 4
    q_ok = row.max_queue <= q_ts <= row.max_queue + 4
    rpa_ok = abs(rpa - row.rpa_b_done_100) < 0.003
    flag = order_ok and cov and q_ok and rpa_ok
    bad += not flag
    if not flag or rid.endswith("r1"):
        print(f"{rid:18s} order={order_ok} dsp_cov={cov} q_ts={q_ts} q_frames={int(row.max_queue)} rpa_mireval={rpa:.4f} rpa_analysis={row.rpa_b_done_100:.4f} {'OK' if flag else 'MISMATCH'}")
c = runs[runs["mode"] == "ref"].infer_p50_ms.median()
print(f"engine c (median of ref-run medians) = {c:.3f} ms -> always-on saturation L* = {100*(1 - (44100/384/30)*c/(1000/30)):.1f}%")
print("mismatches:", bad)
