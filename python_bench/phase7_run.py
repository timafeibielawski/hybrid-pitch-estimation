"""Phase 7 run orchestration: launches the headless Godot engine for every run in
PHASE7_DESIGN.md §3 (+ Amendment 1), interleaved by repeat. Raw logs go to
results/results_phase7_engine/runs/<run_id>/. Existing complete runs are skipped, so
an interrupted series can be resumed.

Usage: .venv/Scripts/python.exe phase7_run.py [--repeats 3] [--godot PATH] [--timer-fix on] [--runs-dir NAME]

--timer-fix on opts the engine out of Windows power throttling (timer resolution honoured even
without a visible window); added in the full recheck after 7 primary runs showed 15.6 ms sleep
granularity. The replication series uses --timer-fix on --runs-dir runs_v2_timerfix.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GODOT_PROJECT = HERE.parent / "godot"
OUT = HERE / "results" / "results_phase7_engine" / "runs"
DEFAULT_GODOT = Path(os.environ.get("GODOT_EXE", "Godot_v4.4-stable_win64_console.exe"))  # Godot 4.4 console binary
CONST_LOADS = (0.0, 0.50, 0.75, 0.80, 0.85, 0.90, 0.95)


def plan(repeats: int):
    runs = []
    for r in range(1, repeats + 1):
        block = [("ref", 0.0, "off", 65)]
        block += [("ramp", 0.0, g, 65) for g in ("off", "on")]
        block += [("const", L, g, 20) for L in CONST_LOADS for g in ("off", "on")]
        for mode, load, gov, dur in block:
            rid = f"{mode}_{int(round(load * 100)):03d}_{gov}_r{r}" if mode == "const" else f"{mode}_{gov}_r{r}"
            runs.append((rid, mode, load, gov, dur))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--godot", default=str(DEFAULT_GODOT))
    ap.add_argument("--timer-fix", choices=("on", "off"), default="off")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()
    out_root = OUT.parent / args.runs_dir
    out_root.mkdir(parents=True, exist_ok=True)
    runs = plan(args.repeats)
    t_all = time.time()
    for n, (rid, mode, load, gov, dur) in enumerate(runs, 1):
        d = out_root / rid
        if (d / "run.json").exists():
            continue
        cmd = [args.godot, "--headless", "--path", str(GODOT_PROJECT), "res://phase7.tscn", "--",
               "--mode", mode, "--load", str(load), "--gov", gov, "--dur", str(dur),
               "--out", str(d), "--run-id", rid, "--main-core", "4", "--audio-core", "8",
               "--timer-fix", args.timer_fix]
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=dur + 120)
        ok = (d / "run.json").exists()
        print(f"[{n}/{len(runs)}] {rid}: {'ok' if ok else 'FAILED'} in {time.time() - t:.0f}s", flush=True)
        if not ok:
            print(p.stdout[-2000:], p.stderr[-2000:])
    plan_name = "phase7_run_plan.json" if args.runs_dir == "runs" else f"phase7_run_plan_{args.runs_dir}.json"
    (OUT.parent / plan_name).write_text(json.dumps(
        {"runs": [r[0] for r in runs], "order": "interleaved by repeat", "timer_fix": args.timer_fix,
         "godot": args.godot, "total_s": round(time.time() - t_all, 1)}, indent=2), encoding="utf-8")
    print(f"all runs done in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
