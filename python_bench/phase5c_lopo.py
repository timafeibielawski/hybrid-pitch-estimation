#!/usr/bin/env python3
"""Phase 5c: leave-one-performer-out confirmation of the guard redesign.

Implements results/results_phase5c_lopo/PHASE5C_PREREGISTRATION.md exactly
(its SHA-256 is recorded in the run metadata). Uses the Phase 5b deterministic
replay engine (modelled 128 ms inference 1.9018 ms) and the unmodified
thesis_recheck.hybrid_arbitration; axes are switched only through its inputs.

Outputs (results/results_phase5c_lopo/):
  phase5c_candidate_cells.csv     17 candidates (+ gated) x 15 tracks x 9 conditions
  phase5c_candidate_tracks.csv    condition-averaged track values
  phase5c_fold_selection.csv      per fold: training scores of all candidates, S1/S2 choice
  phase5c_heldout_tracks.csv      held-out track values of S1, S2, gated S1, guard, naive
  phase5c_tests.csv               confirmatory (Holm) and secondary tests
  phase5c_run_metadata.json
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
from phase5a_diagnosis import frame_scores

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "results_phase5c_lopo"
PREREG = OUT / "PHASE5C_PREREGISTRATION.md"
TIMING_MS = re_.modelled_ms()["custom_buffer_128ms"]
THRESHOLDS = (0.50, 0.55, 0.65, 0.75)
METRICS = ["RPA", "OverallAccuracy", "VoicingRecall", "VoicingFalseAlarm",
           "OctErr_1or2_oct_joint_voiced", "harmful_pct", "helpful_pct",
           "accepted_corrections", "correction_ftr_p50_ms"]
NAIVE = "naive"
DEPLOY = "guard_t0.75_leashOn_onsetsOn"


def cand_name(t, leash, onsets):
    return f"guard_t{t:.2f}_leash{'On' if leash else 'Off'}_onsets{'On' if onsets else 'Off'}"


CANDIDATES = [NAIVE] + [cand_name(t, l, o) for t in THRESHOLDS for l in (True, False) for o in (True, False)]
assert len(CANDIDATES) == 17 and DEPLOY in CANDIDATES


def performer(track):
    return track[:2]


def run_candidate(cell, name):
    if name == NAIVE:
        return cell.naive(), None
    t = float(name.split("_t")[1][:4])
    leash = "leashOn" in name
    onsets = "onsetsOn" in name
    dsp = cell.dsp_records("modelled")
    if not leash:
        dsp = [(r[0], r[1], r[2], 0.0, r[4]) for r in dsp]
    seq = cell.sf_onsets if onsets else np.asarray([], dtype=float)
    import thesis_recheck as tr
    est, corr = tr.hybrid_arbitration(dsp, cell.ai_records(128, TIMING_MS), seq,
                                      confidence_threshold=t, use_clarity_fallback=True, grace_ms=25.0)
    return est, corr


def gate(cell, est):
    """Pre-registered voicing gate: nearest SwiftF0-128 confidence < 0.5 -> unvoiced (f0 sign-flipped)."""
    a = cell.ai[128]
    ai_t, ai_c = a["frame_time"], a["confidence"]
    hi = np.clip(np.searchsorted(ai_t, cell.dsp_t), 1, len(ai_t) - 1)
    lo = hi - 1
    near = np.where(np.abs(ai_t[lo] - cell.dsp_t) <= np.abs(ai_t[hi] - cell.dsp_t), lo, hi)
    low = ai_c[near] < 0.5
    out = est.copy()
    out[low & (out > 0)] *= -1.0
    return out


def cell_metrics(cell, est, ok_dsp, corr):
    m = cell.evaluate(est)
    ok = frame_scores(cell.ref_t, cell.ref_f0, cell.dsp_t, est, cell.interval)[4]
    nv = m["ReferenceVoicedFrames"]
    return {"RPA": m["RPA"], "OverallAccuracy": m["OverallAccuracy"],
            "VoicingRecall": m["VoicingRecall"], "VoicingFalseAlarm": m["VoicingFalseAlarm"],
            "OctErr_1or2_oct_joint_voiced": m["OctErr_1or2_oct_joint_voiced"],
            "harmful_pct": 100.0 * float(np.sum(ok_dsp & ~ok)) / nv,
            "helpful_pct": 100.0 * float(np.sum(ok & ~ok_dsp)) / nv,
            "accepted_corrections": len(corr) if corr is not None else np.nan,
            "correction_ftr_p50_ms": (float(np.median([c["frame_to_result_ms"] for c in corr]))
                                      if corr else np.nan)}


def select(train: pd.DataFrame, rule: str) -> str:
    """train: index=candidate, columns RPA, harmful_pct (training-track means)."""
    pool = train.copy()
    if rule == "S2":
        pool = pool[(pool.harmful_pct <= pool.loc[DEPLOY, "harmful_pct"]) | (pool.index == DEPLOY)]
    best = pool.RPA.max()
    tied = pool[pool.RPA >= best - 1e-9]
    tied = tied[tied.harmful_pct == tied.harmful_pct.min()]
    return [c for c in CANDIDATES if c in tied.index][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output-dir", default=str(OUT))
    ap.add_argument("--tracks", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.output_dir).resolve()
    if out == re_.FROZEN.resolve():
        sys.exit("Refusing to write into the frozen benchmark folder.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tracks = args.tracks or re_.tracks()

    rows = []
    for track in tracks:
        print(f"[{time.time()-t0:5.0f}s] {track}", flush=True)
        for cond in re_.Cell.conditions(track):
            cell = re_.Cell(track, cond)
            ok_dsp = frame_scores(cell.ref_t, cell.ref_f0, cell.dsp_t, cell.dsp_f0, cell.interval)[4]
            for name in CANDIDATES:
                est, corr = run_candidate(cell, name)
                base = {"track": track, "performer": performer(track), "condition": cond}
                m = cell_metrics(cell, est, ok_dsp, corr)
                g = cell_metrics(cell, gate(cell, est), ok_dsp, corr)
                if abs(g["RPA"] - m["RPA"]) > 1e-12:
                    raise RuntimeError("voicing gate changed RPA; sign-flip convention broken")
                rows.append({**base, "candidate": name, "gated": False, **m})
                rows.append({**base, "candidate": name, "gated": True, **g})
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "phase5c_candidate_cells.csv", index=False)
    tl = cells.groupby(["candidate", "gated", "track", "performer"])[METRICS].mean().reset_index()
    tl.to_csv(out / "phase5c_candidate_tracks.csv", index=False)

    ung = tl[~tl.gated].set_index(["candidate", "track"])
    gat = tl[tl.gated].set_index(["candidate", "track"])
    sel_rows, held = [], []
    for perf in sorted(tl.performer.unique()):
        test_tracks = sorted(tl[tl.performer == perf].track.unique())
        train_tracks = sorted(set(tl.track) - set(test_tracks))
        train = (ung[ung.index.get_level_values("track").isin(train_tracks)]
                 .groupby(level="candidate")[["RPA", "harmful_pct", "OverallAccuracy"]].mean())
        s1, s2 = select(train, "S1"), select(train, "S2")
        for c in CANDIDATES:
            sel_rows.append({"heldout_performer": perf, "candidate": c,
                             "train_RPA": train.loc[c, "RPA"], "train_harmful_pct": train.loc[c, "harmful_pct"],
                             "train_OA": train.loc[c, "OverallAccuracy"],
                             "eligible_S2": bool(train.loc[c, "harmful_pct"] <= train.loc[DEPLOY, "harmful_pct"] or c == DEPLOY),
                             "selected_S1": c == s1, "selected_S2": c == s2})
        for tr_ in test_tracks:
            for label, cand, src in (("S1", s1, ung), ("S2", s2, ung), ("S1_gated", s1, gat),
                                     ("deployable_guard", DEPLOY, ung), ("naive", NAIVE, ung)):
                held.append({"heldout_performer": perf, "track": tr_, "arm": label, "candidate": cand,
                             **src.loc[(cand, tr_), METRICS].to_dict()})
    pd.DataFrame(sel_rows).to_csv(out / "phase5c_fold_selection.csv", index=False)
    hd = pd.DataFrame(held)
    hd.to_csv(out / "phase5c_heldout_tracks.csv", index=False)

    def diff(a, b, metric):
        A = hd[hd.arm == a].set_index("track")[metric]
        B = hd[hd.arm == b].set_index("track")[metric]
        return (A - B.reindex(A.index)).to_numpy(), float(A.mean()), float(B.mean())

    tests = [("C1", "S1", "deployable_guard", "RPA", "primary"),
             ("C2", "S2", "deployable_guard", "RPA", "primary"),
             ("C3a", "S2", "naive", "RPA", "primary"),
             ("C3b", "S2", "naive", "harmful_pct", "primary"),
             ("C4", "S1_gated", "S1", "OverallAccuracy", "primary"),
             ("X1", "S1", "naive", "RPA", "secondary"),
             ("X2", "S1_gated", "S1", "VoicingFalseAlarm", "secondary"),
             ("X3", "S1_gated", "S1", "VoicingRecall", "secondary"),
             ("X4", "S1", "deployable_guard", "harmful_pct", "secondary"),
             ("X5", "S2", "deployable_guard", "harmful_pct", "secondary"),
             ("X6", "S1", "naive", "harmful_pct", "secondary"),
             ("X7", "S2", "naive", "OverallAccuracy", "secondary"),
             ("X8", "S1", "deployable_guard", "OverallAccuracy", "secondary")]
    trows = []
    for tid, a, b, metric, role in tests:
        d, ma, mb = diff(a, b, metric)
        scale = 100.0 if metric in ("RPA", "OverallAccuracy", "VoicingFalseAlarm", "VoicingRecall") else 1.0
        st = p4.paired_stats(d * scale, np.random.default_rng(p4.SEED))
        trows.append({"test": tid, "role": role, "A": a, "B": b, "metric": metric,
                      "unit": "pp", "mean_A": ma * scale, "mean_B": mb * scale, **st})
    tdf = pd.DataFrame(trows)
    prim = tdf.role == "primary"
    # Holm over all 5 pre-registered primary tests. A test with no non-zero difference
    # (identical arms) enters as p = 1 so the family size stays 5, as registered.
    tdf["p_holm_primary"] = np.nan
    p_prim = [1.0 if not np.isfinite(p) else float(p) for p in tdf.loc[prim, "p_raw"]]
    tdf.loc[prim, "p_holm_primary"] = p4.holm(p_prim)
    tdf.loc[prim & tdf.p_raw.isna(), "p_holm_primary"] = np.nan
    tdf["holm_family_size"] = np.where(prim, int(prim.sum()), np.nan)
    tdf.to_csv(out / "phase5c_tests.csv", index=False)

    # Exploratory (not pre-registered): accuracy-harm Pareto frontier of the 17 rules,
    # on all 15 tracks and on each fold's training set.
    def pareto(df):
        keep = set()
        for c, r in df.iterrows():
            dom = ((df.RPA >= r.RPA) & (df.harmful_pct <= r.harmful_pct)
                   & ((df.RPA > r.RPA) | (df.harmful_pct < r.harmful_pct))).any()
            if not dom:
                keep.add(c)
        return keep
    ung_t = tl[~tl.gated]
    allm = ung_t.groupby("candidate")[["RPA", "harmful_pct", "OverallAccuracy"]].mean()
    front_all = pareto(allm)
    fold_count = {c: 0 for c in CANDIDATES}
    for perf in sorted(ung_t.performer.unique()):
        trm = ung_t[ung_t.performer != perf].groupby("candidate")[["RPA", "harmful_pct"]].mean()
        for c in pareto(trm):
            fold_count[c] += 1
    (allm.assign(pareto_all15=[c in front_all for c in allm.index],
                 pareto_folds_of_6=[fold_count[c] for c in allm.index])
         .sort_values("RPA").reset_index()
         .to_csv(out / "phase5c_exploratory_frontier.csv", index=False))

    files = ["phase5c_candidate_cells.csv", "phase5c_candidate_tracks.csv", "phase5c_fold_selection.csv",
             "phase5c_heldout_tracks.csv", "phase5c_tests.csv", "phase5c_exploratory_frontier.csv"]
    meta = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "script": "python_bench/phase5c_lopo.py",
        "preregistration": {"file": "PHASE5C_PREREGISTRATION.md",
                            "sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
                            "sha256_recorded_before_code": "456a6fb18382db3e07b5d21bc578647f6d46c5c6dfcf44d4bf6e414126a0cd16",
                            "recorded_at_utc": "2026-12-03T17:21:46Z"},
        "timing_ms": TIMING_MS, "candidates": CANDIDATES, "deployable": DEPLOY,
        "bootstrap": {"n": p4.N_BOOT, "seed": p4.SEED},
        "output_sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_s": round(time.time() - t0, 1),
    }
    if meta["preregistration"]["sha256"] != meta["preregistration"]["sha256_recorded_before_code"]:
        print("WARNING: pre-registration file changed since it was frozen")
    (out / "phase5c_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
