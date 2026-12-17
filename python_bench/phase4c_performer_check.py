"""Phase 4c (exploratory): do the primary comparisons hold at the level of the performer?

The 15 recordings come from six performers (two or three each). Phase 4 treats recordings as independent.
This check repeats the six primary comparisons of Phase 4 with the performer as the unit:
  - per-performer mean of the condition-averaged paired differences (A - B), and how many performers
    point in the direction of the recording-level result;
  - a cluster bootstrap of the recording-level median difference that resamples performers
    (with all their recordings) instead of recordings;
  - an exact two-sided sign test over the six performer means.

Reads only the frozen results/results_recheck_guitarset_full15/ALL_TRACKS_summary.csv and writes to
results/results_phase4c_performer_check/. It never modifies the frozen inputs.

Usage:
    .venv\\Scripts\\python.exe phase4c_performer_check.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from phase4_statistics import COMPARISONS, N_BOOT, SEED

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "results" / "results_recheck_guitarset_full15" / "ALL_TRACKS_summary.csv"
OUT = HERE / "results" / "results_phase4c_performer_check"


def main() -> None:
    df = pd.read_csv(FROZEN)
    df["performer"] = df.track.str[:2]
    rng = np.random.default_rng(SEED)
    rows, per_perf = [], []
    for comp in COMPARISONS:
        for metric in comp["primary"]:
            a = df[df.method == comp["A"]].groupby("track")[metric].mean()
            b = df[df.method == comp["B"]].groupby("track")[metric].mean()
            d = (a - b).dropna() * 100  # percentage points, condition-averaged, per recording
            perf = d.groupby(d.index.str[:2])
            pmeans = perf.mean()
            groups = [g.to_numpy() for _, g in perf]
            meds = np.empty(N_BOOT)
            for i in range(N_BOOT):
                pick = rng.integers(0, len(groups), size=len(groups))
                meds[i] = np.median(np.concatenate([groups[j] for j in pick]))
            lo, hi = np.percentile(meds, [2.5, 97.5])
            pos, neg = int((pmeans > 0).sum()), int((pmeans < 0).sum())
            sign_p = float(stats.binomtest(max(pos, neg), pos + neg, 0.5).pvalue) if pos + neg else float("nan")
            rows.append({"comparison_id": comp["id"], "metric": metric, "method_A": comp["A"], "method_B": comp["B"],
                         "n_recordings": len(d), "n_performers": len(groups),
                         "recording_median_diff_pp": round(float(np.median(d)), 3),
                         "cluster_boot_ci_low_pp": round(float(lo), 3), "cluster_boot_ci_high_pp": round(float(hi), 3),
                         "performers_A_better": pos, "performers_B_better": neg,
                         "sign_test_p_two_sided": round(sign_p, 4),
                         "performer_mean_min_pp": round(float(pmeans.min()), 3),
                         "performer_mean_max_pp": round(float(pmeans.max()), 3)})
            for p, v in pmeans.items():
                per_perf.append({"comparison_id": comp["id"], "metric": metric, "performer": p,
                                 "n_recordings": int(perf.size()[p]), "mean_diff_pp": round(float(v), 3)})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "phase4c_performer_summary.csv", index=False)
    pd.DataFrame(per_perf).to_csv(OUT / "phase4c_performer_means.csv", index=False)
    (OUT / "phase4c_manifest.json").write_text(json.dumps({
        "input": str(FROZEN.relative_to(HERE)), "seed": SEED, "n_boot": N_BOOT,
        "unit": "performer (first two characters of the GuitarSet track id)",
        "status": "exploratory; not part of the pre-specified analysis"}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).drop(columns=["method_A", "method_B"]).to_string(index=False))


if __name__ == "__main__":
    main()
