#!/usr/bin/env python3
"""Phase 5a: failure diagnosis of the guarded hybrid vs naive switching.

Read-only with respect to the frozen benchmark. It replays arbitration from the
frozen per-frame CSVs (MPM-1024 DSP frames and the custom 128 ms SwiftF0 frames,
including their measured availability times), so no neural inference is rerun.
Audio is reloaded only to rebuild the condition signals for the spectral-flux
onset detector and the reference contour, both of which are deterministic.

Every replayed variant that also exists in the frozen summary must reproduce it
exactly; the script stops otherwise. Ablations and the voicing-gate counterfactual
are DIAGNOSTIC on all 15 tracks and must not be presented as confirmation; the
confirmatory guard test is Phase 5c (leave-one-performer-out).

Outputs (default results/results_phase5a_diagnosis/):
  phase5a_validation.csv        replay vs frozen metrics for every reproduced method
  phase5a_variant_metrics.csv   per track x condition metrics for all variants
  phase5a_ablation_summary.csv  per-variant track-level paired summary
  phase5a_attribution.csv       per track x condition loss/gain frames by guard reason
  phase5a_strata.csv            loss/gain frames by stratum (onset distance, F0, DSP state, ...)
  phase5a_ai_confidence_bands.csv  AI vs DSP accuracy by SwiftF0 confidence band
  phase5a_voicing_gate.csv      counterfactual voicing-gate exposure per track x condition
  phase5a_correction_latency.csv  per accepted correction timestamps (deployable guard)
  phase5a_note_latency.csv      onset-to-first-correction per annotated onset, guard vs naive
  phase5a_run_metadata.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import mir_eval

import thesis_recheck as tr

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "results" / "results_recheck_guitarset_full15"
DEFAULT_OUT = HERE / "results" / "results_phase5a_diagnosis"
DATA_HOME = HERE.parent / "data" / "guitarset"
MANIFEST = HERE / "phase2_guitarset_selection_audit.csv"

DEPLOYABLE = "Guard_spectral_flux_onsets_c0.75_fallback1"
NAIVE = "Naive_switch_conf_ge_0.5"
METRICS = ["RPA", "RCA", "VoicingRecall", "VoicingFalseAlarm", "OverallAccuracy",
           "GPE20_joint_voiced", "OctErr_1or2_oct_joint_voiced"]
STYLES = ("BN", "Funk", "Jazz", "Rock", "SS")


# ---------------------------------------------------------------------------
# Instrumented arbitration. With default arguments it must equal
# tr.hybrid_arbitration exactly (checked for every track x condition x variant).
# ---------------------------------------------------------------------------
def arbitrate(dsp_records, ai_records, onset_times, confidence_threshold=0.65,
              use_clarity_fallback=True, grace_ms=25.0, *, use_leash=True,
              use_stale=True, use_grace=True, min_streak=2, use_gap=True,
              leash_multiples=(2.0, 0.5, 0.25)):
    dsp_t = np.asarray([r[0] for r in dsp_records])
    dsp_f = np.asarray([r[2] for r in dsp_records])
    dsp_clarity = np.asarray([r[3] for r in dsp_records])
    out = dsp_f.copy()
    last_ai_frame_time = None
    last_onset_for_streak = None
    streak = 0
    decisions = []
    onset_times = np.asarray(sorted(float(x) for x in onset_times), dtype=float)
    for ai in ai_records:
        ft, at = ai["frame_time"], ai["available_time"]
        idx = tr.nearest_index(dsp_t, ft)
        onset_idx = int(np.searchsorted(onset_times, ft, side="right") - 1)
        this_onset = float(onset_times[onset_idx]) if onset_idx >= 0 else None
        nxt = onset_idx + 1
        stale = use_stale and nxt < len(onset_times) and onset_times[nxt] <= at
        in_grace = use_grace and this_onset is not None and (ft - this_onset) * 1000.0 < grace_ms
        distinct = last_ai_frame_time is None or ft > last_ai_frame_time + 1e-6
        gap_ok = (not use_gap) or last_ai_frame_time is None or (ft - last_ai_frame_time) <= 0.032
        same_note = this_onset == last_onset_for_streak
        low_conf = ai["confidence"] <= confidence_threshold
        if in_grace or stale or ai["f0"] <= 0 or low_conf or not gap_ok:
            streak = 0
        elif distinct:
            streak = streak + 1 if same_note else 1
        last_ai_frame_time = ft
        last_onset_for_streak = this_onset

        if ai["f0"] <= 0:
            reason = "ai_unvoiced"
        elif stale:
            reason = "stale"
        elif in_grace:
            reason = "grace"
        elif low_conf:
            reason = "low_conf"
        elif not gap_ok:
            reason = "gap"
        elif streak < min_streak:
            reason = "streak"
        else:
            reason = None
        accepted = False
        octave_match = clarity_fb = False
        if reason is None:
            dsp_f0 = dsp_f[idx]
            if dsp_f0 <= 0:
                octave_match = True
            else:
                ratio = ai["f0"] / dsp_f0
                octave_match = any(abs(1200.0 * math.log2(ratio / m)) <= 50.0
                                   for m in leash_multiples)
            clarity_fb = bool(np.isfinite(dsp_clarity[idx]) and dsp_clarity[idx] < 0.70)
            accepted = (not use_leash) or octave_match or (use_clarity_fallback and clarity_fb)
            if accepted:
                out[idx] = ai["f0"]
                reason = ("accepted_dsp_unvoiced" if dsp_f0 <= 0 else
                          "accepted_octave" if octave_match else
                          "accepted_clarity" if clarity_fb else "accepted_unleashed")
            else:
                reason = "leash"
        decisions.append((idx, reason, accepted))
    return out, decisions


def naive_switch(dsp_records, ai_records, conf=0.5):
    dsp_t = np.asarray([r[0] for r in dsp_records])
    out = np.asarray([r[2] for r in dsp_records]).copy()
    for ai in ai_records:
        if ai["confidence"] >= conf and ai["f0"] > 0:
            out[tr.nearest_index(dsp_t, ai["frame_time"])] = ai["f0"]
    return out


def frame_scores(ref_t, ref_f0, est_t, est_f, interval):
    """Per-reference-frame correctness exactly as mir_eval's RPA counts it."""
    mask = (ref_t >= interval[0]) & (ref_t <= interval[1])
    rt, rf = ref_t[mask], ref_f0[mask]
    ref_v, ref_c, est_v, est_c = mir_eval.melody.to_cent_voicing(rt, rf, est_t, est_f)
    if rt[0] > 0:  # mir_eval prepends a copy of the first reference frame at t = 0
        rt = np.insert(rt, 0, 0.0)
        rf = np.insert(rf, 0, rf[0])
    assert len(rt) == len(ref_v)
    nz = (est_c != 0) & (ref_c != 0)
    correct = (ref_v > 0) & nz & (np.abs(ref_c - est_c) < 50.0)
    return rt, rf, ref_v > 0, est_v > 0, correct, ref_c, est_c


def style_of(track):
    name = track.split("_")[1]
    for s in STYLES:
        if name.startswith(s):
            return s
    return "other"


def bin_label(value, edges, labels):
    if not np.isfinite(value):
        return "none"
    for e, lab in zip(edges, labels):
        if value < e:
            return lab
    return labels[-1]


ONSET_EDGES = (25.0, 75.0, 150.0, 300.0, math.inf)
ONSET_LABELS = ("0-25ms", "25-75ms", "75-150ms", "150-300ms", ">=300ms")
NEXT_EDGES = (70.0, 150.0, math.inf)
NEXT_LABELS = ("<70ms", "70-150ms", ">=150ms")
F0_EDGES = (110.0, 220.0, 440.0, math.inf)
F0_LABELS = ("<110Hz", "110-220Hz", "220-440Hz", ">=440Hz")
CONF_EDGES = (0.5, 0.55, 0.65, 0.75, 0.9, math.inf)
CONF_LABELS = ("<0.50", "0.50-0.55", "0.55-0.65", "0.65-0.75", "0.75-0.90", ">=0.90")


def cents_class(a, b):
    """Interval class of frequency a relative to b."""
    if a <= 0 or b <= 0:
        return "unvoiced"
    c = 1200.0 * math.log2(a / b)
    for target, lab in ((0, "unison"), (1200, "+1oct"), (-1200, "-1oct"),
                        (2400, "+2oct"), (-2400, "-2oct"), (702, "+fifth"),
                        (-702, "-fifth"), (1902, "+oct+fifth"), (-1902, "-oct-fifth")):
        if abs(c - target) <= 50.0:
            return lab
    return "other"


VARIANTS = {
    # name: kwargs for arbitrate() (deployable guard with one rule changed)
    "guard_deployable": {},
    "abl_no_leash": {"use_leash": False},
    "abl_leash_plus4x": {"leash_multiples": (2.0, 0.5, 0.25, 4.0)},
    "abl_no_fallback": {"use_clarity_fallback": False},
    "abl_no_stale": {"use_stale": False},
    "abl_no_grace": {"use_grace": False},
    "abl_streak1": {"min_streak": 1},
    "abl_no_gap": {"use_gap": False},
    "abl_conf_0.50": {"confidence_threshold": 0.50},
    "abl_all_rules_off": {"use_leash": False, "use_stale": False, "use_grace": False,
                          "min_streak": 1, "use_gap": False, "confidence_threshold": 0.4999999},
}
DEPLOY_KW = {"confidence_threshold": 0.75, "use_clarity_fallback": True, "grace_ms": 25.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--tracks", nargs="*", default=None)
    args = ap.parse_args()
    out_dir = Path(args.output_dir).resolve()
    if out_dir == FROZEN.resolve():
        sys.exit("Refusing to write into the frozen benchmark folder.")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    manifest = pd.read_csv(MANIFEST)
    tracks = args.tracks or list(manifest["track"])
    frozen = pd.read_csv(FROZEN / "ALL_TRACKS_summary.csv")
    frozen_onsets = pd.read_csv(FROZEN / "ALL_TRACKS_onset_detection.csv")

    validation, variant_rows, attribution, strata_rows = [], [], [], []
    conf_rows, gate_rows, corr_rows, note_rows = [], [], [], []

    for track in tracks:
        print(f"[{time.time()-t_start:6.0f}s] {track}", flush=True)
        audio, ref_t, ref_f0, ann_onsets, _ = tr.guitarset_track_data(str(DATA_HOME), track)
        conditions = tr.build_conditions(audio)
        dsp_df = pd.read_csv(FROZEN / f"{track}_timing_dsp.csv")
        dsp_df = dsp_df[(dsp_df.method == "MPM") & (dsp_df.window == 1024)]
        ai_df = pd.read_csv(FROZEN / f"{track}_timing_swiftf0.csv")
        ai_df = ai_df[ai_df.path == "custom_buffer_128ms"]
        ann = np.asarray(sorted(ann_onsets), dtype=float)

        for cond, (sig, _) in conditions.items():
            d = dsp_df[dsp_df.condition == cond]
            dsp_records = list(zip(d.frame_time, d.available_time, d.f0, d.nsdf_clarity, d.exec_ms))
            a = ai_df[ai_df.condition == cond]
            ai_records = a[["frame_time", "available_time", "f0", "confidence",
                            "frame_to_result_ms"]].to_dict("records")
            dsp_t = np.asarray([r[0] for r in dsp_records])
            dsp_f = np.asarray([r[2] for r in dsp_records])
            dsp_clar = np.asarray([r[3] for r in dsp_records])
            sf_onsets, _, _ = tr.spectral_flux_onsets(sig)

            fz = frozen[(frozen.track == track) & (frozen.condition == cond)].set_index("method")
            interval = (float(fz.loc[NAIVE, "EvaluationStartSeconds"]),
                        float(fz.loc[NAIVE, "EvaluationEndSeconds"]))
            det = frozen_onsets[(frozen_onsets.track == track) & (frozen_onsets.condition == cond)
                                & (frozen_onsets.type == "spectral_flux")]
            if int(det.detected_count.iloc[0]) != len(sf_onsets):
                raise RuntimeError(f"{track}/{cond}: onset count differs from frozen run")

            # ---- 1. exact reproduction of frozen hybrids --------------------
            estimates = {"MPM_1024": dsp_f, NAIVE: naive_switch(dsp_records, ai_records)}
            for onset_label, seq in (("oracle_onsets", ann), ("spectral_flux_onsets", sf_onsets)):
                for thr in tr.CONF_THRESHOLDS:
                    for fb in (False, True):
                        name = f"Guard_{onset_label}_c{thr:.2f}_fallback{int(fb)}"
                        ref_out, ref_corr = tr.hybrid_arbitration(
                            dsp_records, ai_records, seq, confidence_threshold=thr,
                            use_clarity_fallback=fb)
                        mine, dec = arbitrate(dsp_records, ai_records, seq,
                                              confidence_threshold=thr, use_clarity_fallback=fb)
                        n_acc = sum(1 for x in dec if x[2])
                        if not np.array_equal(ref_out, mine) or n_acc != len(ref_corr):
                            raise RuntimeError(f"{track}/{cond}/{name}: instrumented replay differs")
                        estimates[name] = mine
            for name, est in estimates.items():
                m = tr.evaluate_pitch(ref_t, ref_f0, dsp_t, est, interval)
                row = {"track": track, "condition": cond, "method": name}
                worst = 0.0
                for k in METRICS:
                    fv = float(fz.loc[name, k])
                    diff = abs(m[k] - fv) if np.isfinite(fv) else (0.0 if not np.isfinite(m[k]) else 1.0)
                    worst = max(worst, diff)
                    row[k] = m[k]
                row["max_abs_diff_vs_frozen"] = worst
                if name.startswith("Guard"):
                    row["accepted_corrections_frozen"] = fz.loc[name, "accepted_corrections"]
                validation.append(row)
                if worst > 1e-12:
                    raise RuntimeError(f"{track}/{cond}/{name}: replay differs from frozen by {worst}")

            # ---- 2. ablations of the deployable guard -----------------------
            decisions_by_variant = {}
            for vname, kw in VARIANTS.items():
                params = {**DEPLOY_KW, **kw}
                est, dec = arbitrate(dsp_records, ai_records, sf_onsets, **params)
                decisions_by_variant[vname] = dec
                estimates[vname] = est
            oracle_dec = arbitrate(dsp_records, ai_records, ann, **DEPLOY_KW)[1]
            ok_base = frame_scores(ref_t, ref_f0, dsp_t, dsp_f, interval)[4]
            for vname in ["MPM_1024", NAIVE, "Guard_oracle_onsets_c0.75_fallback1", *VARIANTS]:
                m = tr.evaluate_pitch(ref_t, ref_f0, dsp_t, estimates[vname], interval)
                ok_v = frame_scores(ref_t, ref_f0, dsp_t, estimates[vname], interval)[4]
                e = estimates[vname]
                with np.errstate(divide="ignore", invalid="ignore"):
                    revised = ((e > 0) != (dsp_f > 0)) | ((e > 0) & (dsp_f > 0) &
                                                          (np.abs(1200 * np.log2(e / np.where(dsp_f > 0, dsp_f, 1))) > 50))
                in_iv = (dsp_t >= interval[0]) & (dsp_t <= interval[1])
                variant_rows.append({"track": track, "condition": cond, "variant": vname,
                                     **{k: m[k] for k in METRICS},
                                     "revised_dsp_frames": int((revised & in_iv).sum()),
                                     "helpful_ref_frames": int((ok_v & ~ok_base).sum()),
                                     "harmful_ref_frames": int((~ok_v & ok_base).sum()),
                                     "ref_voiced_frames": int(m["ReferenceVoicedFrames"]),
                                     "accepted_corrections": (sum(1 for x in decisions_by_variant[vname] if x[2])
                                                              if vname in decisions_by_variant else np.nan)})

            # ---- 3. frame-level attribution: deployable guard vs naive -------
            rt, rf, ref_v, _, ok_naive, ref_c, _ = frame_scores(ref_t, ref_f0, dsp_t, estimates[NAIVE], interval)
            _, _, _, est_v_guard, ok_guard, _, _ = frame_scores(ref_t, ref_f0, dsp_t, estimates["guard_deployable"], interval)
            _, _, _, est_v_dsp, ok_dsp, _, est_c_dsp = frame_scores(ref_t, ref_f0, dsp_t, dsp_f, interval)
            n_ref = int(ref_v.sum())
            # last AI decision written to each DSP index (naive and guard are both last-write-wins)
            dec = decisions_by_variant["guard_deployable"]
            reason_at = {}
            ai_conf_at, ai_f0_at = {}, {}
            for (idx, reason, acc), ai in zip(dec, ai_records):
                reason_at[idx] = reason
                ai_conf_at[idx] = ai["confidence"]
                ai_f0_at[idx] = ai["f0"]
            oracle_reason_at = {idx: reason for idx, reason, _ in oracle_dec}
            loss = ok_naive & ~ok_guard
            gain = ok_guard & ~ok_naive
            counts = {}
            for i in np.flatnonzero(loss | gain):
                t = rt[i]
                # mir_eval interpolates between the two DSP frames bracketing t;
                # attribute to the bracketing frame where guard and naive differ.
                di = tr.nearest_index(dsp_t, t)
                hi = int(np.clip(np.searchsorted(dsp_t, t), 1, len(dsp_t) - 1))
                bracket = sorted({hi - 1, hi}, key=lambda j: abs(dsp_t[j] - t))
                differing = [j for j in bracket if estimates[NAIVE][j] != estimates["guard_deployable"][j]]
                if differing:
                    di = differing[0]
                reason = reason_at.get(di, "no_ai_frame")
                key = reason
                c = counts.setdefault(key, [0, 0])
                c[0 if loss[i] else 1] += 1
                # strata
                k_on = int(np.searchsorted(ann, t, side="right") - 1)
                since = (t - ann[k_on]) * 1000.0 if k_on >= 0 else math.inf
                until = (ann[k_on + 1] - t) * 1000.0 if k_on + 1 < len(ann) else math.inf
                dsp_val = dsp_f[di]
                ref_hz = rf[i]
                dsp_state = ("dsp_correct" if ok_dsp[i] else
                             "dsp_unvoiced" if dsp_val <= 0 else
                             "dsp_" + cents_class(dsp_val, ref_hz))
                strata_rows.append({
                    "track": track, "style": style_of(track), "condition": cond,
                    "kind": "loss" if loss[i] else "gain", "guard_reason": reason,
                    "oracle_guard_reason": oracle_reason_at.get(di, "no_ai_frame"),
                    "since_onset": bin_label(since, ONSET_EDGES, ONSET_LABELS),
                    "until_next_onset": bin_label(until, NEXT_EDGES, NEXT_LABELS),
                    "ref_f0_band": bin_label(ref_hz, F0_EDGES, F0_LABELS),
                    "dsp_state": dsp_state,
                    "ai_vs_dsp": cents_class(ai_f0_at.get(di, 0.0), dsp_val),
                    "ai_conf_band": bin_label(ai_conf_at.get(di, math.nan), CONF_EDGES, CONF_LABELS),
                    "dsp_clarity_lt_0.70": bool(np.isfinite(dsp_clar[di]) and dsp_clar[di] < 0.70),
                })
            for reason, (nl, ng) in counts.items():
                attribution.append({"track": track, "style": style_of(track), "condition": cond,
                                    "guard_reason": reason, "loss_frames": nl, "gain_frames": ng,
                                    "ref_voiced_frames": n_ref,
                                    "net_rpa_pp": 100.0 * (ng - nl) / n_ref})
            # exact decomposition check
            rpa_naive = float(np.sum(ok_naive)) / n_ref
            rpa_guard = float(np.sum(ok_guard)) / n_ref
            if abs((rpa_guard - rpa_naive) - (int(gain.sum()) - int(loss.sum())) / n_ref) > 1e-12:
                raise RuntimeError("attribution does not decompose")
            for name, ok in (("naive", ok_naive), ("guard", ok_guard)):
                if abs(float(np.sum(ok)) / n_ref - float(fz.loc[NAIVE if name == "naive" else DEPLOYABLE, "RPA"])) > 1e-12:
                    raise RuntimeError(f"{track}/{cond}: frame-level RPA != frozen RPA ({name})")

            # ---- 4. AI vs DSP accuracy by confidence band (ref-voiced frames) --
            ai_t = np.asarray([r["frame_time"] for r in ai_records])
            ai_f = np.asarray([r["f0"] for r in ai_records])
            ai_c = np.asarray([r["confidence"] for r in ai_records])
            voiced_idx = np.flatnonzero(ref_v)
            nearest_ai = np.clip(np.searchsorted(ai_t, rt[voiced_idx]), 1, len(ai_t) - 1)
            left = nearest_ai - 1
            nearest_ai = np.where(np.abs(ai_t[left] - rt[voiced_idx]) <= np.abs(ai_t[nearest_ai] - rt[voiced_idx]), left, nearest_ai)
            ai_ok = (ai_f[nearest_ai] > 0) & (np.abs(1200 * np.log2(np.maximum(ai_f[nearest_ai], 1e-9) / rf[voiced_idx])) < 50)
            bands = np.asarray([bin_label(c, CONF_EDGES, CONF_LABELS) for c in ai_c[nearest_ai]])
            for b in CONF_LABELS:
                sel = bands == b
                conf_rows.append({"track": track, "condition": cond, "conf_band": b,
                                  "ref_voiced_frames": int(sel.sum()),
                                  "ai_correct": int(ai_ok[sel].sum()),
                                  "dsp_correct": int(ok_dsp[voiced_idx][sel].sum())})

            # ---- 5. voicing-gate counterfactual (no gate exists in any hybrid) --
            unv = ~ref_v
            near_all = np.clip(np.searchsorted(ai_t, rt), 1, len(ai_t) - 1)
            lft = near_all - 1
            near_all = np.where(np.abs(ai_t[lft] - rt) <= np.abs(ai_t[near_all] - rt), lft, near_all)
            ai_low = ai_c[near_all] < 0.5
            gate_rows.append({
                "track": track, "condition": cond,
                "ref_unvoiced_frames": int(unv.sum()), "ref_voiced_frames": n_ref,
                "guard_false_alarm_frames": int((unv & est_v_guard).sum()),
                "dsp_false_alarm_frames": int((unv & est_v_dsp).sum()),
                "fa_frames_ai_conf_lt_0.5": int((unv & est_v_guard & ai_low).sum()),
                "guard_correct_frames": int(ok_guard.sum()),
                "correct_frames_ai_conf_lt_0.5": int((ok_guard & ai_low).sum()),
            })

            # ---- 6. correction latency (deployable guard) --------------------
            if True:  # all conditions
                dsp_avail = np.asarray([r[1] for r in dsp_records])
                first_guard, first_naive = {}, {}
                for (idx, reason, acc), ai in zip(dec, ai_records):
                    ft, at = ai["frame_time"], ai["available_time"]
                    k_on = int(np.searchsorted(ann, ft, side="right") - 1)
                    onset = float(ann[k_on]) if k_on >= 0 else math.nan
                    if acc:
                        corr_rows.append({
                            "track": track, "condition": cond, "reason": reason,
                            "onset_time": onset, "dsp_frame_time": dsp_t[idx],
                            "dsp_available_time": dsp_avail[idx],
                            "ai_frame_time": ft, "ai_available_time": at,
                            "applied_time": at,
                            "frame_to_result_ms": (at - ft) * 1000.0,
                            "extra_delay_after_dsp_ms": (at - dsp_avail[idx]) * 1000.0,
                            "onset_to_applied_ms": (at - onset) * 1000.0,
                        })
                        if k_on >= 0 and k_on not in first_guard:
                            first_guard[k_on] = at
                    if ai["confidence"] >= 0.5 and ai["f0"] > 0 and k_on >= 0 and k_on not in first_naive:
                        first_naive[k_on] = at
                for k in range(len(ann)):
                    end = ann[k + 1] if k + 1 < len(ann) else math.inf
                    if not (interval[0] <= ann[k] <= interval[1]):
                        continue
                    note_rows.append({
                        "track": track, "condition": cond, "onset_time": ann[k],
                        "inter_onset_ms": (end - ann[k]) * 1000.0,
                        "guard_first_correction_ms": (first_guard[k] - ann[k]) * 1000.0 if k in first_guard else math.nan,
                        "naive_first_write_ms": (first_naive[k] - ann[k]) * 1000.0 if k in first_naive else math.nan,
                    })

    # ---------------------------------------------------------------------
    pd.DataFrame(validation).to_csv(out_dir / "phase5a_validation.csv", index=False)
    vdf = pd.DataFrame(variant_rows)
    vdf.to_csv(out_dir / "phase5a_variant_metrics.csv", index=False)
    pd.DataFrame(attribution).to_csv(out_dir / "phase5a_attribution.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(out_dir / "phase5a_strata.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(out_dir / "phase5a_ai_confidence_bands.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(out_dir / "phase5a_voicing_gate.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(out_dir / "phase5a_correction_latency.csv", index=False)
    pd.DataFrame(note_rows).to_csv(out_dir / "phase5a_note_latency.csv", index=False)

    # Track-level (condition-averaged) paired summary per variant
    tl = vdf.groupby(["variant", "track"])[METRICS].mean().reset_index()
    base_g = tl[tl.variant == "guard_deployable"].set_index("track")
    base_n = tl[tl.variant == NAIVE].set_index("track")
    rows = []
    for v, g in tl.groupby("variant"):
        g = g.set_index("track")
        dg = (g["RPA"] - base_g["RPA"]) * 100
        dn = (g["RPA"] - base_n["RPA"]) * 100
        dno = (g["OverallAccuracy"] - base_n["OverallAccuracy"]) * 100
        rows.append({
            "variant": v, "RPA_mean": g["RPA"].mean(), "OA_mean": g["OverallAccuracy"].mean(),
            "VFA_mean": g["VoicingFalseAlarm"].mean(), "OctErr_mean": g["OctErr_1or2_oct_joint_voiced"].mean(),
            "dRPA_vs_guard_pp_mean": dg.mean(), "dRPA_vs_guard_pp_median": dg.median(),
            "tracks_better_than_guard": int((dg > 1e-9).sum()),
            "dRPA_vs_naive_pp_mean": dn.mean(), "dRPA_vs_naive_pp_median": dn.median(),
            "tracks_better_than_naive": int((dn > 1e-9).sum()),
            "tracks_worse_than_naive": int((dn < -1e-9).sum()),
            "dOA_vs_naive_pp_mean": dno.mean(),
        })
    pd.DataFrame(rows).to_csv(out_dir / "phase5a_ablation_summary.csv", index=False)

    meta = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "script": "python_bench/phase5a_diagnosis.py",
        "inputs": ["python_bench/results/results_recheck_guitarset_full15/ (read-only)",
                   "python_bench/phase2_guitarset_selection_audit.csv", "data/guitarset"],
        "tracks": tracks,
        "deployable_guard": DEPLOYABLE, "naive": NAIVE, "hybrid_base": "MPM_1024 + custom 128 ms SwiftF0 frame [-4]",
        "variants": {k: {**DEPLOY_KW, **v} for k, v in VARIANTS.items()},
        "validation": "every frozen hybrid (12 guards + naive + MPM_1024) reproduced to <=1e-12 on all metrics; "
                      "instrumented arbitration array-equal to thesis_recheck.hybrid_arbitration; "
                      "spectral-flux onset counts equal frozen; frame-level RPA equals frozen RPA",
        "status": "diagnostic on all 15 tracks; not confirmatory (Phase 5c is the confirmatory test)",
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "mir_eval": tr.package_version("mir_eval")},
        "runtime_s": round(time.time() - t_start, 1),
    }
    (out_dir / "phase5a_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {time.time()-t_start:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
