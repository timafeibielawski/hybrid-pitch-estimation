#!/usr/bin/env python3
"""Deterministic arbitration replay engine (Phase 5b; reused by Phases 5c and 6).

The frozen benchmark recorded, for every hop, the DSP proposal and the SwiftF0
frame result together with the *measured* time at which each became available.
Measured inference time varies between runs, and the guard's stale rule compares
that time with the next onset, so accepted-correction counts drift by +/-1-2.

This engine replays arbitration from a per-track cache of those frozen inputs
and lets the caller choose the availability model:

  timing="measured"  available_time exactly as recorded in the frozen run
                     (reproduces the frozen benchmark; used for validation)
  timing=<float ms>  available_time = buffer_end_time + ms / 1000 for SwiftF0
                     and window_end + dsp_ms / 1000 for DSP (deterministic)

Arbitration always calls the unmodified thesis_recheck.hybrid_arbitration.
Nothing here reruns neural inference or writes into the frozen folder.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import thesis_recheck as tr

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "results" / "results_recheck_guitarset_full15"
CACHE_DIR = HERE / "results" / "replay_cache"
DATA_HOME = HERE.parent / "data" / "guitarset"
MANIFEST = HERE / "phase2_guitarset_selection_audit.csv"
MODELLED_JSON = HERE / "results" / "results_phase4b_timing_repeats" / "phase4b_modelled_inference_ms.json"

DSP_METHOD, DSP_WINDOW = "MPM", 1024
AI_BUFFERS = (96, 128, 192)
HYBRID_BUFFER = 128
NAIVE = "Naive_switch_conf_ge_0.5"
DEPLOYABLE = "Guard_spectral_flux_onsets_c0.75_fallback1"


def tracks() -> list[str]:
    return list(pd.read_csv(MANIFEST)["track"])


def modelled_ms() -> dict[str, float]:
    return json.loads(MODELLED_JSON.read_text(encoding="utf-8"))["values_ms"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def build_cache(track: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Collect every replay input for one track into a single .npz file."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio, ref_t, ref_f0, ann, _ = tr.guitarset_track_data(str(DATA_HOME), track)
    conditions = tr.build_conditions(audio)
    dsp_csv = FROZEN / f"{track}_timing_dsp.csv"
    ai_csv = FROZEN / f"{track}_timing_swiftf0.csv"
    dsp = pd.read_csv(dsp_csv)
    dsp = dsp[(dsp.method == DSP_METHOD) & (dsp.window == DSP_WINDOW)]
    ai = pd.read_csv(ai_csv)
    summary = pd.read_csv(FROZEN / f"{track}_summary.csv")
    arrays = {"ref_t": ref_t, "ref_f0": ref_f0, "annotated_onsets": np.asarray(ann, float)}
    names = list(conditions)
    for ci, (cond, (sig, _)) in enumerate(conditions.items()):
        d = dsp[dsp.condition == cond]
        arrays[f"{ci}/dsp_frame_time"] = d.frame_time.to_numpy()
        arrays[f"{ci}/dsp_available_measured"] = d.available_time.to_numpy()
        arrays[f"{ci}/dsp_f0"] = d.f0.to_numpy()
        arrays[f"{ci}/dsp_clarity"] = d.nsdf_clarity.to_numpy()
        arrays[f"{ci}/dsp_exec_ms"] = d.exec_ms.to_numpy()
        for b in AI_BUFFERS:
            a = ai[(ai.condition == cond) & (ai.path == f"custom_buffer_{b}ms")]
            for col in ("frame_time", "buffer_end_time", "available_time", "f0", "confidence", "exec_ms"):
                arrays[f"{ci}/ai{b}_{col}"] = a[col].to_numpy()
        arrays[f"{ci}/sf_onsets"] = tr.spectral_flux_onsets(sig)[0]
        row = summary[(summary.condition == cond) & (summary.method == NAIVE)].iloc[0]
        arrays[f"{ci}/interval"] = np.asarray([row.EvaluationStartSeconds, row.EvaluationEndSeconds])
    out = cache_dir / f"{track}.npz"
    np.savez_compressed(out, **arrays)
    meta = {"track": track, "conditions": names,
            "sources": {p.name: _sha(p) for p in (dsp_csv, ai_csv)}}
    (cache_dir / f"{track}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    load_track.cache_clear()
    return out


@lru_cache(maxsize=4)
def load_track(track: str, cache_dir: Path = CACHE_DIR):
    npz = cache_dir / f"{track}.npz"
    meta_path = cache_dir / f"{track}.json"
    if not npz.exists() or not meta_path.exists():
        build_cache(track, cache_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = dict(np.load(npz))
    return meta, data


class Cell:
    """All replay inputs for one track x condition."""

    def __init__(self, track: str, condition: str, cache_dir: Path = CACHE_DIR):
        meta, data = load_track(track, cache_dir)
        ci = meta["conditions"].index(condition)
        g = lambda k: data[f"{ci}/{k}"]
        self.track, self.condition = track, condition
        self.ref_t, self.ref_f0 = data["ref_t"], data["ref_f0"]
        self.annotated_onsets = data["annotated_onsets"]
        self.sf_onsets = g("sf_onsets")
        self.interval = tuple(float(x) for x in g("interval"))
        self.dsp_t = g("dsp_frame_time")
        self.dsp_f0 = g("dsp_f0")
        self.dsp_clarity = g("dsp_clarity")
        self.dsp_available_measured = g("dsp_available_measured")
        self.dsp_exec_ms = g("dsp_exec_ms")
        self.ai = {b: {c: g(f"ai{b}_{c}") for c in
                       ("frame_time", "buffer_end_time", "available_time", "f0", "confidence", "exec_ms")}
                   for b in AI_BUFFERS}

    @staticmethod
    def conditions(track: str, cache_dir: Path = CACHE_DIR) -> list[str]:
        return load_track(track, cache_dir)[0]["conditions"]

    # -- records in the format thesis_recheck.hybrid_arbitration expects ------
    def dsp_records(self, timing="measured", dsp_ms: float | None = None):
        if timing == "measured":
            avail = self.dsp_available_measured
        else:
            ms = modelled_ms()[f"{DSP_METHOD}_{DSP_WINDOW}"] if dsp_ms is None else dsp_ms
            avail = self.dsp_t + (DSP_WINDOW / 2) / tr.SR + ms / 1000.0
        return list(zip(self.dsp_t, avail, self.dsp_f0, self.dsp_clarity, self.dsp_exec_ms))

    def ai_records(self, buffer_ms: int = HYBRID_BUFFER, timing="measured"):
        a = self.ai[buffer_ms]
        if timing == "measured":
            avail = a["available_time"]
        else:
            avail = a["buffer_end_time"] + float(timing) / 1000.0
        ftr = (avail - a["frame_time"]) * 1000.0
        return [{"frame_time": float(ft), "buffer_end_time": float(be), "available_time": float(at),
                 "f0": float(f), "confidence": float(c), "frame_to_result_ms": float(r)}
                for ft, be, at, f, c, r in zip(a["frame_time"], a["buffer_end_time"], avail,
                                               a["f0"], a["confidence"], ftr)]

    # -- hybrids -------------------------------------------------------------
    def naive(self, buffer_ms: int = HYBRID_BUFFER, conf: float = 0.5):
        out = self.dsp_f0.copy()
        a = self.ai[buffer_ms]
        for ft, f, c in zip(a["frame_time"], a["f0"], a["confidence"]):
            if c >= conf and f > 0:
                out[tr.nearest_index(self.dsp_t, ft)] = f
        return out

    def guard(self, threshold=0.75, fallback=True, onsets="spectral_flux", grace_ms=25.0,
              timing="measured", buffer_ms: int = HYBRID_BUFFER):
        seq = self.sf_onsets if onsets == "spectral_flux" else self.annotated_onsets
        dsp_timing = "measured" if timing == "measured" else "modelled"
        return tr.hybrid_arbitration(self.dsp_records(dsp_timing), self.ai_records(buffer_ms, timing),
                                     seq, confidence_threshold=threshold,
                                     use_clarity_fallback=fallback, grace_ms=grace_ms)

    def evaluate(self, est_f0):
        return tr.evaluate_pitch(self.ref_t, self.ref_f0, self.dsp_t, est_f0, self.interval)


def guard_name(onsets: str, threshold: float, fallback: bool) -> str:
    label = "spectral_flux_onsets" if onsets == "spectral_flux" else "oracle_onsets"
    return f"Guard_{label}_c{threshold:.2f}_fallback{int(fallback)}"


GUARD_GRID = [(o, t, fb) for o in ("oracle", "spectral_flux")
              for t in tr.CONF_THRESHOLDS for fb in (False, True)]
