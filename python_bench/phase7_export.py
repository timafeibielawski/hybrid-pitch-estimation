"""Phase 7 inputs for the Rust/Godot engine (see results/results_phase7_engine/PHASE7_DESIGN.md).

Writes to godot/phase7_data/:
  clip_f32.raw        the frozen Clean-condition samples of the Phase 7 track (float32 LE, 44.1 kHz)
  resample_h.f64      scipy.signal.resample_poly(., 160, 441) filter, already padded and scaled
  resample_meta.json  up, down, n_pre_remove, window length, expected output length
and checks that
  * the exported clip reproduces the frozen MPM-1024 DSP frames (thesis_recheck.mpm_frame),
  * the explicit polyphase formula the engine uses reproduces resample_poly on 128 ms chunks.

Usage: .venv/Scripts/python.exe phase7_export.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import firwin, resample_poly

import replay_engine as re_
import thesis_recheck as tr

TRACK = "03_SS2-88-F_solo"
COND = "Clean"
HERE = Path(__file__).resolve().parent
DATA_HOME = HERE.parent / "data" / "guitarset"
OUT = HERE.parent / "godot" / "phase7_data"
UP, DOWN = 160, 441
WIN = int(round(tr.SR * 128 / 1000.0))  # 5645


def filter_taps(dtype):
    """Reproduce resample_poly's filter construction (scipy, default kaiser 5.0 window)."""
    max_rate = max(UP, DOWN)
    half_len = 10 * max_rate
    h = firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0)).astype(dtype) * UP
    n_pre_pad = DOWN - half_len % DOWN
    n_pre_remove = (half_len + n_pre_pad) // DOWN
    h = np.concatenate((np.zeros(n_pre_pad, dtype=h.dtype), h))
    return h, n_pre_remove


def polyphase(x, h, n_pre_remove):
    n_out = -(-len(x) * UP // DOWN)
    y = np.zeros(n_out)
    for m in range(n_out):
        j = (m + n_pre_remove) * DOWN
        i_lo = max(0, -(-(j - len(h) + 1) // UP))
        i_hi = min(len(x) - 1, j // UP)
        i = np.arange(i_lo, i_hi + 1)
        y[m] = np.dot(x[i].astype(np.float64), h[j - i * UP].astype(np.float64))
    return y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audio, *_ = tr.guitarset_track_data(str(DATA_HOME), TRACK)
    clip = tr.build_conditions(audio)[COND][0]
    assert clip.dtype == np.float32
    clip.astype("<f4").tofile(OUT / "clip_f32.raw")

    # 1. exported clip reproduces the frozen DSP frames
    cell = re_.Cell(TRACK, COND)
    starts = np.arange(0, len(clip) - 1024 + 1, tr.HOP)
    assert len(starts) == len(cell.dsp_f0), (len(starts), len(cell.dsp_f0))
    sample = np.linspace(0, len(starts) - 1, 400).astype(int)
    f0 = np.array([tr.mpm_frame(clip[starts[i]:starts[i] + 1024])[0] for i in sample])
    dsp_max_diff = float(np.max(np.abs(f0 - np.abs(cell.dsp_f0[sample]))))

    # 2. explicit polyphase formula == resample_poly (float32 input as in the runner)
    h32, n_pre_remove = filter_taps(np.float32)
    worst = 0.0
    for end in (WIN, WIN + 384 * 1000, len(clip) - 7):
        chunk = clip[end - WIN:end]
        ref = resample_poly(chunk, UP, DOWN).astype(np.float32)
        mine = polyphase(chunk, h32, n_pre_remove).astype(np.float32)
        assert len(ref) == len(mine)
        worst = max(worst, float(np.max(np.abs(ref - mine))))
    h32.astype("<f8").tofile(OUT / "resample_h.f64")
    meta = {"track": TRACK, "condition": COND, "sr": tr.SR, "hop": tr.HOP, "up": UP, "down": DOWN,
            "n_pre_remove": int(n_pre_remove), "h_len": int(len(h32)), "window_samples": WIN,
            "resampled_len": int(-(-WIN * UP // DOWN)), "clip_samples": int(len(clip)),
            "dsp_check_max_abs_hz_400_frames": dsp_max_diff,
            "polyphase_vs_resample_poly_max_abs": worst}
    (OUT / "resample_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    assert dsp_max_diff < 1e-6, "exported clip does not reproduce the frozen DSP frames"
    assert worst < 1e-5, "polyphase formula does not reproduce resample_poly"


if __name__ == "__main__":
    main()
