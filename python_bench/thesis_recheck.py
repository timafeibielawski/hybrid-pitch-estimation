#!/usr/bin/env python3
"""Corrected pre-submission validation suite for the monophonic pitch thesis.

This script deliberately does NOT overwrite the original pilot scripts or outputs.
It separates pitch-frame timestamps from the time at which a causal estimate becomes
available, aligns SwiftF0's selected frame using the timestamp returned by the API,
uses mir_eval for its documented metrics, and reports custom GPE/OctErr separately.

Examples (run from the thesis workspace):
  python thesis_recheck.py --mode synthetic
  python thesis_recheck.py --mode guitarset --track-ids 00_BN1-129-Eb_solo
  python thesis_recheck.py --mode guitarset --track-ids ID1 ID2 ID3 ID4 ID5

Required packages in the project venv:
  numpy, scipy, mir_eval, mirdata, swift-f0==0.3.0
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks, resample_poly, stft
from scipy.ndimage import median_filter

SR = 44_100
AI_SR = 16_000
HOP = 384
HOP_S = HOP / SR
FMIN = 70.0
FMAX = 1_200.0
CONF_THRESHOLDS = (0.55, 0.65, 0.75)


def package_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def ensure_optional_dependencies():
    missing = []
    for dist in ("mir_eval", "scipy", "swift-f0"):
        if package_version(dist) == "not installed":
            missing.append(dist)
    if missing:
        raise RuntimeError(
            "Missing required packages: " + ", ".join(missing) +
            ". Activate python_bench\\.venv and install the pinned thesis dependencies."
        )
    import mir_eval  # noqa: F401
    from swift_f0 import SwiftF0  # noqa: F401


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64))) + 1e-20))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if len(x) else 0.0


def peak_normalize(x: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    p = peak(x)
    if p <= 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return (np.asarray(x, dtype=np.float64) * (ceiling / p)).astype(np.float32)


def rms_match(x: np.ndarray, target_rms: float) -> np.ndarray:
    current = rms(x)
    return np.asarray(x, dtype=np.float64) * (target_rms / max(current, 1e-12))


def make_synthetic(sr: int = SR, note_duration: float = 0.5):
    """Four harmonic notes with a known decaying attack-pitch bend and transient."""
    note_freqs = (82.41, 110.0, 146.83, 164.81)
    n_per_note = int(round(sr * note_duration))
    audio = np.zeros(n_per_note * len(note_freqs), dtype=np.float64)
    truth_sample = np.zeros_like(audio)
    rng = np.random.default_rng(7)
    onsets = []
    for index, base_f0 in enumerate(note_freqs):
        start = index * n_per_note
        onsets.append(start / sr)
        t = np.arange(n_per_note, dtype=np.float64) / sr
        # The reference follows the actual instantaneous F0, including the attack bend.
        f_inst = base_f0 * (1.0 + 0.08 * np.exp(-t / 0.008))
        phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
        harmonic = (
            0.55 * np.sin(phase)
            + 0.45 * np.sin(2.0 * phase + 0.3)
            + 0.30 * np.sin(3.0 * phase + 0.7)
            + 0.15 * np.sin(4.0 * phase)
        )
        transient = 0.35 * rng.normal(0.0, 1.0, size=n_per_note) * np.exp(-t / 0.005)
        envelope = np.minimum(1.0, t / 0.003) * np.exp(-t / 0.45)
        audio[start : start + n_per_note] = (harmonic * envelope + transient) * 0.5
        truth_sample[start : start + n_per_note] = f_inst
    ref_t = np.arange(0.0, len(audio) / sr, 0.005)
    sample_times = np.arange(len(audio)) / sr
    ref_f0 = np.interp(ref_t, sample_times, truth_sample, left=0.0, right=0.0)
    return peak_normalize(audio), ref_t, ref_f0, np.asarray(onsets, dtype=float)


def awgn(x: np.ndarray, snr_db: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    signal = np.asarray(x, dtype=np.float64)
    signal_power = float(np.mean(signal ** 2))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, math.sqrt(noise_power), size=signal.shape)
    mixed = signal + noise
    # One common scale on mixture and components preserves the requested SNR.
    scale = min(1.0, 0.99 / max(peak(mixed), 1e-12))
    signal_scaled = signal * scale
    noise_scaled = noise * scale
    mixed_scaled = signal_scaled + noise_scaled
    achieved = 10.0 * math.log10(
        max(float(np.mean(signal_scaled ** 2)), 1e-20) /
        max(float(np.mean(noise_scaled ** 2)), 1e-20)
    )
    return mixed_scaled.astype(np.float32), achieved


def build_conditions(clean: np.ndarray):
    """Perturbations follow the Exposé's drive values; all outputs remain float-safe."""
    x = peak_normalize(clean, 0.95).astype(np.float64)
    conditions: dict[str, tuple[np.ndarray, dict[str, float]]] = {}

    def add(name: str, sig: np.ndarray, expected_snr: float | None = None,
            achieved_snr: float | None = None, drive: float | None = None):
        sig = np.asarray(sig, dtype=np.float64)
        conditions[name] = (
            sig.astype(np.float32),
            {
                "rms": rms(sig), "peak": peak(sig),
                "expected_snr_db": float(expected_snr) if expected_snr is not None else float("nan"),
                "achieved_snr_db": float(achieved_snr) if achieved_snr is not None else float("nan"),
                "drive": float(drive) if drive is not None else float("nan"),
            },
        )

    add("Clean", x)
    g_soft = 10.0 ** (12.0 / 20.0)
    soft = np.tanh(g_soft * x) / np.tanh(g_soft)
    add("Soft +12dB (formula)", soft, drive=g_soft)
    # The legacy pilot scripts also RMS-matched this soft-clipped signal. Keep that
    # as a separate control so we can reproduce the old pilot without conflating it
    # with the formula stated in the current Exposé.
    soft_rms = rms_match(soft, rms(x))
    soft_scale = min(1.0, 0.99 / max(peak(soft_rms), 1e-12))
    add("Soft +12dB (RMS-matched)", soft_rms * soft_scale, drive=g_soft)

    g_hard = 10.0 ** (24.0 / 20.0)
    hard = np.clip(g_hard * x, -1.0, 1.0)
    # Match the clean signal RMS as specified, then scale the entire result only if
    # needed to respect SwiftF0's documented [-1, 1] floating-point input range.
    hard = rms_match(hard, rms(x))
    hard_scale = min(1.0, 0.99 / max(peak(hard), 1e-12))
    hard = hard * hard_scale
    add("Hard +24dB", hard, drive=g_hard)

    for snr in (20.0, 10.0, 0.0):
        noisy, actual = awgn(x, snr, seed=42 + int(snr))
        add(f"AWGN {snr:g}dB", noisy, expected_snr=snr, achieved_snr=actual)

    for snr in (10.0, 0.0):
        noisy, actual = awgn(hard, snr, seed=142 + int(snr))
        add(f"Hard +24dB + AWGN {snr:g}dB", noisy,
            expected_snr=snr, achieved_snr=actual, drive=g_hard)
    return conditions


def parabolic_interp(values: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(values) - 1:
        return float(idx)
    denom = values[idx - 1] - 2.0 * values[idx] + values[idx + 1]
    if abs(denom) < 1e-12:
        return float(idx)
    return float(idx + 0.5 * (values[idx - 1] - values[idx + 1]) / denom)


def mpm_frame(x: np.ndarray, sr: int = SR, fmin: float = FMIN, fmax: float = FMAX):
    """MPM-style NSDF estimate; the max lag is deliberately limited to N/2."""
    n = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / fmin))
    if tau_max <= tau_min:
        return 0.0, 0.0
    fft_len = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x, n=fft_len)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), n=fft_len)[:n]
    cumulative = np.concatenate(([0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)))
    taus = np.arange(tau_max + 1)
    normalization = cumulative[n - taus] + (cumulative[n] - cumulative[taus])
    nsdf = 2.0 * acf[: tau_max + 1] / (normalization + 1e-12)
    crossings = np.where(nsdf[:tau_min] < 0.0)[0]
    search_start = int(crossings[-1]) if len(crossings) else tau_min
    sub = nsdf[search_start:]
    if len(sub) < 3:
        return 0.0, 0.0
    peaks = np.where(
        (sub[1:-1] > sub[:-2]) & (sub[1:-1] >= sub[2:]) & (sub[1:-1] > 0.2)
    )[0] + 1
    if not len(peaks):
        return 0.0, 0.0
    peak_values = sub[peaks]
    threshold = 0.85 * float(np.max(peak_values))
    candidates = np.where(peak_values >= threshold)[0]
    chosen = int(peaks[candidates[0]]) + search_start
    if chosen < tau_min:
        return 0.0, 0.0
    refined = parabolic_interp(nsdf, chosen)
    return (float(sr / refined), float(nsdf[chosen])) if refined > 0 else (0.0, 0.0)


def yin_frame(x: np.ndarray, sr: int = SR, fmin: float = FMIN,
              fmax: float = FMAX, threshold: float = 0.15):
    n = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / fmin))
    if tau_max <= tau_min:
        return 0.0
    fft_len = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x, n=fft_len)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), n=fft_len)[:n]
    cumulative = np.concatenate(([0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)))
    taus = np.arange(tau_max + 1)
    normalization = cumulative[n - taus] + (cumulative[n] - cumulative[taus])
    difference = normalization - 2.0 * acf[:tau_max + 1]
    difference[0] = 0.0
    cmndf = np.ones(tau_max + 1)
    running = np.cumsum(difference[1:])
    cmndf[1:] = difference[1:] * np.arange(1, tau_max + 1) / (running + 1e-12)
    segment = cmndf[tau_min:]
    below = np.where(segment < threshold)[0]
    if len(below):
        idx = int(below[0] + tau_min)
        while idx + 1 <= tau_max and cmndf[idx + 1] < cmndf[idx]:
            idx += 1
    else:
        idx = int(np.argmin(segment) + tau_min)
    refined = parabolic_interp(cmndf, idx)
    return float(sr / refined) if refined > 0 else 0.0


def run_dsp(audio: np.ndarray, window: int, method: str):
    records = []
    for start in range(0, len(audio) - window + 1, HOP):
        frame = audio[start:start + window]
        t0 = time.perf_counter()
        if method == "mpm":
            f0, clarity = mpm_frame(frame)
        elif method == "yin":
            f0, clarity = yin_frame(frame), float("nan")
        else:
            raise ValueError(method)
        exec_ms = (time.perf_counter() - t0) * 1000.0
        # Pitch timestamp is the centre of the trailing analysis window. Availability
        # is the end of the window plus measured algorithm execution time.
        frame_time = (start + window / 2.0) / SR
        available_time = (start + window) / SR + exec_ms / 1000.0
        records.append((frame_time, available_time, f0, clarity, exec_ms))
    return records


def run_swiftf0_rolling(detector, audio: np.ndarray, window_ms: int = 128):
    """Select the actual API timestamp for frame [-4], never the buffer-end timestamp."""
    window_samples = int(round(SR * window_ms / 1000.0))
    if len(audio) < window_samples:
        return []
    # Warm up model/runtime separately from reported steady-state timings.
    warm_len = int(round(window_ms * AI_SR / 1000.0))
    detector.detect(np.zeros(warm_len, dtype=np.float32), AI_SR, fmin=FMIN, fmax=FMAX)
    records = []
    for end in range(window_samples, len(audio) + 1, HOP):
        start = end - window_samples
        chunk = audio[start:end]
        t0 = time.perf_counter()
        chunk_16k = resample_poly(chunk, 160, 441).astype(np.float32)
        result = detector.detect(chunk_16k, AI_SR, fmin=FMIN, fmax=FMAX)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(result.timestamps) < 4:
            continue
        idx = -4
        rel_frame_time = float(result.timestamps[idx])
        frame_time = start / SR + rel_frame_time
        buffer_end_time = end / SR
        if frame_time > buffer_end_time + 1e-9:
            raise RuntimeError("SwiftF0 selected-frame timestamp is later than available audio.")
        f0 = float(result.pitch_hz[idx])
        confidence = float(result.confidence[idx])
        available_time = buffer_end_time + elapsed_ms / 1000.0
        records.append({
            "frame_time": frame_time,
            "buffer_end_time": buffer_end_time,
            "available_time": available_time,
            "frame_age_ms": (buffer_end_time - frame_time) * 1000.0,
            "frame_to_result_ms": (available_time - frame_time) * 1000.0,
            "f0": f0,
            "confidence": confidence,
            "exec_ms": elapsed_ms,
        })
    return records


def run_swiftf0_official_stream(detector, audio: np.ndarray, chunk_samples: int = HOP):
    """Run SwiftF0's documented streaming API and record when each frame is emitted.

    Frames returned by push() are final according to SwiftF0's streaming contract.
    We do not count flush()-only tail frames as real-time outputs because flush is an
    end-of-stream operation rather than a live arrival of future audio.
    """
    stream = detector.stream(fmin=FMIN, fmax=FMAX)
    records = []
    for start in range(0, len(audio), chunk_samples):
        end = min(len(audio), start + chunk_samples)
        block = np.asarray(audio[start:end], dtype=np.float32)
        t0 = time.perf_counter()
        result = stream.push(block, SR)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if result is None or len(result.timestamps) == 0:
            continue
        available_time = end / SR + elapsed_ms / 1000.0
        for timestamp, f0, confidence in zip(
            result.timestamps, result.pitch_hz, result.confidence
        ):
            frame_time = float(timestamp)
            records.append({
                "frame_time": frame_time,
                "buffer_end_time": end / SR,
                "available_time": available_time,
                "frame_age_ms": (end / SR - frame_time) * 1000.0,
                "frame_to_result_ms": (available_time - frame_time) * 1000.0,
                "f0": float(f0),
                "confidence": float(confidence),
                "exec_ms": elapsed_ms,
            })
    # Deliberately do not call flush() for real-time latency measurements. It would
    # finalize the last lookahead region without the required future audio.
    return records


def run_swiftf0_batch(detector, audio: np.ndarray):
    """Offline full-context reference; not a real-time latency baseline."""
    t0 = time.perf_counter()
    result = detector.detect(audio, SR, fmin=FMIN, fmax=FMAX)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms


def evaluate_pitch(ref_t, ref_f0, est_t, est_f0, evaluation_interval=None):
    """mir_eval alignment + separately defined custom GPE and octave-error rates.

    Scores are computed only over the common interval shared by the reference,
    estimate, and (when provided) all-algorithm comparison interval. This avoids
    penalising a method for timestamps outside its available estimate coverage.
    """
    import mir_eval
    ref_t = np.asarray(ref_t, dtype=float)
    ref_f0 = np.asarray(ref_f0, dtype=float)
    est_t = np.asarray(est_t, dtype=float)
    est_f0 = np.asarray(est_f0, dtype=float)
    if len(est_t) == 0 or len(ref_t) == 0:
        raise ValueError("Reference and estimate must contain at least one frame.")
    if np.any(np.diff(ref_t) <= 0) or np.any(np.diff(est_t) <= 0):
        raise ValueError("Reference and estimate timestamps must be strictly increasing.")
    start = max(float(ref_t[0]), float(est_t[0]))
    end = min(float(ref_t[-1]), float(est_t[-1]))
    if evaluation_interval is not None:
        start = max(start, float(evaluation_interval[0]))
        end = min(end, float(evaluation_interval[1]))
    ref_mask = (ref_t >= start) & (ref_t <= end)
    ref_t_eval = ref_t[ref_mask]
    ref_f0_eval = ref_f0[ref_mask]
    if len(ref_t_eval) < 2:
        raise ValueError(f"Insufficient common evaluation interval: {start:.6f}–{end:.6f}s")
    scores = mir_eval.melody.evaluate(ref_t_eval, ref_f0_eval, est_t, est_f0)
    ref_v, ref_c, est_v, est_c = mir_eval.melody.to_cent_voicing(
        ref_t_eval, ref_f0_eval, est_t, est_f0
    )
    jointly_voiced = (ref_v > 0) & (est_v > 0)
    if np.any(jointly_voiced):
        cents_error = est_c[jointly_voiced] - ref_c[jointly_voiced]
        ratio_error = np.abs(np.power(2.0, cents_error / 1200.0) - 1.0)
        gpe = float(np.mean(ratio_error > 0.20))
        octave_error = (
            (np.abs(np.abs(cents_error) - 1200.0) <= 50.0)
            | (np.abs(np.abs(cents_error) - 2400.0) <= 50.0)
        )
        octave_rate = float(np.mean(octave_error))
        median_abs_cents = float(np.median(np.abs(cents_error)))
    else:
        gpe, octave_rate, median_abs_cents = float("nan"), float("nan"), float("nan")
    return {
        "RPA": float(scores["Raw Pitch Accuracy"]),
        "RCA": float(scores["Raw Chroma Accuracy"]),
        "VoicingRecall": float(scores["Voicing Recall"]),
        "VoicingFalseAlarm": float(scores["Voicing False Alarm"]),
        "OverallAccuracy": float(scores["Overall Accuracy"]),
        "GPE20_joint_voiced": gpe,
        "OctErr_1or2_oct_joint_voiced": octave_rate,
        "MedianAbsCents_joint_voiced": median_abs_cents,
        "ReferenceVoicedFrames": int(np.sum(ref_v > 0)),
        "JointlyVoicedFrames": int(np.sum(jointly_voiced)),
        "EvaluationStartSeconds": start,
        "EvaluationEndSeconds": end,
        "EvaluationDurationSeconds": end - start,
    }


def spectral_flux_onsets(audio: np.ndarray, sr: int = SR, nperseg: int = 1024,
                         hop: int = 256, min_separation_s: float = 0.10):
    """Simple spectral-flux onset proposal; validate its F1 before using it as a rule input."""
    noverlap = nperseg - hop
    _, times, z = stft(audio, fs=sr, nperseg=nperseg, noverlap=noverlap,
                       boundary="zeros", padded=True)
    magnitude = np.abs(z)
    flux = np.maximum(0.0, np.diff(magnitude, axis=1)).sum(axis=0)
    flux_times = times[1:]
    if len(flux) < 3:
        return np.asarray([], dtype=float), flux_times, flux
    baseline = median_filter(flux, size=21, mode="nearest")
    mad = median_filter(np.abs(flux - baseline), size=21, mode="nearest")
    threshold = baseline + 5.0 * 1.4826 * mad + 1e-12
    distance = max(1, int(round(min_separation_s / (hop / sr))))
    peaks_idx, _ = find_peaks(flux, height=threshold, distance=distance)
    proposed = np.asarray(flux_times[peaks_idx], dtype=float)
    # The abrupt end of a finite clip can create a final spectral-flux peak; it is
    # not a new musical note onset and should not be counted as one.
    end_guard = nperseg / (2.0 * sr)
    proposed = proposed[proposed < (len(audio) / sr - end_guard)]
    return proposed, flux_times, flux


def coalesce_onsets(onsets, merge_within_s: float = 0.025):
    """Merge near-simultaneous string-note annotations into one acoustic onset."""
    values = sorted(float(x) for x in onsets)
    if not values:
        return np.asarray([], dtype=float)
    merged = [values[0]]
    for value in values[1:]:
        if value - merged[-1] > merge_within_s:
            merged.append(value)
    return np.asarray(merged, dtype=float)


def onset_match_scores(reference_onsets, detected_onsets, tolerance_s: float = 0.05):
    ref = sorted(float(x) for x in reference_onsets)
    det = sorted(float(x) for x in detected_onsets)
    used = set()
    matches = 0
    errors = []
    for d in det:
        candidates = [(abs(d - r), i, r) for i, r in enumerate(ref) if i not in used]
        if candidates:
            err, i, r = min(candidates)
            if err <= tolerance_s:
                used.add(i)
                matches += 1
                errors.append(d - r)
    precision = matches / len(det) if det else 0.0
    recall = matches / len(ref) if ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "F1": f1,
            "matched": matches, "reference_count": len(ref),
            "detected_count": len(det),
            "median_signed_error_ms": float(np.median(errors) * 1000) if errors else float("nan")}


def nearest_index(times: np.ndarray, target: float) -> int:
    idx = int(np.searchsorted(times, target))
    if idx <= 0:
        return 0
    if idx >= len(times):
        return len(times) - 1
    return idx - 1 if abs(times[idx - 1] - target) <= abs(times[idx] - target) else idx


def hybrid_arbitration(dsp_records, ai_records, onset_times, confidence_threshold=0.65,
                       use_clarity_fallback=True, grace_ms=25.0):
    """Offline replay of time-tagged results; each AI frame counts once, at its true time.

    An AI result corrects the DSP frame it describes. Results are rejected when their
    frame is inside the onset grace interval or when a newer onset happened before
    the result became available. Two distinct, chronological AI frame timestamps are
    required; repeated/interpolated copies cannot increment hysteresis.
    """
    dsp_t = np.asarray([r[0] for r in dsp_records])
    dsp_avail = np.asarray([r[1] for r in dsp_records])
    dsp_f = np.asarray([r[2] for r in dsp_records])
    dsp_clarity = np.asarray([r[3] for r in dsp_records])
    out = dsp_f.copy()
    last_ai_frame_time = None
    last_onset_for_streak = None
    confidence_streak = 0
    corrections = []
    onset_times = np.asarray(sorted(float(x) for x in onset_times), dtype=float)

    for ai in ai_records:
        ft = ai["frame_time"]
        at = ai["available_time"]
        idx = nearest_index(dsp_t, ft)
        onset_idx = int(np.searchsorted(onset_times, ft, side="right") - 1)
        this_onset = float(onset_times[onset_idx]) if onset_idx >= 0 else None
        next_onset_idx = onset_idx + 1
        stale = next_onset_idx < len(onset_times) and onset_times[next_onset_idx] <= at
        in_grace = this_onset is not None and (ft - this_onset) * 1000.0 < grace_ms

        distinct = last_ai_frame_time is None or ft > last_ai_frame_time + 1e-6
        gap_ok = last_ai_frame_time is None or (ft - last_ai_frame_time) <= 0.032
        same_note = this_onset == last_onset_for_streak
        if in_grace or stale or ai["f0"] <= 0 or ai["confidence"] <= confidence_threshold or not gap_ok:
            confidence_streak = 0
        elif distinct:
            confidence_streak = confidence_streak + 1 if same_note else 1
        last_ai_frame_time = ft
        last_onset_for_streak = this_onset

        if confidence_streak < 2 or in_grace or stale or ai["f0"] <= 0:
            continue

        dsp_f0 = dsp_f[idx]
        if dsp_f0 <= 0:
            octave_match = True
        else:
            ratio = ai["f0"] / dsp_f0
            octave_match = any(
                abs(1200.0 * math.log2(ratio / multiple)) <= 50.0
                for multiple in (2.0, 0.5, 0.25)
            )
        clarity_fallback = np.isfinite(dsp_clarity[idx]) and dsp_clarity[idx] < 0.70
        accepted = octave_match or (use_clarity_fallback and clarity_fallback)
        if accepted:
            out[idx] = ai["f0"]
            corrections.append({
                "frame_time": ft,
                "available_time": at,
                "frame_to_result_ms": ai["frame_to_result_ms"],
                "additional_delay_after_dsp_ms": (at - dsp_avail[idx]) * 1000.0,
                "onset_to_result_ms": ((at - this_onset) * 1000.0) if this_onset is not None else float("nan"),
                "confidence": ai["confidence"],
                "octave_match": bool(octave_match),
                "clarity_fallback": bool(not octave_match and clarity_fallback),
            })
    return out, corrections


def write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_one(audio, ref_t, ref_f0, annotated_onsets, track_label, out_dir: Path,
            selected_windows=(1024, 2048), selected_conditions=None):
    from swift_f0 import SwiftF0

    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = build_conditions(audio)
    if selected_conditions:
        conditions = {k: v for k, v in conditions.items() if k in selected_conditions}
    detector = SwiftF0(threads=1, spin=False)
    stream_detector = SwiftF0(threads=1, spin=False)
    batch_detector = SwiftF0(threads=1, spin=False)
    summary_rows = []
    onset_rows = []
    timing_rows = []
    frame_rows = []

    for condition, (sig, perturb_stats) in conditions.items():
        # The onset detector must see the actual condition-specific audio, not the
        # clean track reused for every noise/distortion condition.
        detected_onsets, _, _ = spectral_flux_onsets(sig)
        onset_rows.append({
            "track": track_label, "condition": condition, "type": "oracle_reference",
            **onset_match_scores(annotated_onsets, annotated_onsets),
        })
        onset_rows.append({
            "track": track_label, "condition": condition, "type": "spectral_flux",
            **onset_match_scores(annotated_onsets, detected_onsets),
        })

        # Generate every method's timestamps first. Then evaluate all of them on
        # one shared overlap interval so method scores are directly comparable.
        dsp_cache = {}
        for window in selected_windows:
            for method in ("mpm", "yin"):
                dsp_cache[(method, window)] = run_dsp(sig, window, method)

        batch_result, batch_ms = run_swiftf0_batch(batch_detector, sig)
        batch_f = np.where(batch_result.confidence >= 0.5, batch_result.pitch_hz, 0.0)

        official_records = run_swiftf0_official_stream(stream_detector, sig, HOP)
        rolling_by_window = {
            buffer_ms: run_swiftf0_rolling(detector, sig, buffer_ms)
            for buffer_ms in (96, 128, 192)
        }

        # All method frame-time ranges contribute to the same scoring interval.
        time_ranges = []
        for records in dsp_cache.values():
            time_ranges.append((records[0][0], records[-1][0]))
        if len(batch_result.timestamps):
            time_ranges.append((float(batch_result.timestamps[0]), float(batch_result.timestamps[-1])))
        if official_records:
            time_ranges.append((official_records[0]["frame_time"], official_records[-1]["frame_time"]))
        for records in rolling_by_window.values():
            if records:
                time_ranges.append((records[0]["frame_time"], records[-1]["frame_time"]))
        common_start = max([float(ref_t[0])] + [float(r[0]) for r in time_ranges])
        common_end = min([float(ref_t[-1])] + [float(r[1]) for r in time_ranges])
        if common_end <= common_start:
            raise RuntimeError(f"No shared scoring interval for {track_label}/{condition}")
        common_interval = (common_start, common_end)

        # Classical DSP baselines.
        for (method, window), records in dsp_cache.items():
            est_t = np.asarray([r[0] for r in records])
            est_f = np.asarray([r[2] for r in records])
            metrics = evaluate_pitch(ref_t, ref_f0, est_t, est_f, common_interval)
            exec_values = [r[4] for r in records]
            minimum_supported_f0 = SR / (window // 2)
            summary_rows.append({
                "track": track_label, "condition": condition,
                "method": f"{method.upper()}_{window}", **metrics,
                "exec_mean_ms": float(np.mean(exec_values)),
                "exec_p50_ms": float(np.percentile(exec_values, 50)),
                "exec_p95_ms": float(np.percentile(exec_values, 95)),
                "first_output_after_stream_start_ms": float(records[0][1] * 1000.0),
                "minimum_f0_from_half_window_lag_hz": minimum_supported_f0,
                **perturb_stats,
            })

        # Offline SwiftF0 is an accuracy reference only, not a real-time baseline.
        batch_metrics = evaluate_pitch(
            ref_t, ref_f0, batch_result.timestamps, batch_f, common_interval
        )
        summary_rows.append({
            "track": track_label, "condition": condition,
            "method": "SwiftF0_batch_offline_reference", **batch_metrics,
            "total_batch_runtime_ms": batch_ms, **perturb_stats,
        })

        # Official SwiftF0 streaming API: final frames are emitted after lookahead.
        if official_records:
            official_t = np.asarray([r["frame_time"] for r in official_records])
            official_f = np.asarray([r["f0"] if r["confidence"] >= 0.5 else 0.0 for r in official_records])
            official_metrics = evaluate_pitch(ref_t, ref_f0, official_t, official_f, common_interval)
            official_age = [r["frame_age_ms"] for r in official_records]
            official_ftr = [r["frame_to_result_ms"] for r in official_records]
            summary_rows.append({
                "track": track_label, "condition": condition,
                "method": "SwiftF0_official_stream", **official_metrics,
                "frame_age_mean_ms": float(np.mean(official_age)),
                "frame_to_result_mean_ms": float(np.mean(official_ftr)),
                "frame_to_result_p50_ms": float(np.percentile(official_ftr, 50)),
                "frame_to_result_p95_ms": float(np.percentile(official_ftr, 95)),
                "first_output_after_stream_start_ms": float(official_records[0]["available_time"] * 1000.0),
                **perturb_stats,
            })
            for rec in official_records:
                frame_rows.append({"track": track_label, "condition": condition,
                                   "path": "official_stream", **rec})

        for buffer_ms, rolling in rolling_by_window.items():
            if not rolling:
                continue
            roll_t = np.asarray([r["frame_time"] for r in rolling])
            roll_f = np.asarray([r["f0"] if r["confidence"] >= 0.5 else 0.0 for r in rolling])
            roll_metrics = evaluate_pitch(ref_t, ref_f0, roll_t, roll_f, common_interval)
            roll_exec = [r["exec_ms"] for r in rolling]
            roll_age = [r["frame_age_ms"] for r in rolling]
            roll_ftr = [r["frame_to_result_ms"] for r in rolling]
            summary_rows.append({
                "track": track_label, "condition": condition,
                "method": f"SwiftF0_custom_buffer{buffer_ms}_frame_minus4", **roll_metrics,
                "exec_mean_ms": float(np.mean(roll_exec)),
                "exec_p50_ms": float(np.percentile(roll_exec, 50)),
                "exec_p95_ms": float(np.percentile(roll_exec, 95)),
                "frame_age_mean_ms": float(np.mean(roll_age)),
                "frame_to_result_mean_ms": float(np.mean(roll_ftr)),
                "frame_to_result_p50_ms": float(np.percentile(roll_ftr, 50)),
                "frame_to_result_p95_ms": float(np.percentile(roll_ftr, 95)),
                "frame_time_hop_mean_ms": float(np.mean(np.diff(roll_t)) * 1000.0) if len(roll_t) > 1 else float("nan"),
                "first_output_after_stream_start_ms": float(rolling[0]["available_time"] * 1000.0),
                "selected_frame_relative_time_mean_ms": float(np.mean([r["frame_time"] - (r["buffer_end_time"] - buffer_ms/1000.0) for r in rolling]) * 1000.0),
                **perturb_stats,
            })
            for rec in rolling:
                frame_rows.append({"track": track_label, "condition": condition,
                                   "path": f"custom_buffer_{buffer_ms}ms", **rec})

        # Hybrid is built on MPM-1024. AI confirmations are processed once per
        # unique result timestamp, not by interpolation onto the faster DSP hops.
        ai_records = rolling_by_window.get(128, [])
        if ai_records:
            dsp_records = dsp_cache[("mpm", 1024)]
            dsp_t = np.asarray([r[0] for r in dsp_records])
            dsp_f = np.asarray([r[2] for r in dsp_records])
            naive = dsp_f.copy()
            for ai in ai_records:
                if ai["confidence"] >= 0.5 and ai["f0"] > 0:
                    naive[nearest_index(dsp_t, ai["frame_time"])] = ai["f0"]
            for onset_label, onset_seq in (("oracle_onsets", annotated_onsets),
                                           ("spectral_flux_onsets", detected_onsets)):
                for threshold in CONF_THRESHOLDS:
                    for fallback in (False, True):
                        hybrid, corrections = hybrid_arbitration(
                            dsp_records, ai_records, onset_seq,
                            confidence_threshold=threshold,
                            use_clarity_fallback=fallback,
                        )
                        metrics = evaluate_pitch(ref_t, ref_f0, dsp_t, hybrid, common_interval)
                        correction_latencies = [c["frame_to_result_ms"] for c in corrections]
                        onset_latencies = [c["onset_to_result_ms"] for c in corrections
                                           if np.isfinite(c["onset_to_result_ms"])]
                        summary_rows.append({
                            "track": track_label, "condition": condition,
                            "method": f"Guard_{onset_label}_c{threshold:.2f}_fallback{int(fallback)}",
                            **metrics,
                            "accepted_corrections": len(corrections),
                            "correction_frame_to_result_p50_ms": float(np.percentile(correction_latencies, 50)) if correction_latencies else float("nan"),
                            "correction_frame_to_result_p95_ms": float(np.percentile(correction_latencies, 95)) if correction_latencies else float("nan"),
                            "correction_onset_to_result_p50_ms": float(np.percentile(onset_latencies, 50)) if onset_latencies else float("nan"),
                            "correction_onset_to_result_p95_ms": float(np.percentile(onset_latencies, 95)) if onset_latencies else float("nan"),
                            **perturb_stats,
                        })
            summary_rows.append({
                "track": track_label, "condition": condition,
                "method": "Naive_switch_conf_ge_0.5", **evaluate_pitch(ref_t, ref_f0, dsp_t, naive, common_interval),
                **perturb_stats,
            })

        for method_key, records in dsp_cache.items():
            method, window = method_key
            for r in records:
                timing_rows.append({"track": track_label, "condition": condition,
                                    "method": method.upper(), "window": window,
                                    "frame_time": r[0], "available_time": r[1],
                                    "f0": r[2], "nsdf_clarity": r[3], "exec_ms": r[4]})

    write_csv(out_dir / f"{track_label}_summary.csv", summary_rows)
    write_csv(out_dir / f"{track_label}_onset_detection.csv", onset_rows)
    write_csv(out_dir / f"{track_label}_timing_dsp.csv", timing_rows)
    write_csv(out_dir / f"{track_label}_timing_swiftf0.csv", frame_rows)
    return summary_rows, onset_rows


def guitarset_track_data(data_home: str, track_id: str):
    import mirdata
    ds = mirdata.initialize("guitarset", data_home=data_home)
    track = ds.track(track_id)
    audio, sr = track.audio_mic
    if sr != SR:
        raise ValueError(f"{track_id}: expected {SR} Hz microphone audio, got {sr} Hz")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    ref_t = np.arange(0.0, len(audio) / SR, 0.005)
    contour_map = {}
    contour_stack = []
    for string_name, pc in track.pitch_contours.items():
        if pc is None:
            freq = np.zeros_like(ref_t)
        else:
            freq = np.interp(ref_t, pc.times, pc.frequencies, left=0.0, right=0.0)
        contour_map[string_name] = freq
        contour_stack.append(freq)
    stacked = np.vstack(contour_stack)
    active_count = np.sum(stacked > 0.0, axis=0)
    sole_pitch = np.max(stacked, axis=0)
    monophonic_pitch = np.where(active_count == 1, sole_pitch, 0.0)

    eligible = np.zeros_like(ref_t, dtype=bool)
    selected_onsets = []
    all_note_onsets = []
    selected_note_count = 0
    for string_name, note_data in track.notes.items():
        if note_data is None:
            continue
        this_string_pitch = contour_map.get(string_name, np.zeros_like(ref_t))
        for interval, midi_note in zip(note_data.intervals, note_data.pitches):
            start, end = float(interval[0]), float(interval[1])
            all_note_onsets.append(start)
            if end - start < 0.150:
                continue
            in_note = (ref_t >= start) & (ref_t < end)
            total = int(np.sum(in_note))
            if total == 0:
                continue
            valid = in_note & (active_count == 1) & (this_string_pitch > 0.0)
            coverage = float(np.sum(valid)) / total
            if coverage < 0.80:
                continue
            eligible |= valid
            selected_onsets.append(start)
            selected_note_count += 1
    ref_f0 = np.where(eligible, monophonic_pitch, 0.0)
    if selected_note_count == 0 or np.sum(ref_f0 > 0) < 100:
        raise RuntimeError(
            f"{track_id}: no eligible >=150ms monophonic notes found. Choose another solo track."
        )
    # All annotated note attacks are used for the onset-grace comparison, including
    # notes outside the monophonic scoring subset: the live detector sees the whole mix.
    return audio, ref_t, ref_f0, coalesce_onsets(all_note_onsets), selected_note_count


def main():
    parser = argparse.ArgumentParser(description="Corrected thesis pre-submission test suite")
    parser.add_argument("--mode", choices=("synthetic", "guitarset"), default="synthetic")
    parser.add_argument("--data-home", default=r"data\guitarset")
    parser.add_argument("--track-ids", nargs="*", default=["00_BN1-129-Eb_solo"])
    parser.add_argument("--output-dir", default="results_recheck")
    parser.add_argument("--quick", action="store_true",
                        help="Run only Clean, Soft, Hard-only, Hard+10dB SNR and Hard+0dB SNR")
    parser.add_argument("--list-track-ids", action="store_true",
                        help="List available GuitarSet solo track IDs and exit")
    args = parser.parse_args()

    if args.list_track_ids:
        import mirdata
        ds = mirdata.initialize("guitarset", data_home=args.data_home)
        for track_id in sorted(tid for tid in ds.track_ids if "solo" in tid):
            print(track_id)
        return

    ensure_optional_dependencies()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": package_version("numpy"), "scipy": package_version("scipy"),
        "mir_eval": package_version("mir_eval"), "mirdata": package_version("mirdata"),
        "swift-f0": package_version("swift-f0"), "onnxruntime": package_version("onnxruntime"),
    }
    (out_dir / "environment.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    print("ENVIRONMENT")
    print(json.dumps(versions, indent=2))

    quick_conditions = {"Clean", "Soft +12dB (formula)",
                        "Soft +12dB (RMS-matched)", "Hard +24dB",
                        "Hard +24dB + AWGN 10dB", "Hard +24dB + AWGN 0dB"}
    if args.mode == "synthetic":
        audio, ref_t, ref_f0, onsets = make_synthetic()
        summaries, onset_rows = run_one(
            audio, ref_t, ref_f0, onsets, "synthetic_4note",
            out_dir, selected_conditions=quick_conditions if args.quick else None,
        )
        print(f"Synthetic duration: {len(audio)/SR:.3f}s; reference voiced frames: {int(np.sum(ref_f0>0))}")
    else:
        all_summary, all_onsets = [], []
        for track_id in args.track_ids:
            print(f"\nLoading GuitarSet track {track_id} ...")
            audio, ref_t, ref_f0, onsets, note_count = guitarset_track_data(args.data_home, track_id)
            print(f"Selected eligible sustained monophonic notes: {note_count}")
            summaries, onset_rows = run_one(
                audio, ref_t, ref_f0, onsets, track_id,
                out_dir, selected_conditions=quick_conditions if args.quick else None,
            )
            all_summary.extend(summaries)
            all_onsets.extend(onset_rows)
        write_csv(out_dir / "ALL_TRACKS_summary.csv", all_summary)
        write_csv(out_dir / "ALL_TRACKS_onset_detection.csv", all_onsets)

    print(f"\nCompleted. CSV and environment outputs are in: {out_dir.resolve()}")
    print("Review timestamp, metric, perturbation, onset, and guard-threshold columns before using any number in the Exposé.")


if __name__ == "__main__":
    main()
