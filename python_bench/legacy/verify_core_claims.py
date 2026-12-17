"""
Go/No-Go Proof-of-Concept Script for Thesis Core Claims
Tests:
  1. SwiftF0 full lookahead (176 ms) vs. short causal windows (32, 48, 64 ms)
  2. MPM & YIN at 44.1 kHz (1024 vs 2048 window, 384 hop) on Low-E2 & clipped audio
  3. Three-Rule Arbitration Guard vs. Naive Switcher ablation

Usage:
  python verify_core_claims.py
  python verify_core_claims.py --wav path\to\guitarset_solo.wav
"""

import argparse
import time
import numpy as np
from scipy.signal import resample_poly
import mir_eval
from swift_f0 import SwiftF0

SR = 44100
HOP = 384          # 8.71 ms
FMIN, FMAX = 70.0, 1200.0


def rms_match(sig: np.ndarray, target_rms: float) -> np.ndarray:
    cur = np.sqrt(np.mean(sig ** 2)) + 1e-12
    return sig * (target_rms / cur)


def apply_soft_tanh(x: np.ndarray, gain_db: float = 12.0) -> np.ndarray:
    g = 10.0 ** (gain_db / 20.0)
    target_rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    y = np.tanh(g * x) / np.tanh(g)
    return rms_match(y, target_rms)


def apply_hard_clip(x: np.ndarray, gain_db: float = 24.0) -> np.ndarray:
    g = 10.0 ** (gain_db / 20.0)
    target_rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    y = np.clip(g * x, -1.0, 1.0)
    return rms_match(y, target_rms)


def add_awgn(x: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig_power = np.mean(x ** 2) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=len(x))
    return x + noise


def synth_guitar_test_signal(sr: int = SR):
    """Synthesizes E2 (82.41), A2 (110.0), D3 (146.83), E3 (164.81) with pick-attack twang."""
    notes = [82.41, 110.00, 146.83, 164.81]
    note_dur = 0.5  # 500 ms per note
    n_per_note = int(sr * note_dur)
    audio = np.zeros(n_per_note * len(notes), dtype=np.float64)
    times = np.arange(len(audio)) / sr
    ref_f0 = np.zeros(len(audio), dtype=np.float64)

    rng = np.random.default_rng(7)
    for idx, f0 in enumerate(notes):
        start = idx * n_per_note
        t = np.arange(n_per_note) / sr
        # Brief 18 ms sharp pick-attack pitch stretch (+8% decaying exponentially)
        f_inst = f0 * (1.0 + 0.08 * np.exp(-t / 0.008))
        phase = 2.0 * np.pi * np.cumsum(f_inst) / sr

        # Rich harmonics (strong 2nd/3rd harmonics to provoke octave errors)
        sig = (
            0.55 * np.sin(phase)
            + 0.45 * np.sin(2.0 * phase + 0.3)
            + 0.30 * np.sin(3.0 * phase + 0.7)
            + 0.15 * np.sin(4.0 * phase)
        )
        # Pick-attack transient burst in first 15 ms
        transient = 0.35 * rng.normal(0.0, 1.0, size=n_per_note) * np.exp(-t / 0.005)
        env = np.minimum(1.0, t / 0.003) * np.exp(-t / 0.45)
        audio[start : start + n_per_note] = (sig * env + transient) * 0.5
        ref_f0[start : start + n_per_note] = f0

    return audio.astype(np.float32), times, ref_f0


def parabolic_interp(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    denom = arr[idx - 1] - 2.0 * arr[idx] + arr[idx + 1]
    if abs(denom) < 1e-12:
        return float(idx)
    return idx + 0.5 * (arr[idx - 1] - arr[idx + 1]) / denom


def mpm_frame(x: np.ndarray, sr: int, fmin: float, fmax: float) -> float:
    n = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / fmin))
    if tau_max <= tau_min:
        return 0.0

    # FFT autocorrelation
    fft_len = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(x, n=fft_len)
    acf = np.fft.irfft(X * np.conj(X), n=fft_len)[:n]

    sq = x ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    m = np.empty(tau_max + 1)
    taus = np.arange(tau_max + 1)
    # sum_{j=0}^{n-1-tau} x[j]^2 + sum_{j=tau}^{n-1} x[j]^2
    m = csum[n - taus] + (csum[n] - csum[taus])
    nsdf = 2.0 * acf[: tau_max + 1] / (m + 1e-12)

    # First positive zero crossing
    pos = np.where(nsdf[:tau_min] < 0)[0]
    start = pos[-1] if len(pos) > 0 else tau_min
    sub = nsdf[start:]
    if len(sub) < 3:
        return 0.0

    # Key maxima above 0.85 * max
    local_max = np.where((sub[1:-1] > sub[:-2]) & (sub[1:-1] >= sub[2:]) & (sub[1:-1] > 0.2))[0] + 1
    if len(local_max) == 0:
        return 0.0
    peak_vals = sub[local_max]
    thresh = 0.85 * np.max(peak_vals)
    chosen = local_max[np.argmax(peak_vals >= thresh)] + start
    if chosen < tau_min:
        return 0.0
    refined = parabolic_interp(nsdf, chosen)
    return float(sr / refined) if refined > 0 else 0.0


def yin_frame(x: np.ndarray, sr: int, fmin: float, fmax: float, thresh: float = 0.15) -> float:
    n = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / fmin))
    if tau_max <= tau_min:
        return 0.0

    fft_len = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(x, n=fft_len)
    acf = np.fft.irfft(X * np.conj(X), n=fft_len)[:n]

    sq = x ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    taus = np.arange(tau_max + 1)
    m = csum[n - taus] + (csum[n] - csum[taus])
    d = m - 2.0 * acf[: tau_max + 1]
    d[0] = 0.0

    cmndf = np.ones(tau_max + 1)
    running = np.cumsum(d[1:])
    cmndf[1:] = d[1:] * np.arange(1, tau_max + 1) / (running + 1e-12)

    sub = cmndf[tau_min:]
    below = np.where(sub < thresh)[0]
    if len(below) > 0:
        idx = below[0] + tau_min
        while idx + 1 <= tau_max and cmndf[idx + 1] < cmndf[idx]:
            idx += 1
    else:
        idx = int(np.argmin(sub)) + tau_min

    refined = parabolic_interp(cmndf, idx)
    return float(sr / refined) if refined > 0 else 0.0


def run_dsp(audio: np.ndarray, win: int, hop: int, method: str):
    times, freqs, lat_ms = [], [], []
    for start in range(0, len(audio) - win + 1, hop):
        frame = audio[start : start + win]
        t0 = time.perf_counter()
        f0 = mpm_frame(frame, SR, FMIN, FMAX) if method == "mpm" else yin_frame(frame, SR, FMIN, FMAX)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        times.append((start + win) / SR)  # causal timestamp at end of window
        freqs.append(f0)
    return np.array(times), np.array(freqs), float(np.mean(lat_ms))


def run_swiftf0_causal(detector: SwiftF0, audio: np.ndarray, win_ms: int, hop_samples: int = HOP):
    """Simulates causal ONNX inference on short windows (resampled 44.1k -> 16k)."""
    win_samples_44k = int(SR * win_ms / 1000.0)
    times, freqs, confs, lat_ms = [], [], [], []
    for start in range(0, len(audio) - win_samples_44k + 1, hop_samples):
        chunk_44k = audio[start : start + win_samples_44k]
        t0 = time.perf_counter()
        # Resample 44100 -> 16000 (factor 160 / 441)
        chunk_16k = resample_poly(chunk_44k, 160, 441).astype(np.float32)
        res = detector.detect(chunk_16k, 16000, fmin=FMIN, fmax=FMAX)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        # Take the last causal frame estimate
        f0 = float(res.pitch_hz[-1]) if len(res.pitch_hz) > 0 else 0.0
        conf = float(res.confidence[-1]) if len(res.confidence) > 0 else 0.0
        times.append((start + win_samples_44k) / SR)
        freqs.append(f0)
        confs.append(conf)
    return np.array(times), np.array(freqs), np.array(confs), float(np.mean(lat_ms))


def eval_metrics(ref_t, ref_f0, est_t, est_f0):
    ref_interp = np.interp(est_t, ref_t, ref_f0)
    # Ignore unvoiced zeros in reference
    mask = ref_interp > 0
    ref_v = ref_interp[mask]
    est_v = est_f0[mask]
    est_t_v = est_t[mask]

    scores = mir_eval.melody.evaluate(est_t_v, ref_v, est_t_v, est_v)
    # Compute GPE (> 50 cents error) and Octave Error (near +/-1200 or +/-2400 cents)
    valid = est_v > 0
    cents_err = np.full_like(ref_v, 9999.0)
    cents_err[valid] = 1200.0 * np.log2(est_v[valid] / ref_v[valid])
    gpe = float(np.mean(np.abs(cents_err) > 50.0))
    oct_err = float(np.mean(
        (np.abs(np.abs(cents_err) - 1200.0) <= 50.0) |
        (np.abs(np.abs(cents_err) - 2400.0) <= 50.0)
    ))
    return scores["Raw Pitch Accuracy"], scores["Raw Chroma Accuracy"], gpe, oct_err


def simulate_arbitration(dsp_t, dsp_f0, ai_t, ai_f0, ai_conf, onset_times):
    """Compares Naive Instant Switching vs Three-Rule Arbitration Guard."""
    ai_f_interp = np.interp(dsp_t, ai_t, ai_f0)
    ai_c_interp = np.interp(dsp_t, ai_t, ai_conf)

    naive_f0 = np.where(ai_c_interp >= 0.5, ai_f_interp, dsp_f0)
    guarded_f0 = np.copy(dsp_f0)

    consec_ok = 0
    last_onset = -1.0
    for i, t in enumerate(dsp_t):
        # Check if a note onset occurred recently
        recent_onsets = [ot for ot in onset_times if ot <= t]
        if recent_onsets and recent_onsets[-1] != last_onset:
            last_onset = recent_onsets[-1]
            consec_ok = 0

        # Rule 1: 25 ms Attack-Twang Grace Period
        if (t - last_onset) < 0.025:
            continue

        f_dsp = dsp_f0[i]
        f_ai = ai_f_interp[i]
        c_ai = ai_c_interp[i]
        if f_dsp <= 0 or f_ai <= 0:
            consec_ok = 0
            continue

        # Rule 2: Octave-Multiple Leash (+/-50 cents of 2.0x, 0.5x, 0.25x)
        ratio = f_ai / f_dsp
        is_octave_mult = any(abs(1200.0 * np.log2(ratio / m)) <= 50.0 for m in (2.0, 0.5, 0.25))

        # Rule 3: Two-Consecutive-Estimate Confidence Hysteresis (> 0.75)
        if c_ai > 0.75:
            consec_ok += 1
        else:
            consec_ok = 0

        if is_octave_mult and consec_ok >= 2:
            guarded_f0[i] = f_ai

    return naive_f0, guarded_f0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", type=str, default=None, help="Optional path to a 44.1kHz mono WAV")
    args = parser.parse_args()

    if args.wav:
        import soundfile as sf
        audio, sr = sf.read(args.wav)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != SR:
            audio = resample_poly(audio, SR, sr)
        print(f"Loaded {args.wav} ({len(audio)/SR:.2f}s). Using SwiftF0 full offline as proxy reference.")
        det_ref = SwiftF0(threads=1, spin=False)
        res_ref = det_ref.detect(audio, SR, fmin=FMIN, fmax=FMAX)
        ref_t, ref_f0 = res_ref.timestamps, np.where(res_ref.confidence >= 0.5, res_ref.pitch_hz, 0.0)
        onset_times = [0.0]
    else:
        print("Using synthetic 44.1 kHz guitar test signal (E2=82.41, A2=110, D3=146.83, E3=164.81 Hz + pick-attack twang)")
        audio, ref_t, ref_f0 = synth_guitar_test_signal(SR)
        onset_times = [0.0, 0.5, 1.0, 1.5]

    conditions = {
        "Clean": audio,
        "Soft +12dB": apply_soft_tanh(audio, 12.0),
        "Hard +24dB + 10dB SNR": add_awgn(apply_hard_clip(audio, 24.0), 10.0),
    }

    detector = SwiftF0(threads=1, spin=False)

    for cond_name, sig in conditions.items():
        print(f"\n=== CONDITION: {cond_name} ===")
        print(f"{'Method':<28} | {'RPA':>6} | {'RCA':>6} | {'GPE':>6} | {'OctErr':>6} | {'Compute(ms)':>11}")
        print("-" * 78)

        # 1. MPM & YIN (1024 vs 2048)
        for win in (1024, 2048):
            for method in ("mpm", "yin"):
                t, f, ms = run_dsp(sig, win, HOP, method)
                rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, t, f)
                print(f"{method.upper()} (win={win})          | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}% | {ms:9.3f}")

        # 2. SwiftF0 full offline (176 ms lookahead)
        t0 = time.perf_counter()
        res_full = detector.detect(sig, SR, fmin=FMIN, fmax=FMAX)
        full_ms = (time.perf_counter() - t0) * 1000.0
        f_full = np.where(res_full.confidence >= 0.5, res_full.pitch_hz, 0.0)
        rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, res_full.timestamps, f_full)
        print(f"{'SwiftF0 Full (176ms look)':<28} | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}% | {full_ms:9.2f} (total)")

        # 3. SwiftF0 causal short windows (32, 48, 64 ms)
        best_ai = None
        for w_ms in (32, 48, 64):
            t_ai, f_ai, c_ai, ms_ai = run_swiftf0_causal(detector, sig, w_ms)
            rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, t_ai, np.where(c_ai >= 0.5, f_ai, 0.0))
            print(f"{f'SwiftF0 Causal ({w_ms} ms)':<28} | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}% | {ms_ai:9.3f}")
            if w_ms == 48:
                best_ai = (t_ai, f_ai, c_ai)

        # 4. Naive vs Three-Rule Guard Ablation (MPM 1024 + SwiftF0 48ms)
        t_dsp, f_dsp, _ = run_dsp(sig, 1024, HOP, "mpm")
        naive_f0, guarded_f0 = simulate_arbitration(t_dsp, f_dsp, *best_ai, onset_times)
        for label, f_out in (("Naive Switch (MPM+48ms)", naive_f0), ("Three-Rule Guard (MPM+48ms)", guarded_f0)):
            rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, t_dsp, f_out)
            print(f"{label:<28} | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}% | {'N/A':>11}")


if __name__ == "__main__":
    main()
    