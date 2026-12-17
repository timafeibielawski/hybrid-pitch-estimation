import numpy as np, mirdata
from swift_f0 import SwiftF0
from verify_core_claims_128 import (
    SR, HOP, FMIN, FMAX, parabolic_interp,
    apply_soft_tanh, apply_hard_clip, add_awgn,
    run_swiftf0_causal, eval_metrics
)

def mpm_with_clarity(x):
    n = len(x)
    tau_min, tau_max = max(2, int(SR / FMAX)), min(n // 2, int(SR / FMIN))
    fft_len = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(x, n=fft_len)
    acf = np.fft.irfft(X * np.conj(X), n=fft_len)[:n]
    csum = np.concatenate(([0.0], np.cumsum(x ** 2)))
    taus = np.arange(tau_max + 1)
    m = csum[n - taus] + (csum[n] - csum[taus])
    nsdf = 2.0 * acf[: tau_max + 1] / (m + 1e-12)
    pos = np.where(nsdf[:tau_min] < 0)[0]
    start = pos[-1] if len(pos) > 0 else tau_min
    sub = nsdf[start:]
    if len(sub) < 3:
        return 0.0, 0.0
    lmax = np.where((sub[1:-1] > sub[:-2]) & (sub[1:-1] >= sub[2:]) & (sub[1:-1] > 0.2))[0] + 1
    if len(lmax) == 0:
        return 0.0, 0.0
    pvals = sub[lmax]
    chosen = lmax[np.argmax(pvals >= 0.85 * np.max(pvals))] + start
    if chosen < tau_min:
        return 0.0, 0.0
    return float(SR / parabolic_interp(nsdf, chosen)), float(nsdf[chosen])

ds = mirdata.initialize("guitarset", data_home=r"..\data\guitarset")
track = ds.track("00_BN1-129-Eb_solo")
audio, _ = track.audio_mic

ref_t = np.arange(0, len(audio) / SR, 0.005)
stacked = np.vstack([np.interp(ref_t, pc.times, pc.frequencies, left=0.0, right=0.0) for pc in track.pitch_contours.values()])
ref_f0 = np.where(np.sum(stacked > 0, axis=0) == 1, np.max(stacked, axis=0), 0.0)
onsets = sorted([float(iv[0]) for nd in track.notes.values() for iv in nd.intervals])

det = SwiftF0(threads=1, spin=False)
for cname, sig in [
    ("Clean", audio),
    ("Soft +12dB", apply_soft_tanh(audio, 12.0)),
    ("Hard +24dB + 10dB SNR", add_awgn(apply_hard_clip(audio, 24.0), 10.0)),
    ("Hard +24dB + 0dB SNR", add_awgn(apply_hard_clip(audio, 24.0), 0.0)),
]:
    t_dsp, f_dsp, c_dsp = [], [], []
    for s in range(0, len(sig) - 1024 + 1, HOP):
        f0, cl = mpm_with_clarity(sig[s : s + 1024])
        t_dsp.append((s + 1024) / SR); f_dsp.append(f0); c_dsp.append(cl)
    t_dsp, f_dsp, c_dsp = np.array(t_dsp), np.array(f_dsp), np.array(c_dsp)

    t_ai, f_ai, conf_ai, _ = run_swiftf0_causal(det, sig, 128)
    ai_f = np.interp(t_dsp, t_ai, f_ai, left=0.0, right=f_ai[-1])
    ai_c = np.interp(t_dsp, t_ai, conf_ai, left=0.0, right=conf_ai[-1])

    out_strict, out_clarity = np.copy(f_dsp), np.copy(f_dsp)
    consec, ptr, last_on = 0, 0, -1.0
    for i, t in enumerate(t_dsp):
        while ptr < len(onsets) and onsets[ptr] <= t:
            last_on = onsets[ptr]; consec = 0; ptr += 1
        if (t - last_on) < 0.025 or ai_f[i] <= 0:
            if ai_f[i] <= 0: consec = 0
            continue
        consec = consec + 1 if ai_c[i] > 0.65 else 0
        if consec < 2: continue
        is_oct = f_dsp[i] <= 0 or any(abs(1200.0 * np.log2((ai_f[i] / f_dsp[i]) / m)) <= 50.0 for m in (2.0, 0.5, 0.25))
        if is_oct:
            out_strict[i] = ai_f[i]
        if is_oct or c_dsp[i] < 0.70:
            out_clarity[i] = ai_f[i]

    print(f"\n=== {cname} ===")
    for lbl, ff in [("Strict 3-Rule (c>0.65)", out_strict), ("+ Clarity Gate (nsdf<0.70)", out_clarity)]:
        rpa, _, gpe, oct_e = eval_metrics(ref_t, ref_f0, t_dsp, ff)
        print(f"{lbl:<28} | RPA={rpa*100:5.1f}% | GPE={gpe*100:5.1f}% | OctErr={oct_e*100:5.1f}%")
