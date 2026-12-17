import numpy as np
import mirdata
from verify_core_claims_128 import (
    SR, HOP, FMIN, FMAX,
    apply_soft_tanh, apply_hard_clip, add_awgn,
    run_dsp, run_swiftf0_causal, eval_metrics
)
from swift_f0 import SwiftF0

ds = mirdata.initialize("guitarset", data_home=r"..\data\guitarset")
track = ds.track("00_BN1-129-Eb_solo")
audio, sr = track.audio_mic
assert sr == SR, f"Expected 44100 Hz, got {sr}"

# Build monophonic ground truth from the 6 hexaphonic string contours (keep frames with exactly 1 active string)
ref_t = np.arange(0, len(audio) / SR, 0.005)
string_freqs = []
for s_idx, pc in track.pitch_contours.items():
    f_interp = np.interp(ref_t, pc.times, pc.frequencies, left=0.0, right=0.0)
    string_freqs.append(f_interp)
stacked = np.vstack(string_freqs)
active_count = np.sum(stacked > 0, axis=0)
ref_f0 = np.where(active_count == 1, np.max(stacked, axis=0), 0.0)

# Extract note onset times from all strings
onset_times = sorted([
    float(iv[0])
    for n_data in track.notes.values()
    for iv in n_data.intervals
])

def arbitrate_with_thresh(dsp_t, dsp_f0, ai_t, ai_f0, ai_conf, onsets, conf_thresh):
    ai_f = np.interp(dsp_t, ai_t, ai_f0, left=0.0, right=ai_f0[-1])
    ai_c = np.interp(dsp_t, ai_t, ai_conf, left=0.0, right=ai_conf[-1])
    out = np.copy(dsp_f0)
    consec_ok = 0
    onset_ptr = 0
    last_onset = -1.0
    for i, t in enumerate(dsp_t):
        while onset_ptr < len(onsets) and onsets[onset_ptr] <= t:
            last_onset = onsets[onset_ptr]
            consec_ok = 0
            onset_ptr += 1
        if (t - last_onset) < 0.025:
            continue
        f_dsp, f_ai, c_ai = dsp_f0[i], ai_f[i], ai_c[i]
        if f_ai <= 0:
            consec_ok = 0
            continue
        consec_ok = consec_ok + 1 if c_ai > conf_thresh else 0
        if consec_ok < 2:
            continue
        if f_dsp <= 0:
            out[i] = f_ai
        else:
            ratio = f_ai / f_dsp
            if any(abs(1200.0 * np.log2(ratio / m)) <= 50.0 for m in (2.0, 0.5, 0.25)):
                out[i] = f_ai
    return out

conditions = {
    "Clean": audio,
    "Soft +12dB": apply_soft_tanh(audio, 12.0),
    "Hard +24dB + 10dB SNR": add_awgn(apply_hard_clip(audio, 24.0), 10.0),
    "Hard +24dB + 0dB SNR": add_awgn(apply_hard_clip(audio, 24.0), 0.0),
}

det = SwiftF0(threads=1, spin=False)

for cname, sig in conditions.items():
    print(f"\n=== GuitarSet 00_BN1-129-Eb_solo | {cname} ===")
    print(f"{'Method':<30} | {'RPA':>6} | {'RCA':>6} | {'GPE':>6} | {'OctErr':>6}")
    print("-" * 66)

    t_m1, f_m1, _ = run_dsp(sig, 1024, HOP, "mpm")
    t_m2, f_m2, _ = run_dsp(sig, 2048, HOP, "mpm")
    for lbl, tt, ff in [("MPM (win=1024)", t_m1, f_m1), ("MPM (win=2048)", t_m2, f_m2)]:
        rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, tt, ff)
        print(f"{lbl:<30} | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}%")

    t_ai, f_ai, c_ai, _ = run_swiftf0_causal(det, sig, 128)
    rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, t_ai, np.where(c_ai >= 0.5, f_ai, 0.0))
    print(f"{'SwiftF0 Causal (128ms [-4])':<30} | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}%")

    ai_f_i = np.interp(t_m1, t_ai, f_ai, left=0.0, right=f_ai[-1])
    ai_c_i = np.interp(t_m1, t_ai, c_ai, left=0.0, right=c_ai[-1])
    naive = np.where((ai_c_i >= 0.5) & (ai_f_i > 0), ai_f_i, f_m1)
    rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, t_m1, naive)
    print(f"{'Naive Switch (MPM+128ms)':<30} | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}%")

    for cth in (0.55, 0.65, 0.75):
        guarded = arbitrate_with_thresh(t_m1, f_m1, t_ai, f_ai, c_ai, onset_times, cth)
        rpa, rca, gpe, oct_e = eval_metrics(ref_t, ref_f0, t_m1, guarded)
        print(f"{f'Three-Rule Guard (c>{cth:.2f})':<30} | {rpa*100:5.1f}% | {rca*100:5.1f}% | {gpe*100:5.1f}% | {oct_e*100:5.1f}%")
