import time, numpy as np
from scipy.signal import resample_poly
from swift_f0 import SwiftF0
from verify_core_claims import synth_guitar_test_signal, apply_hard_clip, add_awgn

audio, _, _ = synth_guitar_test_signal(44100)
sig = add_awgn(apply_hard_clip(audio, 24.0), 10.0)
det = SwiftF0(threads=1, spin=False)

end = int(0.35 * 44100)
for win_ms in [64, 96, 128, 192, 256, 384]:
    chunk = sig[max(0, end - int(win_ms * 44.1)) : end]
    t0 = time.perf_counter()
    c16 = resample_poly(chunk, 160, 441).astype(np.float32)
    res = det.detect(c16, 16000, fmin=70.0, fmax=1200.0)
    ms = (time.perf_counter() - t0) * 1000.0
    n = len(res.pitch_hz)
    f_last = res.pitch_hz[-1] if n else 0
    c_last = res.confidence[-1] if n else 0
    f_m3 = res.pitch_hz[-4] if n >= 4 else 0
    c_m3 = res.confidence[-4] if n >= 4 else 0
    print(f"win={win_ms:3d}ms | frames={n:2d} | inf={ms:5.2f}ms | last(0ms): {f_last:6.1f}Hz (c={c_last:.2f}) | [-4](~48ms): {f_m3:6.1f}Hz (c={c_m3:.2f})")
