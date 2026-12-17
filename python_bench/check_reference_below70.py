"""Read-only check: where do the voiced reference frames below 70 Hz come from?

Rebuilds the 5 ms reference exactly as thesis_recheck.guitarset_track_data does
(same interpolation, same eligibility rule), then inspects the raw GuitarSet
contour samples on both sides of every reference frame below 70 Hz.
Nothing in the project is written or modified.
"""
import csv
import sys
from collections import Counter

import numpy as np
import mirdata

data_home, audit_csv = sys.argv[1], sys.argv[2]
SR = 44100
tracks = [r["track"] for r in csv.DictReader(open(audit_csv))]
ds = mirdata.initialize("guitarset", data_home=data_home)

tot_voiced = tot_low = 0
causes = Counter()
raw_low_samples = raw_samples = 0
examples = []
for tid in tracks:
    tr = ds.track(tid)
    audio, sr = tr.audio_mic
    assert sr == SR
    ref_t = np.arange(0.0, len(audio) / SR, 0.005)
    contour_map, stack, raw = {}, [], {}
    for s, pc in tr.pitch_contours.items():
        if pc is None:
            f = np.zeros_like(ref_t)
        else:
            f = np.interp(ref_t, pc.times, pc.frequencies, left=0.0, right=0.0)
            raw[s] = (np.asarray(pc.times), np.asarray(pc.frequencies))
            fr = np.asarray(pc.frequencies)
            raw_samples += fr.size
            raw_low_samples += int(np.sum((fr > 0) & (fr < 70)))
        contour_map[s] = f
        stack.append(f)
    stacked = np.vstack(stack)
    active = np.sum(stacked > 0.0, axis=0)
    mono = np.where(active == 1, np.max(stacked, axis=0), 0.0)
    eligible = np.zeros_like(ref_t, dtype=bool)
    for s, nd in tr.notes.items():
        if nd is None:
            continue
        sp = contour_map.get(s, np.zeros_like(ref_t))
        for iv, _ in zip(nd.intervals, nd.pitches):
            a, b = float(iv[0]), float(iv[1])
            if b - a < 0.150:
                continue
            inn = (ref_t >= a) & (ref_t < b)
            n = int(inn.sum())
            if n == 0:
                continue
            valid = inn & (active == 1) & (sp > 0.0)
            if valid.sum() / n < 0.80:
                continue
            eligible |= valid
    ref = np.where(eligible, mono, 0.0)
    tot_voiced += int(np.sum(ref > 0))
    low_idx = np.where((ref > 0) & (ref < 70))[0]
    tot_low += low_idx.size
    for i in low_idx:
        # the string that supplies this frame is the only active one
        s = [k for k in contour_map if contour_map[k][i] > 0][0]
        t, f = raw[s]
        j = np.searchsorted(t, ref_t[i])  # t[j-1] <= ref_t[i] < t[j]
        left = f[j - 1] if j - 1 >= 0 else None
        right = f[j] if j < len(f) else None
        exact = j - 1 >= 0 and abs(t[j - 1] - ref_t[i]) < 1e-9
        if exact and 0 < left < 70:
            cause = "raw sample itself below 70 Hz"
        elif (left is not None and left <= 0) or (right is not None and right <= 0):
            cause = "interpolation between a voiced sample and a 0 Hz sample"
        elif left is not None and right is not None and left < 70 and right < 70:
            cause = "both raw neighbours below 70 Hz"
        else:
            cause = "other"
        causes[cause] += 1
        if len(examples) < 6:
            examples.append((tid, s, round(ref_t[i], 3), round(ref[i], 1), left, right))

print("tracks", len(tracks))
print("voiced reference frames", tot_voiced)
print("frames below 70 Hz", tot_low, f"({100 * tot_low / tot_voiced:.2f}%)")
for c, n in causes.most_common():
    print(f"  {c}: {n}")
print("raw contour samples", raw_samples, "of which 0 < f < 70 Hz:", raw_low_samples)
print("examples (track, string, time, ref Hz, raw left Hz, raw right Hz):")
for e in examples:
    print("  ", e)
