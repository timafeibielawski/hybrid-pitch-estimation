"""Independent check of phase6 simulate(): brute-force tick simulation, plus analytic saturation."""
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(__import__("pathlib").Path(__file__).parent))
import phase6_governor_sim as p
F, C, H = p.F_MS, p.C_MS, p.HOP_MS
TICK = 0.001  # ms

def brute(req, k, Lc, n_frames=150):
    """Tick-level: worker runs only in the free tail of each frame; FIFO; fixed k only."""
    T = int(n_frames * F / TICK)
    adm = [i for i in range(len(req)) if i % k == 0]
    comp = {}
    queue = []  # (index, remaining)
    nxt = 0
    t_i = 0
    # process time in ticks, vectorised per frame for speed
    t = 0.0
    f = 0
    while f < n_frames and (nxt < len(adm) or queue):
        fs = f * F
        t = max(t, fs)
        busy_end = fs + Lc * F
        frame_end = fs + F
        # step tick by tick within free window only
        tt = max(t, busy_end)
        while tt < frame_end - 1e-12:
            while nxt < len(adm) and req[adm[nxt]] <= tt + 1e-12:
                queue.append([adm[nxt], C]); nxt += 1
            if not queue:
                # jump to next arrival or frame end
                na = req[adm[nxt]] if nxt < len(adm) else math.inf
                if na >= frame_end: break
                tt = max(tt, na); continue
            step = min(frame_end - tt, queue[0][1])
            queue[0][1] -= step; tt += step
            if queue[0][1] <= 1e-9:
                comp[queue[0][0]] = tt; queue.pop(0)
        # enqueue arrivals during busy part already handled at next window start
        while nxt < len(adm) and req[adm[nxt]] < frame_end:
            queue.append([adm[nxt], C]); nxt += 1
        f += 1
        t = f * F
    return adm, comp

rng = np.random.default_rng(1)
req = 64.0 + np.arange(200) * H   # buffer ends one hop apart
worst = 0.0
for Lc in (0.0, 0.25, 0.5, 0.75, 0.8, 0.9):
    for k in (1, 2, 4):
        adm, comp = brute(req, k, Lc)
        a, c, _ = p.simulate(req, f"k{k}", lambda f, Lc=Lc: Lc, 1e9)
        for i in adm:
            if i in comp:
                worst = max(worst, abs(comp[i] - c[i]))
        print(f"L={Lc:.2f} k={k}: brute completed {len(comp)}/{len(adm)}  max|diff|={max((abs(comp[i]-c[i]) for i in comp), default=0):.4f} ms")
print("WORST", worst)

# governor admission rule, re-implemented independently (design §4): admit at a hop only if
# L*F + (admitted in this frame + 1)*c <= F and at most 1 admitted request is still incomplete
def finish(start, Lc):
    """Completion time of c ms of work that may only use the free tail of each frame."""
    f = math.floor(start / F)
    t, left = start, C
    while True:
        lo = f * F + Lc * F
        hi = (f + 1) * F
        t = max(t, lo)
        if t < hi:
            take = min(left, hi - t)
            t += take; left -= take
            if left <= 1e-12:
                return t
        f += 1

gov_bad = 0
for Lc in (0.0, 0.25, 0.5, 0.75, 0.85, 0.9, 0.95):
    adm, done, per, free_at = [], [], {}, 0.0
    for i, r in enumerate(req):
        live = sum(1 for d in done if d > r)
        f = math.floor(r / F)
        if Lc * F + (per.get(f, 0) + 1) * C <= F + 1e-9 and live <= 1:
            per[f] = per.get(f, 0) + 1
            free_at = finish(max(r, free_at), Lc)
            adm.append(i); done.append(free_at)
    a, c, _ = p.simulate(req, "governor", lambda f, Lc=Lc: Lc, 1e9)
    same = list(np.flatnonzero(a)) == adm and np.allclose(c[adm], done, atol=1e-9)
    gov_bad += not same
    print(f"governor L={Lc:.2f}: admitted {len(adm)}/{len(req)}  identical={same}")
print("GOVERNOR MISMATCHES", gov_bad)

# analytic saturation loads: (1 - L) * F < (hops per frame / k) * c
hops_per_frame = F / H
for k in (1, 2, 4, 8):
    print(f"k{k}: analytic saturation at L > {100 * (1 - hops_per_frame / k * C / F):.2f}%")
