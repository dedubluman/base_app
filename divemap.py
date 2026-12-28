import numpy as np
T0, T1 = .8, 17.24                                                     # source seconds used
SECT = [(.8, 1.05, .5), (1.2, 1.6, .5), (1.85, 2.9, .5), (3.6, 6.2, 1), (7.0, 12.4, None), (13.2, 14.2, 1), (14.8, 17.24, .5)]    # from s, to s, speed
def curve(F, n=26001):
    t = np.linspace(T0, T1, n); v = np.empty(n); S = [(a, b, s or F) for a, b, s in SECT]
    for k, (a, b, s) in enumerate(S):
        v[(t >= a) & (t <= b)] = s
        if k + 1 < len(S):
            a2, _, s2 = S[k + 1]; m = (t > b) & (t < a2); u = (t[m] - b) / (a2 - b); v[m] = s + (s2 - s) * u * u * (3 - 2 * u)
    return t, v, np.concatenate([[0], np.cumsum(.5 * (1 / v[1:] + 1 / v[:-1]) * np.diff(t))])      # source s, speed, output s
def build(fps, seconds=20.0, out=30):                                  # fps of MY source file -> 600 output frames in source-frame units
    lo, hi = .5, 12.0
    for _ in range(50):                                                # the one free speed makes the total exactly 20 s
        F = (lo + hi) / 2; lo, hi = (F, hi) if curve(F)[2][-1] > seconds else (lo, F)
    t, v, o = curve(F); N = int(seconds * out); K = np.arange(N); ts = np.interp(K * o[-1] / (N - 1), o, t); sp = np.interp(ts, t, v); x = ts * fps; off = np.full(N, np.nan)
    for a, b, s in SECT:                                               # lock constant-speed sections to the source grid, so real frames are used wherever they exist
        i = np.flatnonzero((ts >= a) & (ts <= b)); step = (s or F) * fps / out
        if s and abs(step * 4 - round(step * 4)) < .02: g = min(round(step * 4) / 4, 1); off[i] = round(x[i[0]] / g) * g + (i - i[0]) * step - x[i]
        else: off[i[len(i) // 2]] = 0
    k = np.flatnonzero(~np.isnan(off)); x = np.clip(x + np.interp(K, k, off[k]), T0 * fps, T1 * fps); fr = []
    for u in x:
        n = int(round(u)); fr.append(("real", n) if abs(u - n) < .1 else ("rife", int(u), int(u) + 1, round(float(u % 1), 3)))
    return F, x, sp, fr
