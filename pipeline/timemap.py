"""Speed ramp of the brief (tested.build) in SOURCE-FRAME units, written in the JSON format the other scripts read.
  out[j] = {u, v, s: [(a, b, frac)]}: frac 0 = picture a as it is, otherwise RIFE(a, b, frac); used = pictures to process;
  mean = pictures that are the linear-light mean of n-1, n, n+1 (stored under the centre frame n).
Two additions: 1x sections are shifted by at most one frame onto the parity that holds reference B / the distinct frames, and in sections
below 2.4x a duplicate written by the camera is replaced by RIFE between its nearest distinct neighbours. Synthetic frames are then placed for even time
steps (even).   python -m pipeline.timemap"""
import json
import numpy as np
from pathlib import Path
from . import tested as TS
W = Path(__file__).resolve().parents[1] / "work"
FPS = 60000 / 1001; T_END = 26.8
_c = {}


def _curve():
    if not _c:
        F = TS.build(FPS)[0]; _c["c"] = TS.curve(F); _c["F"] = F
    return _c["c"]


def speed(t, sect=None):
    a, v, _ = _curve(); return np.interp(t, a, v)


def out_time(t):
    """output seconds of a source time"""
    a, _, o = _curve(); return np.interp(t, a, o)


def build(dups=(), want=None, last=1608):
    F, x, sp, _ = TS.build(FPS); K = np.arange(len(x)); D = set(dups); A = want or {}
    ts = x / FPS; ks, ds = [0], [0.]                          # parity shifts of the 1x sections, blended through the ramps
    for a, b, s in TS.SECT:
        i = np.flatnonzero((ts >= a - 1e-6) & (ts <= b + 1e-6))
        if not len(i): continue
        d = 0.
        if s == 1:
            n = np.round(x[i]).astype(int); an = [q for q in A.values() if n[0] <= q <= n[-1]]
            bad = lambda z: sum((q + z) in D for q in n) + (5 * len(n) if an and (an[0] - n[0] - z) % 2 else 0)
            d = min((0, 1, -1), key=bad)
        ks += [i[0], i[-1]]; ds += [d, d]
    x = np.clip(x + np.interp(K, ks, ds), 0, last)
    distinct = lambda n: next(q for q in range(n, -1, -1) if q not in D)
    def nxt(n):
        q = n + 1
        while q in D: q += 1
        return min(q, last)
    out, mean = [], set()
    for u, s in zip(x, sp):
        n = int(round(u))
        if s >= 2.4: n = min(max(n, 1), last - 1); mean.add(n); smp = (n, n, 0.0)
        elif n not in D and (s >= .97 or abs(u - n) < .1): smp = (n, n, 0.0)
        else:                                                   # synthetic: between the distinct frames around the wanted time
            q = float(n) if s >= .97 or abs(u - n) < .1 else float(u); a = distinct(int(np.floor(q))); b = nxt(int(np.floor(q)) if np.floor(q) in D or a == int(np.floor(q)) else a); f = (q - a) / max(b - a, 1)
            smp = (a, a, 0.0) if f < .1 or b in D or b == a else ((b, b, 0.0) if f > .9 else (a, b, round(float(f), 3)))
        out.append(dict(u=round(float(u), 3), v=round(float(s), 3), s=[smp]))
    used = sorted({q for o in out for a, b, f in o["s"] for q in ((a,) if f == 0 else (a, b))}); clash = [n for n in mean if any(o["s"][0][:2] != (n, n) and n in o["s"][0][:2] or (o["s"][0] == (n, n, 0.0) and o["v"] < 2.4) for o in out)]
    return F, out, used, sorted(mean), clash


def even(out, fps=60000 / 1001):
    """last touch: synthetic frames sit inside their pair so that the time steps change as evenly as the real frames around them allow (rounding had left steps
    of 3, 2, 3 source frames in the pan at t 25). Real frames and the pictures used stay as they are -> frames that changed"""
    from scipy.optimize import lsq_linear
    n = len(out); a, b, f = (np.array([o["s"][0][c] for o in out], float) for c in range(3)); S = a + f * (b - a); u = np.array([o["u"] for o in out], float); syn = f > 0; k = np.flatnonzero(syn); D = np.diff(np.eye(n), 2, axis=0) / np.maximum(np.gradient(u)[1:-1], .4)[:, None]; m = .06 * (b - a)[k]
    S[k] = lsq_linear(D[:, k], -D[:, ~syn] @ S[~syn], bounds=(a[k] + m, b[k] - m)).x; new = (S - a) / np.maximum(b - a, 1); ch = [int(j) for j in k if abs(new[j] - f[j]) * (b[j] - a[j]) > .06]
    for j in ch: out[j]["s"] = [(*out[j]["s"][0][:2], round(float(new[j]), 4))]
    return ch


if __name__ == "__main__":
    D = np.load(W / "diff.npy"); dups = [int(i) for i in np.flatnonzero(D < .5)]; json.dump(dups, open(W / "dups.json", "w")); A = {int(k): v for k, v in json.loads((W / "anchors.json").read_text()).items()}
    F, out, used, mean, clash = build(dups, A); print("moved inside their pair:", even(out)); json.dump(dict(out=out, used=used, mean=mean), open(W / "timemap.json", "w"))
    u = np.array([o["u"] for o in out]); rife = [o for o in out if o["s"][0][2] > 0]; key = [tuple(o["s"][0]) for o in out]; rep = [j for j in range(1, len(key)) if key[j] == key[j - 1]]
    t = np.array(used) / FPS
    print(f"free speed {F:.2f}x | {len(out)} output frames | used pictures {len(used)}: t<20.2 {int((t < 20.2).sum())}, 3-frame means {len(mean)}, single {len(used) - len(mean)} | RIFE frames {len(rife)} | repeated outputs {rep} | clash {clash} | dups {len(dups)}")
    print("anchors in output:", {k: [j for j, o in enumerate(out) if o['s'][0] == (v, v, 0.0)] for k, v in A.items()}, "| last u", u[-1], "| step min/max", np.diff(u).min().round(2), np.diff(u).max().round(2), "| used dup pictures", sorted(set(used) & set(dups) - set(mean)))
    for a, b, s in TS.SECT: q = [o for o in out if a <= o["u"] / FPS <= b]; print(f"  {a}-{b}s {s or F:.2f}x: {len(q)} frames, RIFE {sum(o['s'][0][2] > 0 for o in q)}, u step {np.unique(np.diff([o['u'] for o in q]).round(2))[:6]}")
    print("dive on screen %.1f s of 20" % (np.sum(u / FPS < 20.2) / 30))
