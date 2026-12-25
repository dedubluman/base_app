"""Speed ramp as a list of output frames in SOURCE-FRAME units (source 29.97 fps, output 30 fps).
Constant-speed sections are snapped to the source grid (1x -> integers, 0.5x -> half-integers), so every real source
frame is used where one exists; the sub-frame offsets are absorbed inside the smoothstep transitions.
Each output frame = list of samples (i0, i1, frac): RIFE(i0, i1, frac) or a real frame (frac 0); fast frames (>= 2.5x)
average NB samples over a 180-degree shutter.  -> work/timemap.json"""
import json, sys
import numpy as np
from pathlib import Path
W = Path(__file__).resolve().parents[1] / "work"
FPS = 30000 / 1001; T_END = 423 / FPS; NB = 7
SECT = [(0, .4, 1), (.9, 4.1, 2), (4.6, 5.4, .5), (5.9, 8.3, 2), (8.8, 9.7, .5), (10.2, 12.0, 2), (12.5, T_END, .5)]


def speed(t, sect=SECT):
    v = np.empty_like(t); s = lambda x: x * x * (3 - 2 * x)
    for k, (a, b, sp) in enumerate(sect):
        v[(t >= a) & (t <= b)] = sp
        if k + 1 < len(sect):
            a2, _, sp2 = sect[k + 1]; m = (t > b) & (t < a2); v[m] = sp + (sp2 - sp) * s((t[m] - b) / (a2 - b))
    return v


def build(sect=SECT):
    t = np.minimum(np.arange(0, T_END + 1e-9, 1e-4), T_END); v = speed(t, sect)
    k_of_t = np.concatenate([[0], np.cumsum(.5 * (1 / v[1:] + 1 / v[:-1]) * np.diff(t))]) * 30
    K = int(np.floor(k_of_t[-1])) + 1
    tk = np.interp(np.arange(K), k_of_t, t); u = tk * FPS; vk = speed(tk, sect)
    off = np.full(K, np.nan)
    for a, b, sp in sect:
        idx = np.flatnonzero((tk >= a) & (tk <= b))
        g = {.5: .5, 4.5: .5}.get(sp, 1.0) if sp not in (.7,) else .1
        m = 0 if a == 0 else (len(idx) - 1 if b >= T_END else len(idx) // 2)                # first output frame = A (0), last one = C (423)
        u0 = 0.0 if a == 0 else (T_END * FPS if b >= T_END else np.round(u[idx[m]] / g) * g); tgt = u0 + (idx - idx[m]) * sp
        off[idx] = tgt - u[idx]
    ok = np.flatnonzero(~np.isnan(off)); off = np.interp(np.arange(K), ok, off[ok]); u = np.clip(u + off, 0, round(T_END * FPS))
    out = []
    for uk, sp in zip(u, vk):
        if sp >= 2.5:
            half = sp / 4                                   # 180 deg: window = speed / 2 source frames
            if True:                                        # two real frames, 2 apart (3x window = 1.5, 4.5x window = 2.25 clipped to 2)
                i = int(np.clip(round(uk) - 1, 0, 421)); fr = [i, i + 2]
            else:                                           # three consecutive real frames
                c = int(np.clip(round(uk), 1, 422)); fr = [c - 1, c, c + 1]
            smp = []
            for x in np.linspace(-half, half, NB):
                p = float(np.clip(uk + x, fr[0], fr[-1])); j = int(np.clip(np.searchsorted(fr, p, side="right") - 1, 0, len(fr) - 2))
                smp.append((fr[j], fr[j + 1], round((p - fr[j]) / (fr[j + 1] - fr[j]), 3)))
        else:
            i = int(np.floor(uk + 1e-6)); f = float(uk - i)
            f = 0.0 if f < .04 else (1.0 if f > .96 else round(f, 3))
            smp = [(i + 1, i + 1, 0.0)] if f == 1.0 else ([(i, i, 0.0)] if f == 0 else [(i, i + 1, f)])
        out.append(dict(u=round(float(uk), 3), v=round(float(sp), 3), s=smp))
    used = sorted({q for o in out for a, b, f in o["s"] for q in ((a,) if f == 0 else ((b,) if f == 1 else (a, b)))})
    return out, used


if __name__ == "__main__":
    out, used = build(); json.dump(dict(out=out, used=used), open(W / "timemap.json", "w"))
    u = np.array([o["u"] for o in out]); d = np.diff(u); real = sum(len(o["s"]) == 1 and o["s"][0][2] == 0 for o in out)
    rife = sum(1 for o in out for s in o["s"] if 0 < s[2] < 1)
    print("output frames", len(out), "%.2fs" % (len(out) / 30), "| used source frames", len(used), "| real", real, "| single RIFE", sum(len(o["s"]) == 1 and o["s"][0][2] > 0 for o in out), "| RIFE calls", rife, "| blurred", sum(len(o["s"]) > 1 for o in out))
    print("min/max step", d.min().round(3), d.max().round(3), "max |d2|", np.abs(np.diff(d)).max().round(3), "last u", u[-1])
    for a, b, sp in SECT: print((a, b, sp), "used", sum(a <= q / FPS <= b for q in used), end="; ")
    print()
