"""Takes the last flicker out of the grade. The edit (graded minus ungraded picture, Lab) should follow the scene smoothly; where it jumps in single
pictures (a doubtful patch counted as lit skin in one picture and as water in the next, gear / skin, rock / water) it is pulled to the value it has at the
same place in the pictures around, found along the optical flow of the ungraded pictures. Only the edit is steadied, never the picture itself: no blending
of frames, no motion blur. Pixels whose edit is already steady stay bit for bit as they are.
   python -m pipeline.steady916 k n [--src crop] [--dst crop_s] [--frames a,b]"""
import argparse, time
import numpy as np, cv2
from .common import *
from . import plan as PL, alpha916 as AL, tested as TS
OW, OH = AL.OW, AL.OH; W, H = OW // 2, OH // 2; X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); _c = {}
SIDE, TS_, MATCH, TOL, LOW, HIGH = 8, .065, 8., 9., 1., 3.            # neighbours per side, their time constant (s), same-place test (Lab), outlier test (Lab), correction starts / is full (Lab)


def get(d, i):
    """(source Lab, edit, brightness for the flow) at half size"""
    if i not in _c:
        if len(_c) > 2 * SIDE + 3: _c.pop(next(iter(_c)))
        h = lambda x: cv2.GaussianBlur(TS.lab(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)), (0, 0), .8); r = AL.picture(i)[1]; s = h(r); _c[i] = (s, h(load16(WORK / d / f"{i:04d}.png")) - s, (np.clip(luma(cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)), 0, 1) ** .6 * 255).astype(np.uint8))
    return _c[i]


def neighbours(i, U):
    k = U.index(i); o = []
    for s in (-1, 1):
        for n in range(1, SIDE + 1):
            if not 0 <= k + s * n < len(U): break
            dt = abs(U[k + s * n] - i) / PL.FPS
            if n > 1 and dt > .145: break                      # at least one on each side, more only as far as they are close in time
            o.append((U[k + s * n], float(np.exp(-.5 * (dt / TS_) ** 2)) if n > 1 else max(float(np.exp(-.5 * (dt / TS_) ** 2)), .45)))
    return o


def correction(d, i, U):
    s, e, y = get(d, i); D, w = [e], [np.ones((H, W), np.float32)]; dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for j, wt in neighbours(i, U):
        sj, ej, yj = get(d, j); f = dis.calc(y, yj, None); r = lambda m: cv2.remap(m, X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(1e3,) * 3); q = np.exp(-((r(sj) - s) ** 2).sum(-1) / 2 / MATCH ** 2); D.append(np.where((q > .3)[..., None], r(ej), e)); w.append(wt * q * (q > .3))
    if len(D) < 3: return np.zeros((H, W, 3), np.float32)
    D, w = np.stack(D), np.stack(w); med = np.median(D, 0); full = TS.ss(3., 6., w.sum(0)); v = w * (full + (1 - full) * np.exp(-((D - med) ** 2).sum(-1) / 2 / TOL ** 2)) + 1e-6      # many neighbours: their mean (a lasting change is spread over ~0.1 s); few: outliers out
    c = (v[..., None] * D).sum(0) / v.sum(0)[..., None] - e; m = np.linalg.norm(cv2.GaussianBlur(c, (0, 0), 2.), axis=2); m = cv2.GaussianBlur(TS.ss(LOW, HIGH, m).astype(np.float32), (0, 0), 1.); return (c * m[..., None]).astype(np.float32)


def one(a, i, U):
    c = correction(a.src, i, U); p = WORK / a.src / f"{i:04d}.png"; q = WORK / a.dst / f"{i:04d}.png"; big = float((np.linalg.norm(c, axis=2) > 2).mean()); t = q.with_name(f"tmp{a.k}.png"); t.unlink(missing_ok=True)
    if np.abs(c).max() < .3: t.hardlink_to(p)
    else:
        g0 = TS.lab(load16(p)); g = g0 + cv2.resize(c, (OW, OH), interpolation=cv2.INTER_LINEAR); al = cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0)
        if al is not None and al.max() > 127:                              # the correction must not bring his warm colour out into the water next to him
            warm = (al < 12) & (g[..., 1:].min(-1) > -1.5) & (g[..., 1:].min(-1) > g0[..., 1:].min(-1) + .2); w = cv2.GaussianBlur(cv2.dilate(warm.astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), 2.)[..., None] if warm.any() else 0.; g = g + w * (g0 - g)
        save16(t, np.clip(cv2.cvtColor(g.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1))
    t.replace(q); s = q.with_name(f"{i:04d}_sharp.png"); s.unlink(missing_ok=True); s.hardlink_to(WORK / a.src / s.name); return big


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--src", default="crop"); ap.add_argument("--dst", default="crop_s"); ap.add_argument("--frames"); a = ap.parse_args(); cv2.setNumThreads(1); (WORK / a.dst).mkdir(exist_ok=True)
    U = [i for i in PL.used() if (WORK / a.src / f"{i:04d}.png").exists()]; fr = [int(v) for v in a.frames.split(",")] if a.frames else U; mine = np.array_split(np.array(fr, int), a.n)[a.k].tolist(); t0 = time.time(); R = []
    for c, i in enumerate(mine):
        R.append((one(a, i, U), i))
        if c % 25 == 0: print(f"[s{a.k}] {c + 1}/{len(mine)} {(time.time() - t0) / (c + 1):.1f}s/picture", flush=True)
    print(f"[s{a.k}] done {time.time() - t0:.0f}s, corrected share of the picture: mean {100 * np.mean([r[0] for r in R]):.2f} %, most {[(i, round(100 * b, 1)) for b, i in sorted(R, reverse=True)[:5]]}", flush=True)
