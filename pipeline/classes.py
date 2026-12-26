"""Three classes inside the diver: skin, white shorts, dark gear (hair, mask strap, snorkel, shoes, watch).  Source colour decides (dark gear L* low, shorts b* low), SAM's part masks of THAT frame
vote where colour is ambiguous.  The two thresholds follow the frame's own clusters (haze shifts them) and only they are smoothed over time, never a mask.
  -> work/cls/NNNN.png (ROI size; R = gear, G = shorts, 8 bit)       python -m pipeline.classes --stats k n | --run k n [--frames ..] | --show"""
import argparse, json
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from .common import *
from . import plan as PL, masks as MK
from .bglook import lab
GEAR = ["shoe", "snorkel mask", "snorkel", "hair", "wristwatch"]; OUT = WORK / "cls"; CUT = np.array([36.0, -23.0])


def valley(v, lo, hi, w):
    """emptiest value between two clusters"""
    if hi - lo < 1.5: return .5 * (lo + hi)
    e = np.arange(lo, hi + w / 2, w / 2); d = np.array([((v > c - w) & (v < c + w)).sum() for c in e], float); d = d + 1e-3 * d.max() * np.abs(e - .5 * (lo + hi)) / (hi - lo); return float(e[d <= d.min() * 1.1 + 1].mean())


def stats(i):
    z = MK.load(i); r = PL.roi(i); sm = MK.sam_mask(i, z)
    if sm is None: return None
    ys, xs = np.nonzero(sm > .5); q = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; L = lab(cv2.GaussianBlur(load16(WORK / "roi" / f"{i:04d}.png")[q], (0, 0), 1.0)); m = cv2.erode((sm[q] > .5).astype(np.uint8), MK.ELL(5)) > 0; P = MK.parts(i, z); v = L[m]; g = v[:, 0] < 37
    if g.sum() < 200: return None
    Lg = np.median(v[g, 0]); body = v[~g]; Ls = np.percentile(body[:, 0], 8); TL = valley(v[:, 0], Lg + 1.5, max(Ls, Lg + 4), 1.0); S = lambda n: (P[n][0][q] > .5) & m & (L[..., 0] > TL + 3) if P[n][0] is not None and len(P[n][1]) and P[n][1].max() > .3 else None
    k, h = S("skin"), S("shorts"); b = body[body[:, 0] > TL + 8, 2]; bs = np.median(L[k][:, 2]) if k is not None and k.sum() > 400 else np.percentile(b, 80); bh = np.median(L[h][:, 2]) if h is not None and h.sum() > 400 else np.percentile(b, 8); return [float(TL), valley(b, bh + 1, bs - 1, 1.0) if bs - bh > 5 else float("nan"), float(Lg), float(bs), float(bh), float(np.median(L[k][:, 0])) if k is not None and k.sum() > 400 else float("nan")]


def thresholds(frames=None):
    R = {}
    for p in WORK.glob("cls_stats_*.json"): R.update({int(k): v for k, v in json.loads(p.read_text()).items()})
    fr = np.array(sorted(R)); v = np.array([R[i] for i in fr], float); T = {}
    for i in frames if frames is not None else PL.used():
        o = []
        for c in (0, 1): ok = np.isfinite(v[:, c]); d = np.abs(fr[ok] - i); w = np.exp(-.5 * (d / 9.0) ** 2) + 1e-9 / (1 + d); a, y = np.argsort(v[ok, c]), v[ok, c]; cw = np.cumsum(w[a]); s = y[a][np.searchsorted(cw, .5 * cw[-1])]; k = np.abs(y - s) < 4; o.append(float((w * k * y).sum() / (w * k).sum()))
        T[i] = o
    return T, fr, v


def classify(i, T, roi=None, z=None):
    """-> gear, shorts probabilities (ROI floats)"""
    z = z or MK.load(i); r = PL.roi(i); L = lab(cv2.GaussianBlur(load16(WORK / "roi" / f"{i:04d}.png") if roi is None else roi, (0, 0), 1.0)); P = MK.parts(i, z); big = (MK.combine(z) > 127).sum(); tl, tb = T
    def vote(names, cap):
        o = 0
        for n in names:
            m, sc = P[n]
            if m is None or not len(np.atleast_1d(sc)) or np.max(sc) < .35 or (z[f"p{MK.PARTS.index(n)}"] > 127).sum() / max(big, 1) > cap: continue
            o = np.maximum(o, m * float(np.clip((np.max(sc) - .25) / .35, .2, 1)))
        return o
    c = lambda x: np.clip(x, -4, 4); vg, vh, vs = vote(GEAR, .3), vote(["shorts"], .5), vote(["skin"], .9); eg = c((tl - L[..., 0]) / 1.2) + 2.2 * vg - 1.6 * vs - 1.6 * vh; eh = np.minimum(c((tb - L[..., 2]) / 1.0), c((L[..., 0] - tl - 7) / 1.5)) + 2.6 * vh - 2.0 * vs - 1.0 * vg; e = np.exp(1.4 * np.stack([np.zeros_like(eg), eg, eh])); e /= e.sum(0); g = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), .8); G, H = g(e[1]), g(e[2]); bp = WORK / "bridge" / f"{i:04d}.png"
    if bp.exists(): G = G * (1 - cv2.imread(str(bp), 0) / 255. * np.clip((L[..., 0] - tl - 1.5) / 1.5, 0, 1)).astype(np.float32)      # ankle between shoe and leg: skin unless as dark as the shoe
    if 120 <= i <= 272 and P["shoe"][0] is not None: G = G * (1 - cv2.dilate((P["shoe"][0] > .3).astype(np.uint8), MK.ELL(12)) * np.clip((L[..., 0] - tl - .5) / 1.5, 0, 1)).astype(np.float32)      # an ankle as bright as the sand is not the shoe
    return hem(i, L, G, H)


def hem(i, L, G, H, near=70):
    """t 11-11.8: the hem of the shorts at the left (bluer and less green than his skin of the same brightness) fell between the two thresholds and got the skin look: a see-through lilac film.
    Colour beside the line of his skin, only where it touches the shorts of the same frame"""
    t = float(np.clip(min((i - 327) / 4, (355 - i) / 4), 0, 1))
    if t <= 0: return G, H
    l, a, b = np.moveaxis(L, -1, 0); sc = (a + 25 + .28 * (l - 55)) - (b + 14.5 + .25 * np.maximum(l - 55, 0)); q = np.clip((sc - 2.8) / 1.4, 0, 1) * np.clip((l - 47) / 2, 0, 1) * (1 - G); S = (H > .5).astype(np.uint8); n, lb, st, _ = cv2.connectedComponentsWithStats(S)
    S = np.isin(lb, [k for k in range(1, n) if st[k, 4] > 800]).astype(np.uint8)
    if not S.any(): return G, H
    d = cv2.distanceTransform(S ^ 1, cv2.DIST_L2, 5); w = (((q > .5) | (S > 0)) & (d < near)).astype(np.uint8); w = cv2.morphologyEx(w, cv2.MORPH_CLOSE, MK.ELL(2)); n, lb, st, _ = cv2.connectedComponentsWithStats(w); keep = np.isin(lb, np.unique(lb[(S > 0) & (w > 0)])) & (lb > 0)
    q = np.where(cv2.dilate(keep.astype(np.uint8), MK.ELL(2)) > 0, q, 0) * np.clip((near - d) / 15, 0, 1); q = cv2.GaussianBlur(q.astype(np.float32), (0, 0), 1.0) * t; return G, np.maximum(H, q * (1 - G))


def patch(R):
    """--frames: new values for some frames; all other frames keep theirs (everything ends up in the file of k, the other files give up these frames)"""
    A = {}
    for p in sorted(WORK.glob("cls_stats_*.json")): q = json.loads(p.read_text()); A.update({int(i): v for i, v in q.items()}); p.unlink()
    A.update(R); return A


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stats", nargs=2, type=int); ap.add_argument("--run", nargs=2, type=int); ap.add_argument("--show", action="store_true"); ap.add_argument("--frames"); a = ap.parse_args(); cv2.setNumThreads(1); U = [int(v) for v in a.frames.split(",")] if a.frames else PL.used()
    if a.stats: k, n = a.stats; R = {i: s for i in U[k::n] if (WORK / "sam" / f"{i:04d}.npz").exists() for s in [stats(i)] if s}; R = patch(R) if a.frames else R; (WORK / f"cls_stats_{k}.json").write_text(json.dumps(R)); print("class stats", k, len(R))
    if a.show: T, fr, v = thresholds(); [print(int(i), "t%.1f" % (i / PL.FPS), v[j].round(1).tolist(), "->", np.round(T[int(i)], 1).tolist() if int(i) in T else "") for j, i in enumerate(fr) if j % max(len(fr) // 24, 1) == 0]
    if a.run:
        k, n = a.run; OUT.mkdir(exist_ok=True); T, _, _ = thresholds(U)
        for i in U[k::n]: f = WORK / "fg" / f"{i:04d}.png"; g, h = classify(i, T[i], load16(f) if f.exists() else None); cv2.imwrite(str(OUT / f"{i:04d}.png"), (np.dstack([np.zeros_like(g), h, g]).clip(0, 1) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        print("classes", k, "done")
