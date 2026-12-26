"""Exact edge.  Inside +-6 px of the matte's 0.5 contour, where the clean plate is known: alpha = clip((I - P).(F - P) / |F - P|^2, 0, 1) in Lab
(I = this pixel, P = clean plate, F = his own colour 6-10 px further inside); where |F - P| < 3 the matte stays.  Colour and plate never touch the interior.
Also writes his un-mixed colour (F at the edge, the pixel itself inside).      work/matte_al/NNNN.png -> work/alpha/NNNN.png + work/fg/NNNN.npz
   python -m pipeline.edge k n [--frames ..]"""
import argparse, json, time
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from .common import *
from . import plan as PL, masks as MK, plates as PT, extract as EX
from .bglook import lab, unlab
BAND, KMIN = 6, 5; ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); g = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)


def places(kind, i): f = WORK / "plate_fix.json"; return json.loads(f.read_text())[kind].get(str(i)) if f.exists() else None


def unstone(i, P, r):
    """t 6.6-6.9: a white stone on the seabed that his fingertip covers; the plate shows it and it became a white rim at the finger -> the sand around it"""
    c = places("stone", i)
    if c is None: return P
    u, v, h = int(c[0] - r[0]), int(c[1] - r[1]), 46; q = np.s_[max(v - h, 0):v + h, max(u - h, 0):u + h]; W = P[q]; L = lab(W)[..., 0]; b = cv2.dilate(((L > np.median(L) + 1.5)).astype(np.uint8), MK.ELL(4)); w = 1 - b.astype(np.float32); n = g(w, 12) + 1e-4; F = np.dstack([g(W[..., j] * w, 12) / n for j in range(3)]); m = g(b, 1.5)[..., None]; P = P.copy(); P[q] = W * (1 - m) + F * m; return P


def plate_rgb(i):
    """clean plate on the ROI grid (float RGB) and where it is known"""
    r, (Y, U, V), n = PT.load("plate", i); assert r == PL.roi(i); return unstone(i, EX.up_rgb(Y, U, V), r), cv2.resize((n >= KMIN).astype(np.uint8), (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


HAZE, HZ0, NB, SG_, SOFT, BANDZ, HALF = True, 364, 2, 5, .4, 14, .42


def inner(I, m):
    """his colour 6-10 px inside the contour, carried outwards to every pixel of the band: colour around the nearest core pixel (thin parts: their own centre line)"""
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); mx = cv2.dilate(d, MK.ELL(9)); core = (d >= 6) | ((d >= .75 * mx) & (d >= 2.0)); w = (core & (d <= 14)).astype(np.float32) + 1e-6 * core; s = g(w, 2.2) + 1e-7; J = np.dstack([g(I[..., c] * w, 2.2) / s for c in range(3)]); lb = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    idx = np.zeros(lb.max() + 1, np.int64); ys, xs = np.nonzero(core); idx[lb[ys, xs]] = ys * I.shape[1] + xs; F = J.reshape(-1, 3)[idx[lb]]; return np.dstack([g(F[..., c], 1.5) for c in range(3)]), d


def gap(i):
    """difference to the clean plate (Lab) on the ROI grid of frame i, and where it can be trusted"""
    P, k = plate_rgb(i); D = lab(load16(WORK / "roi" / f"{i:04d}.png")) - lab(P); return D, k & (np.sqrt((D * D).sum(-1)) < 9)


def drift(i, j, core, q):
    """where the pixels of the window q of frame i lie in frame j if they move with his body: optical flow of the skin inside `core`, averaged over ~20 px and carried outwards across the edge -> (X, Y, weight)"""
    a, b = [np.clip((g(luma(load16(WORK / "roi" / f"{k:04d}.png")), 1) * 255 - 85) * 3.2, 0, 255).astype(np.uint8) for k in (i, j)]; r, t = PL.roi(i), PL.roi(j); H, W = a.shape; dx, dy = r[0] - t[0], r[1] - t[1]; f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, cv2.warpAffine(b, np.array([[1, 0, dx], [0, 1, dy]], float), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), None)[q]
    w = core.astype(np.float32); n = g(w, 20); F = [g(cv2.medianBlur(np.ascontiguousarray(f[..., c]), 5) * w, 20) / np.maximum(n, 1e-3) for c in (0, 1)]; X, Y = np.meshgrid(np.arange(q[1].start, q[1].stop, dtype=np.float32), np.arange(q[0].start, q[0].stop, dtype=np.float32)); return X + F[0] + dx, Y + F[1] + dy, ss(.02, .1, n)


def haze(i, D, ok, v, di, q):
    """sunlit skin as bright as the sand behind it (his back, t > 12.1): the colour 6-10 px inside (v = its difference to the plate) says nothing there and SAM's edge jumps by +-8 px although the pixels do
    not change.  Only a* b* tell him from the sand: they rise over ~25 px to a plateau.  Signal = a* b* difference to the plate along the plateau's colour, denoised over +-NB frames that follow his body
    (pixels only, never a neighbour's mask) -> alpha with its edge halfway up to the local plateau
    (it grows from 2.6 to 4.7 as he comes closer: a fixed level made the edge drift outwards by 10 px; inside the mask a difference of 2.6 L* also counts as him), and where this applies.
    q = window of these arrays on the ROI grid"""
    k = ok.astype(np.float32); kg = np.maximum(g(k, 4), .05); w = (ok & (di >= 14) & (di <= 45) & (np.abs(D[..., 0]) < 5) & (D[..., 2] > 1.5)).astype(np.float32)
    if w.sum() < 3000: return None
    u = np.array([(D[..., c] * w).sum() for c in (1, 2)]); u /= np.linalg.norm(u); two = lambda e: np.dstack([e[..., 1:] @ u.astype(np.float32), e[..., 0]]); num, den = two(D) * k[..., None], k.copy(); U = PL.used(); c = U.index(i); core = (di > 8) & (g(w, 25) > .02)
    for j in U[max(c - NB, 0):c + NB + 1]:
        if j == i or abs(j - i) > 2 * NB: continue
        X, Y, t = drift(i, j, core, q); Dj, kj = gap(j); wj = t / (1 + .35 * abs(j - i)); num += wj[..., None] * cv2.remap(two(Dj) * kj[..., None], X, Y, cv2.INTER_LINEAR); den += wj * cv2.remap(kj.astype(np.float32), X, Y, cv2.INTER_LINEAR)
    S, SL = [g(num[..., n], SG_) / np.maximum(g(den, SG_), .05) for n in (0, 1)]; top = g(cv2.dilate(np.where(ok & (di > 6) & (np.abs(D[..., 0]) < 6), S, 0).astype(np.float32), MK.ELL(40)), 10); vs = [g(v[..., n] * k, 4) / kg for n in range(3)]
    z = ss(2.6, 3.2, top) * (1 - ss(2.5, 4.5, np.abs(vs[0]))) * ss(-.5, .3, vs[1] * u[0] + vs[2] * u[1]) * (kg > .6) * k; th = np.clip(HALF * top, 1.0, 2.8); h = np.maximum(ss(-SOFT, SOFT, S - th), ss(2.2, 3.0, np.abs(SL)) * ss(0, 3, di)); return (h, z) if ((z > .5) & (np.abs(di - 1) < .6)).sum() >= 60 else None


ALONG, LOWC, SIGC, SIGW = 12, 6.0, 4.0, 9.0      # SIGW: where he can hardly be told from the sand (< 3 Lab) SAM's own outline waves with a ~28 px period


def contour(a, sig=SIGC):
    """soft mask -> the same outline smoothed along its own length (sigma in px, a number or a map), 1-2 px soft; fingers and other parts thinner than 16 px and short outlines (gaps) keep their shape"""
    b = (a > .5).astype(np.uint8); cs, hi = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); o = np.zeros(b.shape, np.uint8); thin = cv2.dilate(b * (cv2.distanceTransform(cv2.morphologyEx(b, cv2.MORPH_OPEN, MK.ELL(8)) ^ 1, cv2.DIST_L2, 5) > 6).astype(np.uint8), MK.ELL(6)); gaps = []
    for c, h in zip(cs, hi[0] if hi is not None else []):
        q = c[:, 0].astype(float); 
        if len(q) >= 12: k = gaussian_filter1d(thin[c[:, 0, 1], c[:, 0, 0]].astype(float), 6, mode="wrap")[:, None]; f = lambda s: gaussian_filter1d(q, s, axis=0, mode="wrap"); w = np.clip((sig[c[:, 0, 1], c[:, 0, 0]] - SIGC) / (SIGW - SIGC), 0, 1) if isinstance(sig, np.ndarray) else np.zeros(len(q)); w = gaussian_filter1d(w, 10, mode="wrap")[:, None]; q = (f(SIGC) * (1 - w) + f(SIGW) * w) * (1 - k) + f(1.2) * k if len(q) > 90 else f(1.5)
        if h[3] >= 0: gaps.append(q)
        else: cv2.fillPoly(o, [np.round(q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    for q in gaps: cv2.fillPoly(o, [np.round(q * 16).astype(np.int32)], 0, cv2.LINE_AA, 4)
    return g(o, .9) / 255


def solve(i, al, roi=None, P=None, known=None, sam=None, shoe=None):
    """-> exact alpha, un-mixed foreground RGB, info"""
    if P is None: P, known = plate_rgb(i)
    roi = load16(WORK / "roi" / f"{i:04d}.png") if roi is None else roi; m = al > .5; ys, xs = np.nonzero(m); y0, y1, x0, x1 = max(ys.min() - 40, 0), min(ys.max() + 41, m.shape[0]), max(xs.min() - 40, 0), min(xs.max() + 41, m.shape[1]); q = np.s_[y0:y1, x0:x1]; m = m[q]; a0 = al[q]; I = lab(roi[q]); p = lab(P[q]); F, di = inner(I, m); do = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    v = F - p; n2 = (v * v).sum(-1); Is = np.dstack([g(I[..., c], .7) for c in range(3)]); ex = np.clip(((Is - p) * v).sum(-1) / np.maximum(n2, 1e-3), 0, 1); w = ss(3.0, 5.0, np.sqrt(n2)) * (cv2.erode(known[q].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); d = np.where(m, di, -do)      # signed distance, + inside
    # one decision per stretch of outline, not per pixel: where his colour averaged over ~25 px of outline is within 6 Lab of the plate the solution flips back and forth, there the matte's own contour counts, smoothed along its length
    ln = (np.abs(d) < 1.5).astype(np.float32); con = g(np.minimum(np.sqrt(n2), 15) * ln, ALONG) / np.maximum(g(ln, ALONG), 1e-4); hi = ss(LOWC - .7, LOWC + .7, con); w = w * hi; a0 = a0 * hi + contour(a0, SIGC + (SIGW - SIGC) * (1 - ss(2.5, 4.5, con))) * (1 - hi)
    ex = np.where(d > BAND - 2, np.maximum(ex, ss(BAND - 2, BAND, d)), ex); ex = np.where(d < -(BAND - 2), np.minimum(ex, 1 - ss(BAND - 2, BAND, -d)), ex); band = np.abs(d) <= BAND
    D = I - p; hz = haze(i, D, known[q] & (np.sqrt((D * D).sum(-1)) < 9), v, di, q) if HAZE and i >= HZ0 else None
    if hz is not None: h, wh = hz; wh = g(wh, 3); B = BAND + (BANDZ - BAND) * ss(.4, .9, wh); h = np.maximum(h, ss(B - 3, B, d)); h = np.minimum(h, 1 - ss(B - 3, B, -d)); ex = np.where(band, ex, d > 0); a0 = a0 * (1 - wh) + h * wh; w = w * (1 - wh); band = np.abs(d) <= B
    a = np.where(band, w * ex + (1 - w) * a0, np.where(d > 0, 1.0, 0.0)).astype(np.float32)
    b = (a > .5).astype(np.uint8); c, lb, st, _ = cv2.connectedComponentsWithStats(b); keep = np.isin(lb, [k for k in range(1, c) if (m & (lb == k)).sum() > .3 * st[k, 4] and st[k, 4] > 60]) if c > 2 else b > 0; near = cv2.dilate(keep.astype(np.uint8), MK.ELL(3)) > 0; a = np.where(near | (d > BAND), a, 0)      # loose specks of the plate's texture
    br = np.zeros(a.shape, np.uint8); n_, lp, sp, _ = cv2.connectedComponentsWithStats((a > .5).astype(np.uint8)); big = [k for k in range(1, n_) if sp[k, 4] > 150]
    if len(big) > 1:                                                # an ankle in the colour of the sand: SAM joins shoe and leg, the solution cuts them -> SAM's outline stays where it is the only link
        sq = a0 if sam is None else np.maximum(a0, sam[q]); lost = cv2.morphologyEx(((sq > .5) & (a <= .5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n2_, l2, s2, _ = cv2.connectedComponentsWithStats(lost)
        for k in range(1, n2_):
            z = cv2.dilate((l2 == k).astype(np.uint8), MK.ELL(3)) > 0
            if s2[k, 4] >= 12 and len(set(np.unique(lp[z])) & set(big)) > 1: br |= cv2.dilate((l2 == k).astype(np.uint8), MK.ELL(9))
        if br.any(): sm = contour(sq); a = a * (1 - g(br, 1.5)) + np.maximum(a, sm) * g(br, 1.5)
    if shoe is not None:                                            # same place, joined by a thread only: the ankle gets the width SAM's outline has on both sides of it
        sq = a0 if sam is None else np.maximum(a0, sam[q]); er = cv2.erode((a > .5).astype(np.uint8), MK.ELL(5)); n_, lp, sp, _ = cv2.connectedComponentsWithStats(er); big = [k for k in range(1, n_) if sp[k, 4] > 150]; J = cv2.morphologyEx((np.maximum(sq, a) > .45).astype(np.uint8), cv2.MORPH_CLOSE, MK.ELL(9)) > 0; near = cv2.dilate(cv2.morphologyEx(((I[..., 0] < 38) & m).astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(6)), MK.ELL(20)) > 0; b2 = np.zeros(a.shape, np.uint8); ds = {k: cv2.distanceTransform((lp != k).astype(np.uint8), cv2.DIST_L2, 5) for k in big}
        for x, k in enumerate(big):
            for l in big[x + 1:]: z = J & near & (ds[k] < 17) & (ds[l] < 17) & (ds[k] + ds[l] < 26); b2 |= z.astype(np.uint8)
        b2 = cv2.morphologyEx(b2, cv2.MORPH_OPEN, MK.ELL(2))
        if b2.any(): b2 = np.where((a > .5) | (b2 > 0), 1, 0).astype(np.uint8) * cv2.dilate(b2, MK.ELL(4)); a = np.maximum(a, contour(np.maximum(b2, a > .5).astype(np.float32)) * g(cv2.dilate(b2, MK.ELL(3)), 1.0)); br |= b2
    t = ss(.90, .99, cv2.erode(a, np.ones((3, 3), np.uint8)))[..., None]; fg = roi.copy(); fg[q] = roi[q] * t + unlab(F) * (1 - t); out = np.zeros_like(al); out[q] = a; B_ = np.zeros(al.shape, np.uint8); B_[q] = br; return out, fg, dict(bridge=B_, solved=float((w[band] > .5).mean()), known=float(known[q][band].mean()), moved=float(((a - a0) * band).sum() / max((di == 1).sum(), 1)), absm=float((np.abs(a - a0) * band).sum() / max((di == 1).sum(), 1)))


ANKLES = [(134, 142), (165, 168), (190, 202), (214, 226)]                      # ankles in exactly the colour of the sand


def shoe_at(i): return any(a <= i <= b for a, b in ANKLES) or None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--tag", default=""); ap.add_argument("--bandz", type=int, default=BANDZ); ap.add_argument("--half", type=float, default=HALF); ap.add_argument("--nohaze", action="store_true"); a = ap.parse_args(); BANDZ, HALF, HAZE = a.bandz, a.half, HAZE and not a.nohaze; cv2.setNumThreads(1); [(WORK / (d + a.tag)).mkdir(exist_ok=True) for d in ("alpha", "fg")]; fr = [int(v) for v in a.frames.split(",")] if a.frames else PL.used(); t0 = time.time()
    for c, i in enumerate(fr[a.k::a.n]):
        f = WORK / "matte_al" / f"{i:04d}.png"
        if not f.exists(): continue
        al, fg, e = solve(i, cv2.imread(str(f), 0).astype(np.float32) / 255, sam=MK.sam_mask(i), shoe=shoe_at(i)); (WORK / "bridge").mkdir(exist_ok=True); bp = WORK / "bridge" / f"{i:04d}.png"; bp.unlink(missing_ok=True); e["bridge"].any() and cv2.imwrite(str(bp), e["bridge"] * 255); cv2.imwrite(str(WORK / ("alpha" + a.tag) / f"{i:04d}.png"), (al * 255 + .5).astype(np.uint8)); save16(WORK / ("fg" + a.tag) / f"{i:04d}.png", fg)
        if a.frames or c % 25 == 0: print(f"[edge{a.k}] f{i} edge px solved {e['solved']:.2f}, plate known {e['known']:.2f}, edge moved {e['moved']:+.2f} px (abs {e['absm']:.2f}) {time.time() - t0:.0f}s", flush=True)
