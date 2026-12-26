"""Per used frame, from the raw YUV frames:
  work/bg/NNNN.npz     seabed + water of the crop region: robust mean of up to +-6 registered frames, him and particles rejected
  work/plate/NNNN.npz  clean plate of the window around him: >= 10 registered frames 0.3-4 s away where he is absent (up to 8 s only where 4 s leave < 5),
                       robust mean around their median, matched to this frame's local brightness; n = observations per pixel (< 5 = unknown)
   python -m pipeline.plates k n [--frames a,b] [--only bg|plate] [--force] [--level name]"""
import argparse, functools, time
import numpy as np, cv2
from .common import *
from . import plan as PL, extract as EX, reg as RG, masks as MK
F = PL.FPS; HW, HH = RG.HW, RG.HH; KMIN = 5
D2 = np.load(WORK / "d2.npy", mmap_mode="r") if (WORK / "d2.npy").exists() else None
has = lambda j: (WORK / "sam" / f"{j:04d}.npz").exists()


def half(j):
    """his SAM mask of frame j on the half-res frame grid (bool)"""
    m = MK.sam_mask(j); o = np.zeros((HH, HW), np.uint8)
    if m is None: return o
    r = PL.roi(j); q = cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); o[r[1] // 2:r[1] // 2 + q.shape[0], r[0] // 2:r[0] // 2 + q.shape[1]] = q > .3; return o


@functools.lru_cache(400)
def him(j):
    """where he is (plus 8 half-res px) in frame j; frames without their own SAM mask take the union of the nearest ones, moved with the seabed and widened by the gap"""
    if has(j): return np.packbits(cv2.dilate(half(j), MK.ELL(8)))
    near = [next((k for k in range(j + d, j + 9 * d, d) if 0 <= k < PL.NSRC and has(k)), None) for d in (-1, 1)]; o = np.zeros((HH, HW), np.uint8); near = [k for k in near if k is not None]
    if not near: b = PL.box_at(j) / 2; o[max(int(b[1] - 45), 0):int(b[3] + 45), max(int(b[0] - 45), 0):int(b[2] + 45)] = 1; return np.packbits(o)
    for k in near: m = RG.dense(REG.grid(j, k), 0, 0, HW, HH); o |= cv2.dilate(cv2.remap(half(k), m[..., 0], m[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0), MK.ELL(8 + 5 * abs(k - j)))
    return np.packbits(o)


here = lambda j: np.unpackbits(him(j)).reshape(HH, HW) > 0
REG = None


def pick(i, r, kmax=18):
    """frames that show the seabed around and behind him: greedy coverage on a coarse grid"""
    x0, y0, x1, y1 = [v / 2 for v in r]; g = np.stack(np.meshgrid(np.arange(x0 + 6, x1, 14), np.arange(y0 + 6, y1, 14)), -1); m = cv2.dilate(half(i), MK.ELL(30)); q = np.clip(g.astype(int), 0, [HW - 1, HH - 1]); W = np.where(m[q[..., 1], q[..., 0]] > 0, 4.0, 1.0); core = W > 1; C = {}
    for j in range(max(0, i - 240), min(PL.NSRC - 1, i + 240) + 1):
        if abs(j - i) < 9 or not has(j) or j % 2 != i % 2 and len(PL.used()) > 400: continue
        p = RG.sample(REG.grid(i, j), g); ok = (p[..., 0] > 3) & (p[..., 0] < HW - 4) & (p[..., 1] > 3) & (p[..., 1] < HH - 4); u = np.clip(p.astype(int), 0, [HW - 1, HH - 1]); C[j] = ok & ~here(j)[u[..., 1], u[..., 0]]
    n = np.zeros(core.shape, int); S = []
    for lim, want, k in ((120, 12, kmax), (240, KMIN + 1, kmax + 6)):
        while len(S) < k:
            v = {j: float((W * c * np.where(n < want, 1.0 / (1 + n), .02 if lim == 120 else 0)).sum()) / (1 + abs(j - i) / 400) * (1 if min([abs(j - s) for s in S], default=99) > 3 else .5) for j, c in C.items() if abs(j - i) <= lim and j not in S}
            if not v: break
            j = max(v, key=v.get)
            if v[j] < .002 * W.sum() or (len(S) >= 12 and ((n >= 10) | ~core).all()): break
            S.append(j); n += C[j]
    return S, float((n[core] >= KMIN).mean()), float((n[core] >= 10).mean())


def smooth_at(fl, A, ok, nd, k=4):
    """flow averaged with sigma 36 px, weighted by texture, read at the nodes nd; done on a grid of k px cells (the field is far smoother than that, and full size took a third of the whole stage)"""
    h, w = A.shape; hk, wk = h // k * k, w // k * k; dn = lambda a: cv2.resize(a[:hk, :wk].astype(np.float32), (wk // k, hk // k), interpolation=cv2.INTER_AREA); t = A.astype(np.float32) - 128; tx = cv2.resize(cv2.GaussianBlur(dn(t * t), (0, 0), 25 / k), (wk, hk), interpolation=cv2.INTER_LINEAR); tx = cv2.copyMakeBorder(tx, 0, h - hk, 0, w - wk, cv2.BORDER_REPLICATE)
    wt = (ok * np.minimum(tx, 400) * (np.hypot(fl[..., 0], fl[..., 1]) < 6)).astype(np.float32); n = cv2.GaussianBlur(dn(wt), (0, 0), 36 / k) + 3; fs = cv2.GaussianBlur(dn(fl * wt[..., None]), (0, 0), 36 / k) / n[..., None]
    u = ((np.clip(nd, 0, [w - 1, h - 1]) + .5) / k - .5).astype(np.float32); sh = u.shape[:-1]; u = u.reshape(-1, 1, 2); return cv2.remap(fs, u[..., 0], u[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(*sh, 2)


def refine(i, j, P, r):
    """long-range map: chained steps + direct cubic refit (LK) + smooth flow on the denoised tracking images, inside the window + 120 px"""
    x0, y0, x1, y1 = [int(np.clip(v, 0, m)) for v, m in ((r[0] / 2 - 120, HW), (r[1] / 2 - 120, HH), (r[2] / 2 + 120, HW), (r[3] / 2 + 120, HH))]; w, h = x1 - x0, y1 - y0; A = np.ascontiguousarray(D2[i][y0:y1, x0:x1]); mi = ~here(i)[y0:y1, x0:x1]; hj = here(j).astype(np.uint8) ^ 1
    def warped(P): m = RG.dense(P, x0, y0, w, h); return cv2.remap(np.asarray(D2[j]), m[..., 0], m[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=128), (cv2.remap(hj, m[..., 0], m[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0) & mi
    B, ok = warped(P); o0 = np.array([x0, y0], float); p = cv2.goodFeaturesToTrack(A, 900, .01, 13, mask=cv2.erode(ok.astype(np.uint8), np.ones((15, 15), np.uint8)) * 255, blockSize=9); ncc = lambda a, b, m: float(np.corrcoef(a[m].astype(np.float32), b[m].astype(np.float32))[0, 1]) if m.sum() > 500 else 0.
    c0 = ncc(A, B, ok); P2 = P
    if p is not None and len(p) > 60:
        q, g = RG.lk(A, B, p, None, 41, 4)
        if g.sum() > 60:
            f = RG.warpfit(p[g][:, 0].astype(float) + o0, q[g][:, 0].astype(float) + o0); nd = np.clip(RG.NODES, [x0, y0], [x1, y1]); d = RG.apply(nd, f[:3]) - nd
            if np.abs(d).max() < 14: Q = RG.sample(P, RG.NODES + d); B2, ok2 = warped(Q); c1 = ncc(A, B2, ok & ok2)
            if np.abs(d).max() < 14 and c1 > c0 - .002: P2, B, ok, c0 = Q, B2, ok2, c1
    fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(A, B, None); fs = smooth_at(fl, A, ok, RG.NODES - [x0, y0]); Q = RG.sample(P2, RG.NODES + fs); B2, ok2 = warped(Q); c1 = ncc(A, B2, ok & ok2); return (Q, c1) if c1 > c0 else (P2, c0)


def match(planes_i, planes_j, vis, sig):
    """low-frequency brightness of i minus j where the seabed is visible in both (half-res bool), extrapolated smoothly under him; added to the planes of j.  sig in full-res px"""
    o = []; q = 8; h2, w2 = vis.shape; s = (max(w2 * 2 // q, 2), max(h2 * 2 // q, 2)); v = cv2.resize(vis.astype(np.float32), s, interpolation=cv2.INTER_AREA); v = np.where(v > .98, 1.0, 0.0).astype(np.float32); ks = (sig / q, 4 * sig / q, 14 * sig / q)
    for a, b in zip(planes_i, planes_j):
        d = cv2.resize(a - b, s, interpolation=cv2.INTER_AREA); acc = 0; left = 1.0
        for k in ks: n = cv2.GaussianBlur(v, (0, 0), k); f = cv2.GaussianBlur(d * v, (0, 0), k) / np.maximum(n, 1e-4); a_ = np.clip((n - .02) / .25, 0, 1) if k != ks[-1] else 1.0; acc = acc + left * a_ * f; left = left * (1 - a_)
        o.append(b + cv2.resize(acc.astype(np.float32), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_CUBIC))
    return o


u16 = lambda a: np.clip(a * 256 + .5, 0, 65535).astype(np.uint16)


def save(p, r, Y, U, V, **k): t = p.with_name(f"tmp_{p.name}"); np.savez(t, r=np.array(r, np.int32), Y=u16(Y), U=u16(U), V=u16(V), **k); t.rename(p)


def load(kind, i):
    """-> window, (Y, U, V) float planes, count or None"""
    z = np.load(WORK / kind / f"{i:04d}.npz"); return tuple(int(v) for v in z["r"]), tuple(z[k].astype(np.float32) / 256 for k in "YUV"), z["n"] if "n" in z.files else None


def bg(i, raw):
    r = PL.bgroi(i); nb = {j: raw[j] for j in range(max(0, i - 6), min(PL.NSRC, i + 7))}; Y, U, V, n = EX.seabed(i, nb, r, REG, lambda j: ~here(j)); save(WORK / "bg" / f"{i:04d}.npz", r, Y, U, V); return r, (Y, U, V)


def seabed_only(me, S, vis, q=8):
    """visible seabed of frame i without anything its mask forgot (a head, a shoe, a hand): places whose difference to the median of the other frames leaves the large-scale trend (~2.5 L*).
    Otherwise the brightness match would paint the forgotten piece into the plate.  Soft shadows and glow stay below the limit."""
    h2, w2 = vis.shape; s = (max(w2 * 2 // q, 2), max(h2 * 2 // q, 2)); dn = lambda a: cv2.resize(a.astype(np.float32), s, interpolation=cv2.INTER_AREA); v = dn(vis) > .98; bad = np.zeros(v.shape, bool); g = lambda a, k: cv2.GaussianBlur(a.astype(np.float32), (0, 0), k)
    for c, lim in ((0, 6.0), (1, 4.0), (2, 4.0)):
        D = np.stack([np.where(dn(o) > .98, dn(me[c] - (y if c == 0 else uv[c - 1])), np.nan) for y, uv, o in S])
        with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); d = np.nanmedian(D, 0)
        ok = v & np.isfinite(d); d = np.nan_to_num(d); w = ok.copy()
        for _ in range(4): t = g(d * w, 25) / np.maximum(g(w, 25), 1e-3); w = ok & (np.abs(d - t) < .6 * lim)
        bad |= ok & (np.abs(d - t) > lim)
    bad = cv2.dilate(cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((5, 5), np.uint8)); return vis & (cv2.resize(bad, (w2, h2), interpolation=cv2.INTER_NEAREST) == 0)


def plate(i, raw):
    r = PL.roi(i); js, c5, c10 = pick(i, r); me = EX.pull(raw[i], REG.grid(i, i), r, True); vis = ~here(i)[r[1] // 2:r[3] // 2, r[0] // 2:r[2] // 2]; S = []; cc = []; C = []; from . import glow as GL; glow = GL.amount(i) > 0
    for j in js:
        P, c = refine(i, j, REG.grid(i, j), r); o = EX.pull(raw[j], P, r)
        if o is None or c < .35: continue
        y, uv, ok, mc = o; far = lambda a: cv2.remap(a.astype(np.uint8), mc[..., 0], mc[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0; ok = ok & far(here(j)); S.append((y, tuple(uv), ok)); cc.append(c); C.append(ok & far(GL.whole(j, HW, HH, force=True)) if glow else ok)
    if glow:                                                      # sand lit by the white shorts counts neither for the level nor, where enough other frames show it, for the plate
        vis &= ~GL.whole(i, HW, HH)[r[1] // 2:r[3] // 2, r[0] // 2:r[2] // 2]; many = np.sum(C, 0) >= KMIN; S = [(y, uv, np.where(many, c, ok)) for (y, uv, ok), c in zip(S, C)]
    vis = seabed_only((me[0], *me[1]), S, vis)
    for k, (y, uv, ok) in enumerate(S): y, u, v = match((me[0], *me[1]), (y, *uv), vis & ok, 80); S[k] = (y, (u, v), ok)
    Y, U, V, n = EX.robust(S, 1.2); nb = {j: raw[j] for j in range(max(0, i - 6), min(PL.NSRC, i + 7))}; Yb, Ub, Vb, _ = EX.seabed(i, nb, r, REG, lambda j: ~here(j)); Y, U, V = match((Yb, Ub, Vb), (Y, U, V), vis & (n >= KMIN), 22); save(WORK / "plate" / f"{i:04d}.npz", r, Y, U, V, n=np.minimum(n, 255).astype(np.uint8)); return len(S), c5, c10, float(np.median(cc)), float(np.std((Yb - Y)[::2, ::2][vis & (n >= KMIN)]))


def level(i, dst, gap=18):
    """plate levelled once more to frame i, now with the final alpha: every free pixel > gap px from him counts.  seabed_only() had taken some real sand strips between his limbs for forgotten pieces, in single frames only,
    so the plate was up to 1.9 L* too dark there and the background beside him flickered by up to 7 L* after the grade (t 5.7-7.2)"""
    r, p, n = load("plate", i); rb, b, _ = load("bg", i); h, w = p[0].shape; a, c, d, e = max(r[0], rb[0]), max(r[1], rb[1]), min(r[2], rb[2]), min(r[3], rb[3]); B = [v.copy() for v in p]; have = np.zeros((h // 2, w // 2), bool)
    for k, q in ((0, 1), (1, 2), (2, 2)): B[k][(c - r[1]) // q:(e - r[1]) // q, (a - r[0]) // q:(d - r[0]) // q] = b[k][(c - rb[1]) // q:(e - rb[1]) // q, (a - rb[0]) // q:(d - rb[0]) // q]
    have[(c - r[1]) // 2:(e - r[1]) // 2, (a - r[0]) // 2:(d - r[0]) // 2] = True; al = cv2.resize(cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0), (w // 2, h // 2), interpolation=cv2.INTER_AREA); free = cv2.distanceTransform((al <= 5).astype(np.uint8), cv2.DIST_L2, 5) * 2 > gap; from . import glow as GL; free &= cv2.resize(GL.zone(i).astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST) == 0
    o = match(B, p, free & have & (n >= KMIN), 22); D = np.abs(cv2.resize(o[0] - p[0], (w // 2, h // 2), interpolation=cv2.INTER_AREA)) * .43; near = cv2.distanceTransform((al <= 5).astype(np.uint8), cv2.DIST_L2, 5) * 2 < 60; dst.mkdir(exist_ok=True); save(dst / f"{i:04d}.npz", r, *o, n=n); return float(D[near].max()), int((D[near] > .35).sum() * 4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--only"); ap.add_argument("--force", action="store_true"); ap.add_argument("--level", help="write plates levelled with the final alpha to work/<name>"); a = ap.parse_args(); cv2.setNumThreads(1)
    if a.level: fr = [int(v) for v in a.frames.split(",")] if a.frames else PL.used(); [print("level", i, "max %.2f L*, > .35 L*: %d px" % level(i, WORK / a.level), flush=True) for i in fr[a.k::a.n]]; raise SystemExit
    REG = RG.Reg(); raw = EX.RAW(); [(WORK / d).mkdir(exist_ok=True) for d in ("bg", "plate")]; fr = [int(v) for v in a.frames.split(",")] if a.frames else PL.used(); fr = np.array_split(np.array(fr), a.n)[a.k].tolist(); t0 = time.time()
    for c, i in enumerate(fr):
        s = ""; REG.clear()
        if a.only != "plate" and (a.force or not (WORK / "bg" / f"{i:04d}.npz").exists()): bg(i, raw); s += " bg"
        if a.only != "bg" and (a.force or not (WORK / "plate" / f"{i:04d}.npz").exists()): s += " plate: %d frames, around him >=5: %.2f >=10: %.2f, ncc %.2f, plate vs frame std %.2f codes" % plate(i, raw)
        if s and (a.frames or c % 20 == 0): print(f"[pl{a.k}] {c + 1}/{len(fr)} f{i}{s} {time.time() - t0:.0f}s", flush=True)
    print(f"[pl{a.k}] done {time.time() - t0:.0f}s", flush=True)
