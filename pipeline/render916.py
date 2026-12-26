"""Per used frame: clean background (area under him filled with the plate) and his un-mixed colour go through ONE Lanczos warp each to 1080x1920 (float), are graded separately at output size and
composited with the exact alpha -> 16-bit PNG + sharpening mask (work/crop).      python -m pipeline.render916 k n [--frames a,b] [--out crop] [--force]"""
import argparse, json, time
import numpy as np, cv2
from .common import *
from . import plan as PL, bglook as BG, plates as PT, edge as ED, extract as EX, masks as MK, glow as GL
from .diver import Diver
OW, OH = 1080, 1920; CLARITY = .15; UV = np.stack(np.meshgrid(np.arange(OW, dtype=np.float32), np.arange(OH, dtype=np.float32)), -1); g = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)


def warp(a, M, r, inter=cv2.INTER_LANCZOS4, border=cv2.BORDER_REPLICATE):
    k = float(np.hypot(M[0, 0], M[1, 0])); M2 = M.copy(); M2[0, 2] -= r[0]; M2[1, 2] -= r[1]
    if k > 1.02: a = cv2.GaussianBlur(a, (0, 0), .42 * np.sqrt(k * k - 1))
    return cv2.warpAffine(a, M2, (OW, OH), flags=inter | cv2.WARP_INVERSE_MAP, borderMode=border)


def samp(m, X, Y):
    """W/4 x H/4 map at source positions (px of the 3840 x 3360 frame)"""
    h, w = m.shape[:2]; return cv2.remap(m, ((X + .5) * w / PL.FW - .5).astype(np.float32), ((Y + .5) * h / PL.FH - .5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def fill_weight(al, known, i=None):
    """where the background comes from the clean plate: under him + 5 px always; then a ramp to 45 px, only where the plate is known (his glow and dark fringe reach 25 px in the source and would be
    multiplied by 4).  The plate follows the frame's local brightness, so his soft shadow stays."""
    d = cv2.distanceTransform((al <= .02).astype(np.uint8), cv2.DIST_L2, 5); t = np.clip((45 - d) / 35, 0, 1); t = np.maximum(t, np.clip((GL.R - GL.dist(i)) / 30, 0, 1) * GL.amount(i)) if i is not None and GL.amount(i) > 0 else t; k = g(cv2.erode(known.astype(np.uint8), MK.ELL(4)), 2.0); return np.maximum(g((d <= 5).astype(np.uint8), 1.2), g(t * t * (3 - 2 * t), 2) * k)


def pocket(al, r=45):
    """small areas enclosed by him (between arm and waist, between the legs): there 2-4 observations are enough for the plate, a jump to the live picture (glow of the shorts) shows more"""
    s = cv2.resize((al > .5).astype(np.uint8), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); p = r // 4 + 2; q = cv2.copyMakeBorder(s, p, p, p, p, cv2.BORDER_CONSTANT); q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, MK.ELL(r // 4))[p:-p, p:-p]; return cv2.resize(q, al.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0


class Renderer:
    def __init__(s):
        s.M = dict(np.load(WORK / "bglook.npz")); s.L, s.S = np.load(WORK / "low_d.npy", mmap_mode="r"), np.load(WORK / "low_s.npy", mmap_mode="r"); s.E = np.load(WORK / "low_e.npy", mmap_mode="r"); s.D = Diver(); s.cam = {int(k): np.array(v) for k, v in json.loads((WORK / "cam.json").read_text()).items()}

    def background(s, i, al):
        """denoised seabed + water of the crop region with the area under him (alpha dilated 5 px) replaced by the clean plate; low-pass colour where the plate is unknown"""
        rb, p, _ = PT.load("bg", i); x = EX.up_rgb(*p); r = PL.roi(i); P, known = ED.plate_rgb(i); few = PT.load("plate", i)[2]; known = known | ((cv2.resize((few >= 2).astype(np.uint8), known.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0) & pocket(al)); X, Y = np.meshgrid(np.arange(r[0], r[2], dtype=np.float32), np.arange(r[1], r[3], dtype=np.float32)); k = g(cv2.erode(known.astype(np.uint8), MK.ELL(4)), 2.0)[..., None]
        a, b, c, d = max(r[0], rb[0]), max(r[1], rb[1]), min(r[2], rb[2]), min(r[3], rb[3]); q, u = np.s_[b - rb[1]:d - rb[1], a - rb[0]:c - rb[0]], np.s_[b - r[1]:d - r[1], a - r[0]:c - r[0]]; low = BG.unlab(samp(np.asarray(s.L[i]), X, Y))
        o = np.zeros(al.shape, np.float32); o[u] = 1; o *= cv2.distanceTransform((al <= .02).astype(np.uint8), cv2.DIST_L2, 5) > 6; R = np.zeros_like(low); R[u] = x[q] - low[u]; n = g(o, 7); low = low + np.dstack([g(R[..., j] * o, 7) for j in range(3)]) / np.maximum(n, 1e-3)[..., None] * np.clip(n / .1, 0, 1)[..., None]      # unknown plate: low-pass + what the pixels right beside him add to it (the low-pass alone left a line of up to 10 L* around hands and shoes at t > 13)
        pk = pocket(al)
        if pk.any():                  # few, partly shaded observations there: a step of up to 3 L* inside the plate -> its level follows the picture in the pocket, feathered over ~20 px
            I = np.zeros_like(P); I[u] = x[q]; fr = (o > 0).astype(np.float32); n = g(fr, 6); D = np.dstack([g((I[..., j] - P[..., j]) * fr, 6) for j in range(3)]) / np.maximum(n, 1e-3)[..., None]; P = P + np.clip(D, -.05, .05) * (g((pk & (cv2.dilate(fr, MK.ELL(12)) > 0)).astype(np.uint8), 9) * np.clip(n / .1, 0, 1))[..., None]
        w = fill_weight(al, known, i)[..., None]; lo = ED.places("leftover", i)
        if lo: w = np.maximum(w, np.clip((36 - np.hypot(X - lo[0], Y - lo[1])) / 10, 0, 1)[..., None])
        P = P * k + low * (1 - k); x[q] = x[q] * (1 - w[u]) + P[u] * w[u]; return x, rb

    def specks(s, i, x, ge, sh, X, Y):
        """small dark marks on bare skin (scratches along the thigh's edge t 9.1-9.4, a dark spot on the hand t 13.4-14.1): filled up to the brightness and colour around them; work/specks.json {frame: [[X, Y, radius, largest size]]}"""
        if not hasattr(s, "spk"): f = WORK / "specks.json"; s.spk = {int(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}
        k = s.cam[i][0]; k = float(np.hypot(*s.cam[i][:2, 0]))
        for cx, cy, r, big in s.spk.get(i, []):
            w = np.clip((r - np.hypot(X - cx, Y - cy)) / 12, 0, 1) * np.clip(1 - 2 * (ge + sh), 0, 1)
            if not w.any(): continue
            L = g(x[..., 0], .7); c = cv2.morphologyEx(L, cv2.MORPH_CLOSE, MK.ELL(int(round(big / k)))); m = np.clip((c - L - .7) / 1.0, 0, 1) * w; m = g(cv2.dilate(m.astype(np.float32), np.ones((3, 3), np.uint8)), .8); v = (1 - m) * w + 1e-4; n = g(v, 7); fill = np.dstack([g(x[..., j] * v, 7) / n for j in range(3)]); x = x * (1 - m[..., None]) + fill * m[..., None]
        return x.astype(np.float32)

    def tip(s, i, d, x, X, Y):
        """yellow snorkel tip while it lies in his shade (tiptrack.py): yellow hue, the shade's brightness"""
        if not hasattr(s, "tips"): f = WORK / "tip.json"; s.tips = {int(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}
        if i not in s.tips: return d
        t = np.hypot(X - s.tips[i][0], Y - s.tips[i][1]); L = g(x[..., 0], .6); c = L[t < 9]
        if c.size < 20: return d
        hi = np.percentile(c, 85); w = np.clip((10.5 - t) / 3, 0, 1) * np.clip((L - (hi - 8)) / 4, 0, 1) * float(np.clip((i - 276) / 4, 0, 1)); w = g(w, .6)[..., None]
        y = np.stack([np.clip(d[..., 0] + 7, 0, 91), np.full(t.shape, -3.0, np.float32), np.clip(27 + .6 * (d[..., 0] - 60), 20, 33)], -1); return (d * (1 - w) + y * w).astype(np.float32)

    def grade(s, i, parts=False):
        M = s.cam[i]; k = float(np.hypot(M[0, 0], M[1, 0])); r = PL.roi(i); al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255; bg, rb = s.background(i, al); P = UV @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32); X, Y = P[..., 0], P[..., 1]
        b = samp(BG.base(s.M, np.asarray(s.S[i]), i / PL.FPS) + np.asarray(s.E[i]).astype(np.float32), X, Y); o = BG.shade(s.M, BG.lab(warp(bg, M, rb)), b, samp(np.asarray(s.L[i]), X, Y), .5 * PL.FW / BG.W / k); out = BG.unlab(o)
        c = cv2.imread(str(WORK / "cls" / f"{i:04d}.png")).astype(np.float32) / 255; a = np.clip(warp(al, M, r, cv2.INTER_CUBIC, cv2.BORDER_REPLICATE), 0, 1); ge, sh = [np.clip(warp(c[..., n], M, r, cv2.INTER_LINEAR), 0, 1) for n in (2, 1)]
        a[(X < r[0]) | (X > r[2]) | (Y < r[1])] = 0; ys, xs = np.nonzero(a > .004); q = np.s_[max(ys.min() - 30, 0):ys.max() + 31, max(xs.min() - 30, 0):xs.max() + 31]; f = np.clip(warp(load16(WORK / "fg" / f"{i:04d}.png"), M, r), 0, 1)[q]; x = s.specks(i, BG.lab(f), ge[q], sh[q], X[q], Y[q]); d = s.tip(i, s.D(x, ge[q], sh[q], i), x, X[q], Y[q]); aq = a[q]
        n = g(aq, 13) + 1e-3; d[..., 0] += CLARITY * (d[..., 0] - g(d[..., 0] * aq, 13) / n) * np.clip(n * 3, 0, 1); out[q] = out[q] * (1 - aq[..., None]) + BG.unlab(d) * aq[..., None]
        return (out, a, ge, sh, b) if parts else out


def sharp_mask(a, b):
    """him and the near seabed; nothing on open water, nothing across his edge"""
    t = np.clip((b[..., 0] - 58) / 12, 0, 1); near = t * t * (3 - 2 * t); e = np.clip(4 * a * (1 - a), 0, 1); e = np.clip(1.6 * g(cv2.dilate(e, np.ones((5, 5), np.uint8)), 1.5), 0, 1); return np.maximum(a, .8 * near * (1 - a)) * (1 - e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--out", default="crop"); ap.add_argument("--force", action="store_true"); z = ap.parse_args(); cv2.setNumThreads(1); R = Renderer(); od = WORK / z.out; od.mkdir(exist_ok=True); fr = ([int(v) for v in z.frames.split(",")] if z.frames else PL.used())[z.k::z.n]; t0 = time.time()
    for c, i in enumerate(fr):
        p = od / f"{i:04d}.png"
        if p.exists() and not z.force: continue
        o, a, ge, sh, b = R.grade(i, True); save16(od / f"tmp{z.k}.png", o); cv2.imwrite(str(od / f"{i:04d}_sharp.png"), cv2.resize((np.clip(sharp_mask(a, b), 0, 1) * 255).astype(np.uint8), (540, 960), interpolation=cv2.INTER_AREA)); (od / f"tmp{z.k}.png").rename(p)
        if c % 25 == 0: print(f"[r{z.k}] {c}/{len(fr)} {time.time() - t0:.0f}s", flush=True)
    print(f"[r{z.k}] done {time.time() - t0:.0f}s", flush=True)
