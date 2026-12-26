"""Low-pass Lab maps of every source frame (him left out) from the float proxies -> work/low.npy; the same smoothed over time (sigma .27 s) along the seabed motion -> work/low_s.npy; the frame's own map made steady beside him -> work/low_d.npy
What the joint model still misses on each photo at the scale of the dark seabed patches (> 60 source px) -> work/low_e.npy: pinned to the seabed by the registration, fading out within 2.5 s of the photo.
   python -m pipeline.lows [--check | --resid | --steady]"""
import sys
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, bglook as BG, plates as PT, reg as RG, masks as MK, glow as GL
SIG = .27 * PL.FPS; w4, h4 = BG.W // BG.S, BG.H // BG.S


def dmask(i): m = PT.here(i).astype(np.uint8); return GL.whole(i, BG.W, BG.H) | (cv2.dilate((cv2.resize(m.astype(np.float32), (BG.W, BG.H), interpolation=cv2.INTER_AREA) > .3).astype(np.uint8), MK.ELL(9)) > 0)      # 8 half-res px + 9 px here = ~14 px


def init():
    global P; cv2.setNumThreads(1); PT.REG = RG.Reg(); P = np.load(WORK / "pf.npy", mmap_mode="r")


def low(i): PT.REG.clear(); return BG.lowpass(BG.lab(P[i].astype(np.float32) / 65535), dmask(i))


def smooth(i):
    PT.REG.clear(); K = 1920 / w4; gx, gy = np.meshgrid((np.arange(w4) + .5) * K - .5, (np.arange(h4) + .5) * K - .5); g = np.stack([gx, gy], -1); acc = 0; ws = 0; L = np.load(WORK / "low.npy", mmap_mode="r"); n = int(3 * SIG)
    for j in range(max(0, i - n), min(PL.NSRC - 1, i + n) + 1):
        p = RG.sample(PT.REG.grid(i, j), g); u = ((p + .5) / K - .5).astype(np.float32); q = cv2.remap(np.asarray(L[j]), u[..., 0], u[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); inside = np.minimum.reduce([u[..., 0] + 1, u[..., 1] + 1, w4 - u[..., 0], h4 - u[..., 1]]); w = np.exp(-.5 * ((j - i) / SIG) ** 2) * np.clip(inside / 6, 0, 1) + (1e-3 if j == i else 0); acc = acc + w[..., None] * q; ws = ws + w
    return (acc / ws[..., None]).astype(np.float32)



def steady(i):
    """the frame's own low-pass, used for the detail (pixel - low-pass).  Beside him it is taken from the time-smoothed map plus the frame's large-scale brightness: which sand strips between his limbs count changes from
    frame to frame, the map jumped there by up to 1.2 L* and the graded background by 4x that"""
    PT.REG.clear(); l, s = (np.asarray(np.load(WORK / f"{n}.npy", mmap_mode="r")[i]) for n in ("low", "low_s")); m = BG.small(dmask(i).astype(np.float32)) > .01; d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * PL.FW / w4; v = (d > 150).astype(np.float32); n = BG.blur(v, 22)
    big = BG.blur((l - s) * v[..., None], 22) / np.maximum(n, 1e-3)[..., None]; t = np.clip((230 - d) / 110, 0, 1); t = (t * t * (3 - 2 * t))[..., None]; return (l * (1 - t) + (s + big) * t).astype(np.float32)


FADE = 2.5


def missed(k):
    """photo minus model (Lab, W/4 x H/4) on the background as it is rendered (plate under and beside him), without him + 5 px of the photo's own edge"""
    from . import edge as ED; from .render916 import fill_weight
    i = ANCHORS[k]; _, y = BG.register(k); M = dict(np.load(WORK / "bglook.npz")); L, S = np.load(WORK / "low_d.npy", mmap_mode="r"), np.load(WORK / "low_s.npy", mmap_mode="r"); F = load16(WORK / f"anchor_{i}.png"); r = PL.roi(i); P, known = ED.plate_rgb(i); al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255
    w = fill_weight(al, known)[..., None]; q = np.s_[r[1]:r[3], r[0]:r[2]]; F[q] = F[q] * (1 - w) + np.where(known[..., None], P, F[q]) * w; X = BG.lab(cv2.resize(F, (BG.W, BG.H), interpolation=cv2.INTER_AREA)); o = BG.shade(M, X, BG.big(BG.base(M, np.asarray(S[i]), i / PL.FPS)), BG.big(np.asarray(L[i])), .5); v = (~BG.diver_mask(i, 5)).astype(np.float32); e = (BG.lab(y) - o) * v[..., None]
    a, b = BG.small(e), BG.small(v); acc = 0; left = 1.0
    for sg in (4, 12, 40): n = BG.blur(b, sg); t = np.clip((n - .05) / .35, 0, 1) if sg < 40 else 1.0; acc = acc + (left * t)[..., None] * BG.blur(a, sg) / np.maximum(n, 1e-3)[..., None] if sg < 40 else acc + np.asarray(left)[..., None] * BG.blur(a, sg) / np.maximum(n, 1e-3)[..., None]; left = left * (1 - t)
    return np.clip(acc, [-15, -6, -6], [15, 6, 6]).astype(np.float32)


def resid():
    E = {k: missed(k) for k in ANCHORS}; REG = RG.Reg(); K = 1920 / w4; gx, gy = np.meshgrid((np.arange(w4) + .5) * K - .5, (np.arange(h4) + .5) * K - .5); g = np.stack([gx, gy], -1); O = np.zeros((PL.NSRC, h4, w4, 3), np.float16)
    for k, a in ANCHORS.items():
        for i in range(PL.NSRC):
            f = 1 - abs(i - a) / PL.FPS / FADE
            if f <= 0: continue
            u = ((RG.sample(REG.grid(i, a), g) + .5) / K - .5).astype(np.float32); ins = np.clip(np.minimum.reduce([u[..., 0], u[..., 1], w4 - 1 - u[..., 0], h4 - 1 - u[..., 1]]) / 12 + (1 if i == a else 0), 0, 1); O[i] += (cv2.remap(E[k], u[..., 0], u[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * (ins * f * f * (3 - 2 * f))[..., None]).astype(np.float16)
        REG.clear()
    np.save(WORK / "low_e.npy", O); print("residual pinned to the seabed, L* p1/p99:", {"ABC"[k - 1]: np.percentile(E[k][..., 0], [1, 99]).round(1).tolist() for k in E})


if __name__ == "__main__":
    if "--resid" in sys.argv: cv2.setNumThreads(2); resid(); raise SystemExit
    if "--glow" in sys.argv:                                              # only the maps the glow zone touches, in place
        for f, fn, m in (("low", low, 0), ("low_s", smooth, 24), ("low_d", steady, 24)):
            fr = range(GL.T0 - m, GL.T3 + m + 1); A = np.load(WORK / f"{f}.npy")
            with Pool(int(__import__("os").environ.get("NP", 4)), init) as Q: A[fr.start:fr.stop] = np.stack(Q.map(fn, fr, chunksize=4))
            np.save(WORK / f"{f}_tmp.npy", A); (WORK / f"{f}_tmp.npy").rename(WORK / f"{f}.npy"); print(f, "done", flush=True)
        raise SystemExit
    if "--check" not in sys.argv:
        for f, fn in (("low", low), ("low_s", smooth), ("low_d", steady))[2 if "--steady" in sys.argv else 0:]:
            with Pool(4, init) as Q: np.save(WORK / f"{f}.npy", np.stack(Q.map(fn, range(PL.NSRC), chunksize=8)).astype(np.float32))
    L, S = np.load(WORK / "low.npy"), np.load(WORK / "low_s.npy"); M = dict(np.load(WORK / "bglook.npz")); B = [BG.base(M, S[i], i / PL.FPS) for i in range(PL.NSRC)]; B0 = [BG.base(M, L[i], i / PL.FPS) for i in ANCHORS.values()]
    for (k, i), b0 in zip(ANCHORS.items(), B0): d = deltaE2000(BG.unlab(B[i]), BG.unlab(b0)); print("ABC"[k - 1], "base from smoothed vs own low-pass: dE00 mean %.2f p95 %.2f" % (d.mean(), np.percentile(d, 95)))
    m = np.array([b[int(.62 * h4):, 40:-40, 0].mean() for b in B]); d = np.abs(np.diff(m)); print("sand base L* step between frames: median %.3f max %.3f at %d" % (np.median(d), d.max(), int(d.argmax())))
    if "--check" not in sys.argv: resid()
