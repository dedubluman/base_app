#!/usr/bin/env python3
"""Moray-eel mask clean-up, reference-matched grade and H.264 encode (numpy + OpenCV + ffmpeg).

    python eel_grade.py decode      # source.mov -> raw yuv420p (no conversion)
    python eel_grade.py post        # SAM masks -> cleaned masks (component, close/erode, 3-frame median)
    python eel_grade.py measure     # CIELAB reference vs source, +-30% parameter fit, fixed dehaze light
    python eel_grade.py render      # grade every frame with FIXED parameters -> outputs/*.mp4
    python eel_grade.py sheet       # one contact sheet (4 before/after pairs + mask overlay)
    python eel_grade.py check       # ffprobe the output against the source

Colour pipeline: yuv420p (BT.709, limited range, left chroma siting) -> float32 R'G'B' (one
conversion) -> grade -> Y'CbCr float -> TPDF dither -> 8-bit yuv420p planes piped straight to x264.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
WORK = REPO / ".cache" / "eel"
SRC = WORK / "source.mov"
YUV = WORK / "source.yuv"
RAW = WORK / "masks_raw"
CLEAN = WORK / "masks_clean"
PARAMS = WORK / "grade_params.json"
OUT = REPO / "outputs" / "eel_graded_1080x1920_h264.mp4"
W, H = 1080, 1920
FB = W * H * 3 // 2
FPS = "30000/1001"
KR, KB = 0.2126, 0.0722
KG = 1 - KR - KB

# --------------------------------------------------------------------------- defaults (spec)
P0 = dict(
    # background B
    exp_gain=0.92, black=0.03,
    dh_omega=0.5, dh_patch=15, dh_blend=0.5, dh_tmin=0.4,
    clarity_amt=0.30, clarity_sigma=40.0, usm_sigma=1.2, usm_amt=0.20,
    tone_pts=[(0, 0), (0.03, 0), (0.25, 0.19), (0.5, 0.5), (0.75, 0.80), (0.95, 0.97), (1, 1)],
    split_sh_off=[-0.01, 0.02, 0.03], split_hi_mul=[0.95, 1.00, 1.05], split_scale=1.0,
    bg_sat=0.15, bg_sat_hues=[180, 230], bg_shift_hues=[80, 150],
    bg_shift=12.0,            # degrees TOWARD CYAN (spec says "-12" but "toward cyan"; see report)
    shaft_opacity=0.12, shaft_rgb=[0x9F / 255, 0xE3 / 255, 0xEE / 255],
    # subject S
    s_lift=0.03, gold_gain=[1.06, 1.00, 0.86], gold_mid_add=[0.02, 0.01, -0.03], gold_scale=1.0,
    s_sat=0.20, s_sat_hues=[30, 70], s_clarity_sigma=6.0, s_clarity_amt=0.35,
    # finish
    vig_amt=0.45, vig_center=[0.5, 0.42],
)
# parameters the +-30% reference fit may move, as multiplicative factors of their defaults
FIT_KEYS = ["exp_gain", "split_scale", "bg_sat", "bg_shift", "dh_blend", "s_lift", "gold_scale", "s_sat"]


# --------------------------------------------------------------------------- small helpers
def ss(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def luma(rgb):
    return rgb[..., 0] * np.float32(KR) + rgb[..., 1] * np.float32(KG) + rgb[..., 2] * np.float32(KB)


def hue_window(h, lo, hi, f=10.0):
    return ss((h - (lo - f)) / f) * ss(((hi + f) - h) / f)


def big_blur(x, sigma):
    """Gaussian blur for large sigma, done on a reduced copy (exact to within a fraction of a LSB)."""
    f = 1
    while sigma / (f * 2) >= 4:
        f *= 2
    if f == 1:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    h, w = x.shape[:2]
    small = cv2.resize(x, (w // f, h // f), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def to_lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2Lab)


def smooth_clip(x):
    return np.clip(x, 0.0, 1.0)


# --------------------------------------------------------------------------- YUV <-> float RGB
def read_frame_yuv(mm, i):
    f = mm[i]
    ys = W * H
    cs = (W // 2) * (H // 2)
    return (f[:ys].reshape(H, W), f[ys:ys + cs].reshape(H // 2, W // 2), f[ys + cs:].reshape(H // 2, W // 2))


_UP = np.float32([[0.5, 0, 0.0], [0, 0.5, -0.25]])   # left-sited horizontally, centred vertically


def yuv_to_rgb(Y, U, V):
    """Limited-range BT.709 Y'CbCr 4:2:0 -> float32 R'G'B' in [0,1] (the only conversion on the way in)."""
    y = (Y.astype(np.float32) - 16.0) / 219.0
    out = []
    for c in (U, V):
        cf = (c.astype(np.float32) - 128.0) / 224.0
        out.append(cv2.warpAffine(cf, _UP, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE))
    cb, cr = out
    r = y + np.float32(2 * (1 - KR)) * cr
    b = y + np.float32(2 * (1 - KB)) * cb
    g = y - np.float32(2 * KB * (1 - KB) / KG) * cb - np.float32(2 * KR * (1 - KR) / KG) * cr
    return np.clip(np.dstack([r, g, b]), 0.0, 1.0)


def tpdf(shape, rng):
    """Triangular-PDF dither: sum of two uniform +-0.5 LSB variates."""
    return rng.random(shape, dtype=np.float32) + rng.random(shape, dtype=np.float32) - np.float32(1.0)


def rgb_to_yuv8(rgb, seed):
    """float R'G'B' -> dithered 8-bit limited-range BT.709 yuv420p planes (one conversion on the way out)."""
    rng = np.random.default_rng(seed)
    y = luma(rgb)
    cb = (rgb[..., 2] - y) / np.float32(2 * (1 - KB))
    cr = (rgb[..., 0] - y) / np.float32(2 * (1 - KR))
    Y = np.clip(np.rint(16.0 + 219.0 * y + tpdf(y.shape, rng)), 16, 235).astype(np.uint8)
    planes = [Y]
    for c in (cb, cr):
        p = np.pad(c, ((0, 0), (1, 1)), mode="edge")
        hf = (p[:, 0:W:2] + 2.0 * p[:, 1:W + 1:2] + p[:, 2:W + 2:2]) * np.float32(0.25)   # left-sited
        cs = (hf[0::2] + hf[1::2]) * np.float32(0.5)
        planes.append(np.clip(np.rint(128.0 + 224.0 * cs + tpdf(cs.shape, rng)), 16, 240).astype(np.uint8))
    return planes


# --------------------------------------------------------------------------- grade
class Ctx:
    """Static, frame-independent resources for one working scale (1.0 = full res)."""

    def __init__(self, P, A, sc=1.0):
        self.P, self.A, self.sc = P, np.asarray(A, np.float32), sc
        self.h, self.w = int(round(H * sc)), int(round(W * sc))
        from scipy.interpolate import PchipInterpolator
        pts = np.array(P["tone_pts"], float)
        self.grid = np.linspace(0, 1, 4097, dtype=np.float32)
        self.lut = PchipInterpolator(pts[:, 0], pts[:, 1])(self.grid).astype(np.float32)
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        xn, yn = (xx + 0.5) / self.w, (yy + 0.5) / self.h
        # vignette: elliptical distance from (50%, 42%), corners ~ r = 1
        cx, cy = P["vig_center"]
        r = np.sqrt(((xn - cx) / 0.5) ** 2 + ((yn - cy) / 0.5) ** 2) / np.sqrt(2.0)
        self.vig = (1.0 - P["vig_amt"] * ss((r - 0.5) / 0.5)).astype(np.float32)
        # light shafts: soft diagonal beam from the top-left, static, peak opacity = shaft_opacity
        s = (xn + 0.55 * yn) / 1.55
        env = (1.0 - ss(s / 0.75)) ** 1.5
        c = xn - 0.35 * yn
        rays = 0.55 + 0.45 * np.sin(2 * np.pi * 1.7 * c + 0.6)
        m = env * rays
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 40.0 * sc))
        self.shaft = (P["shaft_opacity"] * m / m.max()).astype(np.float32)


def tone_curve(y, ctx):
    return np.interp(y, ctx.grid, ctx.lut).astype(np.float32)


def hsv_adjust(rgb, sat_amt, sat_hues, shift, shift_hues):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    if sat_amt:
        s = np.clip(s * (1.0 + sat_amt * hue_window(h, *sat_hues)), 0.0, 1.0)
    if shift:
        wsh = hue_window(h, *shift_hues) * ss((s - 0.02) / 0.10)   # neutral pixels have no stable hue
        h = (h + shift * wsh) % 360.0
    hsv[..., 0], hsv[..., 1] = h, s
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def dark_channel(img, patch):
    return cv2.erode(img.min(axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))


def dehaze(img, A, omega, patch, tmin, sc):
    """Dark-channel-prior dehaze with a FIXED atmospheric light A (no per-frame estimation)."""
    p = max(3, int(round(patch * sc)) | 1)
    t = 1.0 - omega * dark_channel(img / A, p)
    f = 4 if sc >= 0.5 else 1
    g = luma(img)
    if f > 1:
        ts = cv2.resize(t.astype(np.float32), (t.shape[1] // f, t.shape[0] // f), interpolation=cv2.INTER_AREA)
        gs = cv2.resize(g, (t.shape[1] // f, t.shape[0] // f), interpolation=cv2.INTER_AREA)
        ts = cv2.ximgproc.guidedFilter(gs, ts, max(2, int(60 * sc) // f), 1e-3)
        t = cv2.resize(ts, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        t = cv2.ximgproc.guidedFilter(g, t.astype(np.float32), max(2, int(60 * sc)), 1e-3)
    t = np.clip(t, tmin, 1.0)[..., None]
    return (img - A) / t + A


def grade_background(src, ctx, P):
    sc = ctx.sc
    x = src * np.float32(P["exp_gain"])
    x = np.clip((x - P["black"]) / (1.0 - P["black"]), 0.0, 1.0).astype(np.float32)
    J = dehaze(x, ctx.A, P["dh_omega"], P["dh_patch"], P["dh_tmin"], sc)
    x = (1 - P["dh_blend"]) * x + P["dh_blend"] * J
    y = luma(x)                                                       # clarity (large radius) ...
    x = x + (P["clarity_amt"] * (y - big_blur(y, P["clarity_sigma"] * sc)))[..., None]
    y = luma(x)                                                       # ... then fine unsharp, no denoise
    x = x + (P["usm_amt"] * (y - cv2.GaussianBlur(y, (0, 0), max(0.5, P["usm_sigma"] * sc))))[..., None]
    x = smooth_clip(x)
    y = luma(x)
    x = smooth_clip(x + (tone_curve(y, ctx) - y)[..., None])         # tone curve on luma
    y = luma(x)
    wsh = (1.0 - ss((y - 0.30) / 0.10))[..., None]                    # split tone: L<0.35 / L>0.70
    whi = ss((y - 0.65) / 0.10)[..., None]
    off = np.float32(P["split_sh_off"]) * np.float32(P["split_scale"])
    x = x + wsh * off
    x = x * (1.0 + whi * (np.float32(P["split_hi_mul"]) - 1.0))
    x = smooth_clip(x)
    x = hsv_adjust(x, P["bg_sat"], P["bg_sat_hues"], P["bg_shift"], P["bg_shift_hues"])
    x = x + ctx.shaft[..., None] * np.float32(P["shaft_rgb"]) * (1.0 - x)   # screen blend, B only
    return smooth_clip(x)


def mid_weight(y):
    return ss((y - 0.05) / 0.25) * (1.0 - ss((y - 0.55) / 0.30))


def eye_weight(src, alpha, sc, thr):
    """Soft map (1 = protect) for the bright, non-warm iris inside the eel, so the gold/sat grade skips it."""
    out = np.zeros(alpha.shape, np.float32)
    ys, xs = np.where(alpha > 0.5)
    if len(ys) == 0 or thr is None:
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lab = to_lab(src[y0:y1, x0:x1])
    cand = ((alpha[y0:y1, x0:x1] > 0.5) & (lab[..., 0] > thr["L"]) & (lab[..., 2] < thr["b"])).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(5 * sc) | 1),) * 2)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    best = None
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        fill = a / max(1, bw * bh)
        if thr["amin"] * sc * sc <= a <= thr["amax"] * sc * sc and 0.55 <= bw / max(1, bh) <= 1.8 and fill > 0.55:
            if best is None or a > best[0]:
                best = (a, i)
    if best is None:
        return out
    blob = (lbl == best[1]).astype(np.float32)
    blob = cv2.GaussianBlur(cv2.dilate(blob, k, iterations=2), (0, 0), max(1.0, 2.0 * sc))
    out[y0:y1, x0:x1] = np.clip(blob * 1.5, 0, 1)
    return out


def grade_subject(src, alpha, eye, P, sc):
    y = luma(src)
    x = src + (P["s_lift"] * mid_weight(y))[..., None]                    # midtone lift
    keep = x
    y = luma(x)
    gs = np.float32(P["gold_scale"])
    gain = 1.0 + (np.float32(P["gold_gain"]) - 1.0) * gs
    x = x * (1.0 + ss((y - 0.55) / 0.10)[..., None] * (gain - 1.0))        # gold in highlights (L>0.6)
    x = x + mid_weight(y)[..., None] * np.float32(P["gold_mid_add"]) * gs  # warm mids
    x = smooth_clip(x)
    x = hsv_adjust(x, P["s_sat"], P["s_sat_hues"], 0.0, [0, 0])             # saturation on gold hues
    e = eye[..., None]
    x = e * smooth_clip(keep) + (1.0 - e) * x                              # eye: no recolour
    y = luma(x)                                                            # skin clarity, blur normalised by alpha
    s = max(0.5, P["s_clarity_sigma"] * sc)
    num = cv2.GaussianBlur(y * alpha, (0, 0), s)
    den = cv2.GaussianBlur(alpha, (0, 0), s)
    yb = np.where(den > 1e-3, num / np.maximum(den, 1e-3), y)
    x = x + (P["s_clarity_amt"] * (y - yb))[..., None]
    return smooth_clip(x)


def feather(mask_bool, src_luma, sc):
    """Guided-filter feather (r=8, eps=1e-3) guided by frame luma."""
    m = mask_bool.astype(np.float32)
    if not m.any():
        return m
    return np.clip(cv2.ximgproc.guidedFilter(np.ascontiguousarray(src_luma), m, max(1, int(round(8 * sc))), 1e-3), 0, 1)


def grade_frame(src, alpha, ctx, P, eye_thr=None):
    eye = eye_weight(src, alpha, ctx.sc, eye_thr)
    B = grade_background(src, ctx, P)
    S = grade_subject(src, alpha, eye, P, ctx.sc)
    a = alpha[..., None]
    out = a * S + (1.0 - a) * B
    out = out * ctx.vig[..., None]
    return smooth_clip(out), eye


# --------------------------------------------------------------------------- params
def load_params():
    d = json.loads(PARAMS.read_text())
    P = {**P0, **d["P"]}
    return P, np.float32(d["A"]), d.get("eye_thr"), d


def region_means(rgb, mask, kind):
    lab = to_lab(rgb)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)) if kind == "eel" else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    m = cv2.erode(mask.astype(np.uint8), k) if kind == "eel" else 1 - cv2.dilate(mask.astype(np.uint8), k)
    m = m.astype(bool)
    return [float(v) for v in lab[m].mean(axis=0)], int(m.sum())


# --------------------------------------------------------------------------- stages
def cmd_decode(_):
    t = time.time()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(SRC), "-f", "rawvideo", "-pix_fmt", "yuv420p",
                    "-fps_mode", "passthrough", str(YUV)], check=True)
    print(f"decoded {YUV.stat().st_size // FB} frames in {time.time() - t:.0f}s")


def mm_frames():
    return np.memmap(YUV, dtype=np.uint8, mode="r").reshape(-1, FB)


def load_src(i):
    Y, U, V = read_frame_yuv(mm_frames(), i)
    return yuv_to_rgb(Y, U, V)


def cmd_post(_):
    """Spec step 1.2-1.4 on SAM's 0.5-thresholded masks. (Feathering, 1.5, happens at render time.)"""
    n = len(list(RAW.glob("*.png")))
    CLEAN.mkdir(exist_ok=True)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    stage = []
    prev = None
    for t in range(n):
        m = (cv2.imread(str(RAW / f"{t:05d}.png"), 0) > 127).astype(np.uint8)
        if m.any():
            cnt, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if cnt > 2:
                if prev is not None and prev.any():
                    ov = np.bincount(lbl[prev > 0], minlength=cnt)
                    ov[0] = 0
                    pick = int(ov.argmax()) if ov.max() > 0 else 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
                else:
                    pick = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
                m = (lbl == pick).astype(np.uint8)
        prev = m
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, close_k)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        stage.append(np.packbits(m))
    un = lambda i: np.unpackbits(stage[min(max(i, 0), n - 1)])[:H * W].reshape(H, W)
    areas = []
    for t in range(n):
        votes = un(t - 1).astype(np.uint8) + un(t) + un(t + 1)
        m = (votes >= 2).astype(np.uint8) * 255
        cv2.imwrite(str(CLEAN / f"{t:05d}.png"), m)
        areas.append(int((m > 0).sum()))
    a = np.array(areas, float)
    jumps = [(t, int(a[t - 1]), int(a[t])) for t in range(1, n) if a[t - 1] > 0 and abs(a[t] - a[t - 1]) / a[t - 1] > 0.4]
    print(f"clean masks: {n} frames, area min/median/max {int(a.min())}/{int(np.median(a))}/{int(a.max())}, "
          f"empty {int((a == 0).sum())}, >40% jumps {jumps}")
    (WORK / "masks_clean_areas.json").write_text(json.dumps(areas))


def estimate_light(P, frames=(0, 90, 180, 270, 361)):
    """Fixed atmospheric light: mean colour of the top-0.1% dark-channel pixels, averaged over sample frames,
    measured on the image state that actually enters the dehaze step (after exposure + black point)."""
    mm = mm_frames()
    As = []
    for i in frames:
        Y, U, V = read_frame_yuv(mm, min(i, len(mm) - 1))
        x = yuv_to_rgb(Y, U, V) * np.float32(P["exp_gain"])
        x = np.clip((x - P["black"]) / (1 - P["black"]), 0, 1).astype(np.float32)
        dc = dark_channel(x, 15)
        thr = np.quantile(dc, 0.999)
        As.append(x[dc >= thr].mean(axis=0))
    return np.mean(As, axis=0).astype(np.float32)


def cmd_measure(_):
    cv2.setNumThreads(2)
    from scipy.optimize import minimize
    areas = np.array(json.loads((WORK / "masks_clean_areas.json").read_text()))
    meta = json.loads((RAW / "meta.json").read_text())
    ok = [i for i in range(len(areas)) if not meta["frames"][str(i)].get("touches_border")]
    rep = max(ok, key=lambda i: areas[i])
    P = dict(P0)
    A = estimate_light(P)
    print("rep frame", rep, "area", areas[rep], "dehaze light A", np.round(A, 3))

    src = load_src(rep)
    m_src = cv2.imread(str(CLEAN / f"{rep:05d}.png"), 0) > 127
    ref = cv2.cvtColor(cv2.imread(str(WORK / "reference.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    m_ref = cv2.imread(str(WORK / "ref_mask.png"), 0) > 127
    meas = {}
    for name, img, m in (("reference", ref, m_ref), ("source", src, m_src)):
        for kind in ("eel", "background"):
            v, npx = region_means(img, m, "eel" if kind == "eel" else "bg")
            meas[f"{name}_{kind}"] = [round(x, 2) for x in v]

    # eye calibration: the iris is the brightest cool blob inside the eel (SAM 'eye' not needed)
    lab = to_lab(src)
    ys, xs = np.where(m_src)
    sc = 1.0
    eye_thr = dict(L=float(np.percentile(lab[..., 0][m_src], 97)), b=float(np.percentile(lab[..., 2][m_src], 50)),
                   amin=60, amax=2500)

    # --- fit on a quarter-resolution copy; every factor bounded to +-30% of its default
    s = 0.25
    sw, sh = int(W * s), int(H * s)
    src_s = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    ys_ = luma(src)
    al_s = cv2.resize(feather(m_src, ys_, 1.0), (sw, sh), interpolation=cv2.INTER_AREA)
    msk_s = al_s > 0.5
    ctx = Ctx(P, A, s)
    tgt = {k: np.array(meas[f"reference_{k}"]) for k in ("eel", "background")}

    def build(f):
        Q = dict(P0)
        for k, fac in zip(FIT_KEYS, f):
            Q[k] = P0[k] * fac
        ctx.P = Q
        return Q

    def render_means(Q):
        out, _ = grade_frame(src_s, al_s, ctx, Q, None)
        return {"eel": np.array(region_means(out, msk_s, "eel")[0]), "background": np.array(region_means(out, msk_s, "bg")[0])}

    def loss(f):
        Q = build(f)
        got = render_means(Q)
        e = sum(np.sum((got[k] - tgt[k]) ** 2) for k in got)
        return e + 0.02 * np.sum(((np.asarray(f) - 1) / 0.3) ** 2) * 10

    base = render_means(build(np.ones(len(FIT_KEYS))))
    res = minimize(loss, np.ones(len(FIT_KEYS)), method="L-BFGS-B", bounds=[(0.7, 1.3)] * len(FIT_KEYS),
                   options=dict(eps=0.01, maxiter=40))
    f = np.clip(res.x, 0.7, 1.3)
    fit = render_means(build(f))
    meas["graded_default_eel"] = [round(float(v), 2) for v in base["eel"]]
    meas["graded_default_background"] = [round(float(v), 2) for v in base["background"]]
    meas["graded_fitted_eel"] = [round(float(v), 2) for v in fit["eel"]]
    meas["graded_fitted_background"] = [round(float(v), 2) for v in fit["background"]]
    chosen = {k: round(float(P0[k] * fac), 4) for k, fac in zip(FIT_KEYS, f)}
    changed = {k: (P0[k], chosen[k]) for k in FIT_KEYS if abs(chosen[k] - P0[k]) > 1e-4}
    PARAMS.write_text(json.dumps({"rep_frame": int(rep), "A": [float(x) for x in A], "P": chosen,
                                  "eye_thr": eye_thr, "measured_lab": meas, "factors": dict(zip(FIT_KEYS, map(float, f))),
                                  "fit_loss": float(res.fun)}, indent=1))
    print(json.dumps(meas, indent=1))
    print("changed from defaults:", changed)


def worker_init(P, A, eye_thr, n):
    global _G
    cv2.setNumThreads(1)
    _G = dict(ctx=Ctx(P, A, 1.0), P=P, eye=eye_thr, mm=mm_frames(), n=n)


def worker(i):
    g = _G
    Y, U, V = read_frame_yuv(g["mm"], i)
    src = yuv_to_rgb(Y, U, V)
    m = cv2.imread(str(CLEAN / f"{i:05d}.png"), 0) > 127
    alpha = feather(m, luma(src), 1.0)
    out, _ = grade_frame(src, alpha, g["ctx"], g["P"], g["eye"])
    planes = rgb_to_yuv8(out, 1234 + i)
    return i, b"".join(p.tobytes() for p in planes)


def cmd_render(a):
    P, A, eye_thr, d = load_params()
    n = len(mm_frames())
    OUT.parent.mkdir(exist_ok=True)
    has_audio = bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                     "-of", "csv=p=0", str(SRC)], capture_output=True, text=True).stdout.strip())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", FPS, "-i", "-"]
    if has_audio:
        cmd += ["-i", str(SRC), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-chroma_sample_location", "left", "-r", FPS, "-movflags", "+faststart", str(OUT)]
    first = a.frames[0] if a.frames else 0
    last = a.frames[1] if a.frames else n
    if a.frames:   # partial test render goes to the workspace, never to outputs/
        cmd[-1] = str(WORK / "test_render.mp4")
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with Pool(a.procs, initializer=worker_init, initargs=(P, A, eye_thr, n)) as pool:
        for k, (i, buf) in enumerate(pool.imap(worker, range(first, last), chunksize=1)):
            enc.stdin.write(buf)
            if k % 20 == 0:
                print(f"frame {i + 1}/{last}  {time.time() - t0:.0f}s", flush=True)
    enc.stdin.close()
    rc = enc.wait()
    print("ffmpeg exit", rc, f"{time.time() - t0:.0f}s")
    return rc


def cmd_sheet(_):
    P, A, eye_thr, d = load_params()
    n = len(mm_frames())
    ctx = Ctx(P, A, 1.0)
    idx = [int(round(f * (n - 1))) for f in (0.08, 0.35, 0.62, 0.92)]
    tw, th = 288, 512
    tiles_top, tiles_bot = [], []
    # "after" frames come from the rendered file, so the sheet shows what was actually delivered
    cap = cv2.VideoCapture(str(OUT))
    after = {}
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        after[i] = fr
    for i in idx:
        src = load_src(i)
        tiles_top.append(cv2.resize((src[..., ::-1] * 255).astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA))
        tiles_bot.append(cv2.resize(after[i], (tw, th), interpolation=cv2.INTER_AREA))
    rep = d["rep_frame"]
    src = load_src(rep)
    m = cv2.imread(str(CLEAN / f"{rep:05d}.png"), 0) > 127
    al = feather(m, luma(src), 1.0)
    ov = src.copy()
    ov = ov * (1 - 0.55 * al[..., None]) + 0.55 * al[..., None] * np.float32([1.0, 0.15, 0.55])
    cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ov8 = np.ascontiguousarray((ov * 255).astype(np.uint8)[..., ::-1])
    cv2.drawContours(ov8, cnt, -1, (0, 255, 255), 3)
    tiles_top.append(cv2.resize(ov8, (tw, th), interpolation=cv2.INTER_AREA))
    ref = cv2.imread(str(WORK / "reference.jpg"))
    tiles_bot.append(cv2.resize(ref, (tw, th), interpolation=cv2.INTER_AREA))
    sheet = np.vstack([np.hstack(tiles_top), np.hstack(tiles_bot)])
    cv2.imwrite(str(WORK / "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("sheet frames", idx, "overlay frame", rep, "->", WORK / "contact_sheet.jpg")


def cmd_check(_):
    def probe(p):
        o = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)],
                                      capture_output=True, text=True).stdout)
        v = next(s for s in o["streams"] if s["codec_type"] == "video")
        au = [s for s in o["streams"] if s["codec_type"] == "audio"]
        return dict(codec=v["codec_name"], profile=v.get("profile"), pix_fmt=v["pix_fmt"], size=f'{v["width"]}x{v["height"]}',
                    fps=v["r_frame_rate"], avg_fps=v["avg_frame_rate"], nb=v.get("nb_frames"), dur=float(v.get("duration") or o["format"]["duration"]),
                    cs=(v.get("color_space"), v.get("color_range"), v.get("color_transfer"), v.get("color_primaries")),
                    audio=[(s["codec_name"], s.get("bit_rate")) for s in au], rotation=v.get("side_data_list"))
    a, b = probe(SRC), probe(OUT)
    print("source", a)
    print("output", b)
    fr = 1001 / 30000
    print("duration diff (s):", round(b["dur"] - a["dur"], 4), "within 1 frame:", abs(b["dur"] - a["dur"]) <= fr)
    print("OK" if (b["codec"] == "h264" and b["pix_fmt"] == "yuv420p" and b["size"] == "1080x1920" and b["fps"] == a["fps"]) else "MISMATCH")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("decode", "post", "measure", "sheet", "check"):
        sp.add_parser(c)
    r = sp.add_parser("render")
    r.add_argument("--procs", type=int, default=4)
    r.add_argument("--frames", type=int, nargs=2, default=None, help="test render of [a,b) to the workspace")
    args = ap.parse_args()
    sys.exit(globals()[f"cmd_{args.cmd}"](args) or 0)
