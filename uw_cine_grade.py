#!/usr/bin/env python3
"""Cinematic underwater grade (deep teal / midnight navy / golden sun) driven by
SAM 3.1 part masks, reframed to 1920x1080 and encoded as H.264 MP4.

Inputs
    inputs/<stem>.mov                    source clip
    masks/<stem>__<part>/subject/NNNNN.png   0/255 masks, source resolution
        parts: body (diver incl. gear), skin, shorts, gear (mask+snorkel),
               watch, stick   (any missing part is treated as empty)

Everything is deterministic image processing: no generative step.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

REPO = Path(__file__).resolve().parent
OUT_W, OUT_H = 1920, 1080


def hex2rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


# --- palette (gamma-encoded sRGB/Rec.709-ish 0..1) ---------------------------
WATER_RAMP_Y = np.array([0.00, 0.10, 0.24, 0.40, 0.58, 0.76, 0.90, 1.00], np.float32)
WATER_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#04121F",  # abyss (shadow detail kept)
    "#061D32",  # deep navy
    "#082B45",  # midnight blue
    "#075365",  # deep teal
    "#087F89",  # cinematic teal
    "#2DA9AD",  # luminous turquoise
    "#58CAC4",  # surface turquoise
    "#E4F6E6",  # sun-lit surface
]])
SKIN_RAMP_Y = np.array([0.00, 0.12, 0.30, 0.55, 0.80, 1.00], np.float32)
SKIN_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#08141B",  # shadow, melts into the water
    "#33282A",  # deep shadow
    "#85604F",  # brown shadow-mid
    "#C28D6B",  # natural warm brown (mid), less orange than #D49A72
    "#E3BF9C",  # soft amber highlight
    "#F0D8B6",  # champagne highlight
]])
SHORTS_RAMP_Y = np.array([0.00, 0.20, 0.45, 0.75, 1.00], np.float32)
SHORTS_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#040C1A", "#0A1D3A", "#102F58", "#244C7C", "#7FA3C9",
]])
HAIR_RAMP_Y = np.array([0.0, 0.3, 0.65, 1.0], np.float32)
HAIR_RAMP_C = np.stack([hex2rgb(h) for h in ["#0B1218", "#2A211B", "#5C4636", "#A38B70"]])
GEAR_RAMP_Y = np.array([0.0, 0.25, 0.6, 1.0], np.float32)
GEAR_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#02070C", "#0B151D", "#2A3A45", "#8FA6B2",
]])


def ramp(y: np.ndarray, xs: np.ndarray, cs: np.ndarray) -> np.ndarray:
    y = np.clip(y, 0, 1)
    out = np.empty(y.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(y, xs, cs[:, c])
    return out


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def smoothstep(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


# --- IO ----------------------------------------------------------------------
def decode(path: Path, w: int, h: int):
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "fatal", "-i", str(path), "-fps_mode", "passthrough",
         "-vf", "scale=in_range=tv:in_color_matrix=bt709,format=rgb24",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
    size = w * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    proc.wait()


def load_mask(part: str, stem: str, i: int, shape) -> np.ndarray:
    p = REPO / "masks" / f"{stem}__{part}" / "subject" / f"{i:05d}.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return np.zeros(shape, np.uint8)
    return (m > 127).astype(np.uint8)


# --- grading -----------------------------------------------------------------
def tsmooth(a: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)



def guided(I, p, r, eps):
    """He et al. guided filter (box-filter form); I, p float32 H x W."""
    k = (2 * r + 1, 2 * r + 1)
    bf = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = bf(I), bf(p)
    a = (bf(I * p) - mI * mp) / (bf(I * I) - mI * mI + eps)
    b = mp - a * mI
    return bf(a) * I + bf(b)


def extend(img, w, sigma, fill_sigma=40.0):
    """Normalised convolution at 1/4 scale: spread the colours of img where
    w ~ 1 into the places where w ~ 0 (colour extension used to
    decontaminate edge pixels)."""
    h, wd = w.shape
    sm = (wd // 4, h // 4)
    num = cv2.resize(img * w[..., None], sm, interpolation=cv2.INTER_AREA)
    den = cv2.resize(w, sm, interpolation=cv2.INTER_AREA)
    out = []
    for sg in (sigma / 4, fill_sigma / 4):
        n = cv2.GaussianBlur(num, (0, 0), sg)
        d = cv2.GaussianBlur(den, (0, 0), sg)
        out.append((n / (d[..., None] + 1e-5), d))
    (r1, d1), (r2, d2) = out
    t = np.clip(d1 / 0.08, 0, 1)[..., None]
    r = r1 * t + r2 * (1 - t)
    return cv2.resize(r, (wd, h), interpolation=cv2.INTER_LINEAR)


def ell(px):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))

def tone(x):
    """Global tone curve shared by every subject pixel (face included)."""
    x = np.clip(x, 0, 1.5)
    x = np.where(x > 0.5, 0.5 + 0.40 * np.tanh((x - 0.5) / 0.40), x)      # highlight roll-off
    return 0.6 * x + 0.4 * x * x * (3 - 2 * x)


def head_zones(masks, n):
    """Face protection WITHOUT a face mask: the head zone is whatever part of the
    diver is not claimed by a confident SAM part mask (torso, arms, hands, legs,
    shorts, watch, stick, hair) and hangs together with the hair. Face, neck, ears,
    mask and snorkel all land here, and none of them gets any local processing."""
    hair = masks["hair"]
    ok = [i for i in range(n) if hair[i].any()]
    zones = np.zeros_like(masks["body"])
    if not ok:
        return zones
    known = np.zeros_like(masks["body"])
    for k in ("torso", "arms", "hands", "legs", "shorts", "watch", "stick", "hair"):
        if k in masks:
            known |= masks[k]
    for i in range(n):
        j = i if hair[i].any() else min(ok, key=lambda t: abs(t - i))
        R = (masks["body"][i] & (1 - known[i])).astype(np.uint8)
        R = cv2.morphologyEx(R, cv2.MORPH_OPEN, ell(3))
        seed = cv2.dilate(hair[j].astype(np.uint8), ell(25))
        cnt, lab = cv2.connectedComponents(R)
        keep = np.unique(lab[(seed > 0) & (R > 0)])
        keep = keep[keep > 0]
        H0 = np.isin(lab, keep).astype(np.uint8)
        zones[i] = H0 if H0.sum() >= 800 else 0
    return zones


class Grader:
    def __init__(self, frames, masks, head, args):
        self.a = args
        self.head = head
        self.use = set(masks.keys())
        n = len(frames)
        H, W = frames[0].shape[:2]
        # ---- reframe: 16:9 window, vertical position follows the diver ----
        ch = int(round(W * 9 / 16))
        top = np.zeros(n)
        for i in range(n):
            ys = np.nonzero(masks["body"][i].any(1))[0]
            top[i] = ys.min() if len(ys) else 0
        top = tsmooth(top, args.pan_sigma)
        y0 = np.clip(top - 0.10 * ch, 0, H - ch)
        if args.static_crop:
            y0[:] = y0.mean()
        self.y0, self.ch, self.W = y0, ch, W

        def fill(v):
            v = np.array(v, np.float64)
            idx = np.arange(len(v))
            for c in range(v.shape[1]):
                okk = ~np.isnan(v[:, c])
                v[:, c] = np.interp(idx, idx[okk], v[okk, c])
            return v

        # ---- water + torso statistics, smoothed over time (no flicker) ----
        lo, hi, tmean = [], [], []
        for i in range(n):
            f = frames[i].astype(np.float32) / 255
            y = luma(f)
            body = masks["body"][i] > 0
            bg = y[~cv2.dilate(body.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)]
            if bg.size < 1000:
                bg = y.ravel()
            lo.append(np.percentile(bg, 1.0)); hi.append(np.percentile(bg, 99.5))
            tm = cv2.erode(masks["torso"][i], np.ones((5, 5), np.uint8)).astype(bool) & (head[i] == 0)
            tmean.append(f[tm].mean(0) if tm.sum() > 800 else np.full(3, np.nan))
        self.lo = tsmooth(np.array(lo), args.stat_sigma)
        self.hi = tsmooth(np.array(hi), args.stat_sigma)
        tmean = tsmooth(fill(tmean), args.stat_sigma)
        r = args.skin_target / np.maximum(tmean, 1e-3)
        r = r / r[:, 1:2]                                           # colour ratio first (G = 1) ...
        self.gain = np.clip(r, 0.7, args.gain_max).astype(np.float32)   # ... then limit; one global gain per frame
        tmed = []
        for i in range(n):
            tm = cv2.erode(masks["torso"][i], np.ones((5, 5), np.uint8)).astype(bool) & (head[i] == 0)
            tmed.append([np.median(luma(frames[i][tm].astype(np.float32) / 255 * self.gain[i])) if tm.sum() > 800 else np.nan] * 3)
        tmed = tsmooth(fill(tmed), args.stat_sigma)[:, 0]
        self.k = np.clip(args.skin_mid / np.maximum(tmed, 1e-3), 0.7, args.exp_max).astype(np.float32)

    def frame(self, i, src, M):
        a = self.a
        y0 = int(round(self.y0[i])); ch = self.ch
        f = cv2.resize(src[y0:y0 + ch], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        f = np.clip(f.astype(np.float32) / 255, 0, 1)
        mm = {k: cv2.resize(v[y0:y0 + ch].astype(np.float32), (OUT_W, OUT_H),
                            interpolation=cv2.INTER_LINEAR) for k, v in M.items() if k in self.use}
        h0 = cv2.resize(self.head[i][y0:y0 + ch].astype(np.float32), (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        zero = np.zeros((OUT_H, OUT_W), np.float32)
        get = lambda k: mm.get(k, zero)
        Y = luma(f)
        # head protection weights: Hs (wide, switches local processing off), Hc (core)
        Hs = np.clip(blur(cv2.dilate((h0 > 0.5).astype(np.uint8), ell(10)).astype(np.float32), 7.0), 0, 1)
        Hc = blur((h0 > 0.5).astype(np.float32), 3.0)

        # ---------------- alpha matte (edge-snapped) + colour decontamination ----------------
        hard = (get("body") > 0.5).astype(np.uint8)
        inner = cv2.erode(hard, ell(7)).astype(np.float32)
        outer = 1 - cv2.dilate(hard, ell(7)).astype(np.float32)
        al = np.clip(guided(Y, get("body"), a.matte_r, a.matte_eps), 0, 1)
        al = smoothstep(0.12, 0.88, al)
        alpha = np.where(inner > 0.5, 1.0, np.where(outer > 0.5, 0.0, al)).astype(np.float32)
        wB = (1 - cv2.dilate(hard, ell(5)).astype(np.float32))
        B = extend(f, wB, 10.0)
        dil = cv2.GaussianBlur(cv2.dilate(hard, ell(5)).astype(np.float32), (0, 0), 2.0)
        Bsrc = f * (1 - dil[..., None]) + B * dil[..., None]
        wF = cv2.erode(hard, ell(5)).astype(np.float32)
        Fx = extend(f, wF, 5.0)
        win = cv2.GaussianBlur(cv2.erode(hard, ell(4)).astype(np.float32), (0, 0), 2.5)
        F = f * win[..., None] + Fx * (1 - win[..., None])
        YF = luma(F)
        YB = luma(Bsrc)

        # ---------------- water ----------------
        yn = np.clip((YB - self.lo[i]) / max(self.hi[i] - self.lo[i], 0.05), 0, 1) ** a.water_gamma
        water = ramp(yn, WATER_RAMP_Y, WATER_RAMP_C)
        yb = blur(yn, 2.0) - blur(yn, 38.0)
        top = np.clip(1.15 - np.linspace(0, 1, OUT_H, dtype=np.float32), 0, 1)[:, None] ** 1.5
        ray = np.clip(yb * 3.0, 0, 1) * top
        gold = np.array([1.0, 0.90, 0.66], np.float32)
        water = 1 - (1 - water) * (1 - ray[..., None] * gold * a.ray_gain)
        glow = blur(np.clip(yn - 0.74, 0, 1), 28)
        water = 1 - (1 - water) * (1 - glow[..., None] * np.array([1, .94, .78], np.float32) * a.bloom)

        # ---------------- subject: ONE global correction for every pixel (face included) ----------------
        # global white balance: full strength in the lights, fading out in deep shadow so that dark
        # pixels (cap, mask, shadows) keep a neutral hue instead of being pushed red
        fade = smoothstep(0.02, 0.22, YF)[..., None]
        sk = np.clip(F * (1 + (self.gain[i] - 1) * fade), 0, 1)
        ys = luma(sk)
        kmap = np.full(ys.shape, self.k[i], np.float32)
        kw = np.zeros(ys.shape, np.float32); kps = np.zeros(ys.shape, np.float32)
        for part in ("torso", "arms", "hands", "legs"):      # regional exposure, never inside the head zone
            if part not in mm:
                continue
            sel = (mm[part] > 0.5) & (Hs < 0.05)
            if sel.sum() < 800:
                continue
            kp = float(np.clip(a.skin_mid / max(float(np.median(ys[sel])), 1e-3), 0.5, 1.8))
            wp = blur(mm[part], 10.0) * (1 - Hs)
            kps += wp * kp; kw += wp
        kw = np.clip(kw, 0, 1)
        kmap = kmap * (1 - 0.85 * kw) + 0.85 * (kps / np.maximum(kw, 1e-3)) * kw * (kw > 0)
        xt = tone(ys * kmap)
        skg = np.clip(sk * np.minimum(xt / np.maximum(ys, 1e-3), 3.0)[..., None], 0, 1)
        # ---- local enhancement (body only; weight is 0 inside the head zone) ----
        E = (1 - Hs)[..., None]
        dog = blur(xt, 1.6) - blur(xt, 9.0)                      # the footage's own caustic pattern
        caus = np.clip(dog, 0, 0.14)
        enh = (1 - a.ramp_mix) * skg + a.ramp_mix * ramp(np.clip(xt, 0, 1) ** a.skin_gamma, SKIN_RAMP_Y, SKIN_RAMP_C)
        cg = np.array([1.0, 0.82, 0.55], np.float32)
        enh = 1 - (1 - enh) * (1 - ((caus / 0.14) ** 1.2)[..., None] * cg * a.gold)
        skin = np.clip(skg + E * (enh - skg), 0, 1)

        # ---------------- hair: its own mask, original colour kept ----------------
        Yg = luma(skg)
        dl = blur(Yg, 1.0) - blur(Yg, 5.0)
        hairc = skg * (1 + a.hair_contrast * dl / np.maximum(Yg, 0.06))[..., None]
        hairc = np.clip(hairc + (np.clip(Yg - 0.30, 0, 1) * a.hair_warm)[..., None] * np.array([0.6, 0.35, 0.12], np.float32), 0, 1)
        wh = blur(get("hair"), 1.5) * (1 - Hc)

        # ---------------- shorts / gear ----------------
        shm = get("shorts")
        if (shm > .5).sum() > 500:
            sh = ramp(np.clip(YF / max(np.percentile(YF[shm > .5], 60), 0.05) * 0.24, 0, 1), SHORTS_RAMP_Y, SHORTS_RAMP_C)
        else:
            sh = ramp(np.clip(YF, 0, 1), SHORTS_RAMP_Y, SHORTS_RAMP_C)
        gear = ramp(np.clip(YF * 1.3, 0, 1), GEAR_RAMP_Y, GEAR_RAMP_C)
        ws = blur(shm, 1.2)
        wg = blur(np.maximum(get("watch"), get("stick")), 1.2) * (1 - Hs)
        wh = wh * (1 - wg)
        wk = np.clip(1 - ws - wg - wh, 0, 1)
        subj = skin * wk[..., None] + sh * ws[..., None] + gear * wg[..., None] + hairc * wh[..., None]
        subj = subj / np.maximum(wk + ws + wg + wh, 1e-3)[..., None]

        out = water * (1 - alpha[..., None]) + subj * alpha[..., None]
        t = 0.84
        out = np.where(out > t, t + (1 - t) * (1 - np.exp(-(out - t) / (1 - t))), out)
        if getattr(self, "keep", None) is not None:
            self.keep[i] = (f, subj, Hs)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=REPO / "inputs/diver.mov")
    ap.add_argument("--output", type=Path, default=REPO / "output/diver_cinematic_1080p_v3.mp4")
    ap.add_argument("--frames", default=None, help="a:b or i,j,k debug frames (no encode, writes PNGs)")
    ap.add_argument("--debug-dir", type=Path, default=None)
    ap.add_argument("--static-crop", action="store_true")
    ap.add_argument("--pan-sigma", type=float, default=14)
    ap.add_argument("--stat-sigma", type=float, default=9)
    ap.add_argument("--water-gamma", type=float, default=1.45)
    ap.add_argument("--ray-gain", type=float, default=0.75)
    ap.add_argument("--bloom", type=float, default=0.22)
    ap.add_argument("--skin-target", type=float, nargs=3, default=[0.80, 0.63, 0.54])
    ap.add_argument("--skin-mid", type=float, default=0.36)
    ap.add_argument("--skin-gamma", type=float, default=1.15)
    ap.add_argument("--ramp-mix", type=float, default=0.15)
    ap.add_argument("--gain-max", type=float, default=3.6)
    ap.add_argument("--exp-max", type=float, default=1.4)
    ap.add_argument("--gold", type=float, default=0.30)
    ap.add_argument("--hair-contrast", type=float, default=0.8)
    ap.add_argument("--hair-warm", type=float, default=0.25)
    ap.add_argument("--only-parts", default=None, help="comma list; restrict which masks are loaded")
    ap.add_argument("--matte-r", type=int, default=5)
    ap.add_argument("--matte-eps", type=float, default=2e-3)
    a = ap.parse_args()
    a.skin_target = np.array(a.skin_target, np.float32)
    stem = a.input.stem
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
         "-of", "json", str(a.input)], capture_output=True, text=True).stdout)["streams"][0]
    W, H = info["width"], info["height"]
    frames = list(decode(a.input, W, H))
    n = len(frames)
    # NOTE: there is deliberately no face mask and no snorkel/mask mask.
    avail = [p for p in ("body", "shorts", "watch", "stick", "hair", "torso", "arms", "legs", "hands")
             if (REPO / "masks" / f"{stem}__{p}" / "subject").exists()]
    if a.only_parts:
        avail = [p for p in avail if p in a.only_parts.split(",")]
    masks = {p: np.stack([load_mask(p, stem, i, (H, W)) for i in range(n)]) for p in avail}
    ar = masks["hair"].reshape(n, -1).sum(1).astype(np.float64)       # implausible hair masks are dropped
    med = np.median(ar[ar > 60]) if (ar > 60).any() else 0
    bad = (ar < 60) | (ar > 2.2 * med) | (ar < 0.35 * med)
    masks["hair"][bad] = 0
    for i in range(n):                                   # keep only the main hair region (drop stray islands)
        if masks["hair"][i].any():
            cnt, lab, st, _ = cv2.connectedComponentsWithStats(masks["hair"][i], connectivity=8)
            masks["hair"][i] = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    print(f"[grade] masks: {sorted(masks)}; hair mask rejected on {int(bad.sum())} frames", flush=True)
    head = head_zones(masks, n)
    print(f"[grade] head zone area median {int(np.median(head.reshape(n, -1).sum(1)))} px", flush=True)
    G = Grader(frames, masks, head, a)
    print("[grade] crop y0 range", round(float(G.y0.min())), round(float(G.y0.max())), "h", G.ch, flush=True)
    rng = range(n)
    if a.frames:
        rng = [int(x) for x in a.frames.split(",")] if "," in a.frames else range(*map(int, a.frames.split(":")))
    enc = None
    if not a.frames:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        enc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{OUT_W}x{OUT_H}", "-framerate", "30000/1001", "-i", "-", "-i", str(a.input),
             "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-c:a", "copy", "-movflags", "+faststart", str(a.output)], stdin=subprocess.PIPE)
    rs = np.random.default_rng(1)
    for i in rng:
        out = G.frame(i, frames[i], {k: masks[k][i] for k in masks})
        out = out + (rs.random(out.shape[:2] + (1,), dtype=np.float32) - rs.random(out.shape[:2] + (1,), dtype=np.float32)) / 255
        u8 = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
        if enc:
            enc.stdin.write(u8.tobytes())
        else:
            a.debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.debug_dir / f"{i:05d}.png"), u8[..., ::-1])
        if i % 20 == 0:
            print("[grade] frame", i, flush=True)
    if enc:
        enc.stdin.close(); enc.wait()


if __name__ == "__main__":
    main()
