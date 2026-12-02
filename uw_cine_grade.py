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

class Grader:
    def __init__(self, frames, masks, args):
        self.a = args
        self.debug = None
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
        # ---- per-frame statistics (smoothed over time => no flicker) ----
        lo, hi, sk_gain, sk_med = [], [], [], []
        for i in range(n):
            f = frames[i].astype(np.float32) / 255
            y = luma(f)
            body = masks["body"][i] > 0
            bg = y[~cv2.dilate(body.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)]
            if bg.size < 1000:
                bg = y.ravel()
            lo.append(np.percentile(bg, 1.0)); hi.append(np.percentile(bg, 99.5))
            sk = (masks["skin"][i] > 0)
            sk = cv2.erode(sk.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if sk.sum() > 800:
                px = f[sk]
                m = px.mean(0)
                sk_gain.append(m); sk_med.append(np.median(luma(px)))
            else:
                sk_gain.append(np.array([np.nan] * 3)); sk_med.append(np.nan)
        def fill(a):
            a = np.array(a, np.float64)
            idx = np.arange(len(a))
            for c in range(a.shape[1] if a.ndim > 1 else 1):
                v = a[:, c] if a.ndim > 1 else a
                ok = ~np.isnan(v)
                v[:] = np.interp(idx, idx[ok], v[ok])
            return a
        # per-region skin colour (face / torso / arms / legs / hands), smoothed over time
        self.part_gain = {}
        for part in ("face", "torso", "arms", "legs", "hands"):
            if part not in masks:
                continue
            vals = []
            for i in range(n):
                m = cv2.erode((masks[part][i] > 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                m &= masks["skin"][i] > 0
                vals.append((frames[i][m].astype(np.float32) / 255).mean(0) if m.sum() > 400 else np.full(3, np.nan))
            v = np.array(vals, np.float64)
            if np.isnan(v).all():
                continue
            idx = np.arange(n)
            for c in range(3):
                ok = ~np.isnan(v[:, c]); v[:, c] = np.interp(idx, idx[ok], v[ok, c])
            v = tsmooth(v, args.stat_sigma)
            gains = []
            for i in range(n):
                gg = np.clip(args.skin_target / np.maximum(v[i], 1e-3), 0.6, args.gain_max)
                gains.append((gg / gg[1]).astype(np.float32))
            self.part_gain[part] = gains
        self.lo = tsmooth(np.array(lo), args.stat_sigma)
        self.hi = tsmooth(np.array(hi), args.stat_sigma)
        self.sk_mean = tsmooth(fill(sk_gain), args.stat_sigma)
        self.sk_med = tsmooth(fill(np.array(sk_med)[:, None])[:, 0], args.stat_sigma)

    def frame(self, i, src, M):
        a = self.a
        y0 = int(round(self.y0[i])); ch = self.ch
        f = cv2.resize(src[y0:y0 + ch], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        f = np.clip(f.astype(np.float32) / 255, 0, 1)
        mm = {k: cv2.resize(v[y0:y0 + ch].astype(np.float32), (OUT_W, OUT_H),
                            interpolation=cv2.INTER_LINEAR) for k, v in M.items() if k in self.use}
        zero = np.zeros((OUT_H, OUT_W), np.float32)
        get = lambda k: mm.get(k, zero)
        Y = luma(f)

        # ---------------- alpha matte (edge-snapped) + colour decontamination ----------------
        hard = (get("body") > 0.5).astype(np.uint8)
        inner = cv2.erode(hard, ell(7)).astype(np.float32)
        outer = 1 - cv2.dilate(hard, ell(7)).astype(np.float32)
        al = np.clip(guided(Y, get("body"), a.matte_r, a.matte_eps), 0, 1)
        al = smoothstep(0.12, 0.88, al)
        alpha = np.where(inner > 0.5, 1.0, np.where(outer > 0.5, 0.0, al)).astype(np.float32)
        # background colours extended under/into the subject, foreground colours extended outward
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

        # ---------------- skin (per-region cast correction) ----------------
        g_all = np.clip(a.skin_target / np.maximum(self.sk_mean[i], 1e-3), 0.6, a.gain_max)
        g_all = g_all / g_all[1]
        gmap = np.broadcast_to(g_all, F.shape).copy()
        wsum = np.zeros((OUT_H, OUT_W), np.float32)
        gp = np.zeros_like(F)
        for part, gk in self.part_gain.items():
            if part in mm and self.part_gain[part][i] is not None:
                wp = blur(mm[part], 3.0)
                gp += wp[..., None] * self.part_gain[part][i]
                wsum += wp
        if wsum.max() > 0:
            wsum = np.clip(wsum, 0, 1)
            gmap = gmap * (1 - wsum[..., None]) + (gp / np.maximum(wsum, 1e-3)[..., None]) * wsum[..., None]
        sk = np.clip(F * gmap, 0, 1)
        ys = luma(sk)
        k = np.clip(a.skin_mid / max(self.sk_med[i] * (luma(g_all * self.sk_mean[i]) / max(self.sk_mean[i].mean(), 1e-3)), 1e-3), 0.7, a.exp_max)
        kmap = np.full(ys.shape, k, np.float32)
        kw = np.zeros(ys.shape, np.float32)
        kp_sum = np.zeros(ys.shape, np.float32)
        for part in ("face", "torso", "arms", "legs", "hands"):
            if part not in mm:
                continue
            sel = mm[part] > 0.5
            if sel.sum() < 800:
                continue
            kp = float(np.clip(a.skin_mid / max(float(np.median(ys[sel])), 1e-3), 0.5, 1.8))
            wp = blur(mm[part], 4.0)
            kp_sum += wp * kp
            kw += wp
        kw = np.clip(kw, 0, 1)
        kmap = kmap * (1 - 0.85 * kw) + 0.85 * (kp_sum / np.maximum(kw, 1e-3)) * kw * (kw > 0)
        ys_n = np.clip(ys * kmap, 0, 1)
        ys_n = np.where(ys_n > 0.5, 0.5 + 0.40 * np.tanh((ys_n - 0.5) / 0.40), ys_n)   # highlight roll-off
        ys_n = 0.6 * ys_n + 0.4 * ys_n * ys_n * (3 - 2 * ys_n)
        # existing caustics: band-pass of the footage's own light pattern
        dog = blur(ys_n, 1.6) - blur(ys_n, 9.0)
        caus = np.clip(dog, 0, 0.14)
        ys_c = np.clip(ys_n + a.caustic_boost * caus, 0, 1)
        skin = ramp(ys_c ** a.skin_gamma, SKIN_RAMP_Y, SKIN_RAMP_C)
        skin = (1 - a.chroma_keep) * skin + a.chroma_keep * (sk * (ys_c / np.maximum(ys, 1e-3))[..., None]).clip(0, 1)
        cg = np.array([1.0, 0.82, 0.55], np.float32)       # champagne gold
        skin = 1 - (1 - skin) * (1 - (caus / 0.14)[..., None] ** 1.2 * cg * a.gold)
        skin = np.clip(skin, 0, 1)

        # ---------------- shorts / gear ----------------
        shm = get("shorts")
        if (shm > .5).sum() > 500:
            sh = ramp(np.clip(YF / max(np.percentile(YF[shm > .5], 60), 0.05) * 0.24, 0, 1), SHORTS_RAMP_Y, SHORTS_RAMP_C)
        else:
            sh = ramp(np.clip(YF, 0, 1), SHORTS_RAMP_Y, SHORTS_RAMP_C)
        gear = ramp(np.clip(YF * 1.3, 0, 1), GEAR_RAMP_Y, GEAR_RAMP_C)
        ws = blur(shm, 1.2)
        wh = blur(get("hair"), 2.2) * 0.85
        hairc = ramp(np.clip(YF * 1.6 + 0.04, 0, 1), HAIR_RAMP_Y, HAIR_RAMP_C)
        bsel = hard > 0
        ref = float(np.percentile(YF[bsel], 65)) if bsel.sum() > 2000 else 0.3
        inn = cv2.erode(hard, ell(8)).astype(np.float32)
        dark = (1 - smoothstep(0.38 * ref, 0.62 * ref, blur(YF, 1.0))) * (1 - shm) * inn \
            if a.dark_gear_rule else zero
        wg = blur(np.maximum.reduce([get("watch"), get("stick"), blur(dark, 1.5)]), 1.2)
        wh = wh * (1 - wg)
        wk = np.clip(1 - ws - wg - wh, 0, 1)
        subj = skin * wk[..., None] + sh * ws[..., None] + gear * wg[..., None] + hairc * wh[..., None]
        subj = subj / np.maximum(wk + ws + wg + wh, 1e-3)[..., None]

        out = water * (1 - alpha[..., None]) + subj * alpha[..., None]
        t = 0.84
        out = np.where(out > t, t + (1 - t) * (1 - np.exp(-(out - t) / (1 - t))), out)
        if self.debug is not None:
            self.debug[i] = alpha
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=REPO / "inputs/diver.mov")
    ap.add_argument("--output", type=Path, default=REPO / "output/diver_cinematic_1080p.mp4")
    ap.add_argument("--frames", default=None, help="a:b debug range (no encode, writes PNGs)")
    ap.add_argument("--debug-dir", type=Path, default=None)
    ap.add_argument("--static-crop", action="store_true")
    ap.add_argument("--pan-sigma", type=float, default=14)
    ap.add_argument("--stat-sigma", type=float, default=9)
    ap.add_argument("--water-gamma", type=float, default=1.45)
    ap.add_argument("--ray-gain", type=float, default=0.75)
    ap.add_argument("--bloom", type=float, default=0.22)
    ap.add_argument("--skin-target", type=float, nargs=3, default=[0.80, 0.62, 0.52])
    ap.add_argument("--skin-mid", type=float, default=0.36)
    ap.add_argument("--skin-gamma", type=float, default=1.15)
    ap.add_argument("--gain-max", type=float, default=3.0)
    ap.add_argument("--exp-max", type=float, default=1.7)
    ap.add_argument("--caustic-boost", type=float, default=1.0)
    ap.add_argument("--gold", type=float, default=0.30)
    ap.add_argument("--only-parts", default=None, help="comma list; restrict which masks are loaded")
    ap.add_argument("--matte-r", type=int, default=5)
    ap.add_argument("--matte-eps", type=float, default=2e-3)
    ap.add_argument("--chroma-keep", type=float, default=0.08)
    ap.add_argument("--no-dark-gear-rule", dest="dark_gear_rule", action="store_false",
                    help="disable the luminance protection of dark equipment (mask/snorkel: no SAM mask by request)")
    a = ap.parse_args()
    a.skin_target = np.array(a.skin_target, np.float32)
    stem = a.input.stem
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
         "-of", "json", str(a.input)], capture_output=True, text=True).stdout)["streams"][0]
    W, H = info["width"], info["height"]
    frames = list(decode(a.input, W, H))
    n = len(frames)
    avail = [p for p in ("body", "shorts", "watch", "stick", "hair", "face", "torso", "arms", "legs", "hands")
             if (REPO / "masks" / f"{stem}__{p}" / "subject").exists()]
    if a.only_parts:
        avail = [p for p in avail if p in a.only_parts.split(",")]
    masks = {p: np.stack([load_mask(p, stem, i, (H, W)) for i in range(n)]) for p in avail}
    if "hair" in masks:   # reject implausible hair masks (e.g. SAM grabbing the whole head)
        ar = masks["hair"].reshape(n, -1).sum(1).astype(np.float64)
        med = np.median(ar[ar > 60]) if (ar > 60).any() else 0
        bad = (ar < 60) | (ar > 2.2 * med) | (ar < 0.35 * med)
        masks["hair"][bad] = 0
        print(f"[grade] hair mask rejected on {int(bad.sum())} frames: {np.nonzero(bad)[0].tolist()[:30]}", flush=True)
    o = np.maximum.reduce([masks[k] for k in ("shorts", "watch", "stick", "hair") if k in masks])
    masks["skin"] = (masks["body"] & (1 - o)).astype(np.uint8)
    print("[grade] masks:", sorted(masks), flush=True)
    print(f"[grade] {n} frames {W}x{H}", flush=True)
    G = Grader(frames, masks, a)
    print("[grade] crop y0 range", G.y0.min(), G.y0.max(), "h", G.ch, flush=True)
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
