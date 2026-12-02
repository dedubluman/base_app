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
    "#020B14",  # abyss
    "#061D32",  # deep navy
    "#082B45",  # midnight blue
    "#075365",  # deep teal
    "#087F89",  # cinematic teal
    "#2DA9AD",  # luminous turquoise
    "#48C5C4",  # surface cyan
    "#CFF5EC",  # sun-lit surface
]])
SKIN_RAMP_Y = np.array([0.00, 0.12, 0.30, 0.55, 0.80, 1.00], np.float32)
SKIN_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#07141C",  # shadow, melts into the water
    "#3A2B26",  # warm deep shadow
    "#8E5F47",  # bronze shadow-mid
    "#D49A72",  # approved natural bronze (mid)
    "#F0C79A",  # warm highlight
    "#FFE9C4",  # champagne gold highlight
]])
SHORTS_RAMP_Y = np.array([0.00, 0.20, 0.45, 0.75, 1.00], np.float32)
SHORTS_RAMP_C = np.stack([hex2rgb(h) for h in [
    "#030A18", "#0A2040", "#123A6E", "#2F65A0", "#8DB6DC",
]])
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
        return np.zeros(shape, np.float32)
    return (m > 127).astype(np.float32)


# --- grading -----------------------------------------------------------------
def tsmooth(a: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


class Grader:
    def __init__(self, frames, masks, args):
        self.a = args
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
        self.lo = tsmooth(np.array(lo), args.stat_sigma)
        self.hi = tsmooth(np.array(hi), args.stat_sigma)
        self.sk_mean = tsmooth(fill(sk_gain), args.stat_sigma)
        self.sk_med = tsmooth(fill(np.array(sk_med)[:, None])[:, 0], args.stat_sigma)

    def frame(self, i, src, M):
        a = self.a
        y0 = int(round(self.y0[i])); ch = self.ch
        crop = src[y0:y0 + ch]
        f = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        f = np.clip(f.astype(np.float32) / 255, 0, 1)
        mm = {k: cv2.resize(v[y0:y0 + ch], (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
              for k, v in M.items()}
        Y = luma(f)
        # ---------- water ----------
        yn = np.clip((Y - self.lo[i]) / max(self.hi[i] - self.lo[i], 0.05), 0, 1)
        yn = yn ** a.water_gamma
        water = ramp(yn, WATER_RAMP_Y, WATER_RAMP_C)
        # sun rays / bloom: strengthen the streaks that already exist
        yb = blur(yn, 2.0) - blur(yn, 38.0)
        top = np.clip(1.15 - np.linspace(0, 1, OUT_H, dtype=np.float32), 0, 1)[:, None] ** 1.5
        ray = np.clip(yb * 3.2, 0, 1) * top * (1 - mm["body"])
        gold = np.array([1.0, 0.93, 0.72], np.float32)
        water = 1 - (1 - water) * (1 - ray[..., None] * gold * a.ray_gain)
        glow = blur(np.clip(yn - 0.72, 0, 1) * (1 - blur(mm["body"], 25).clip(0, 1) ** 0.3), 28)
        water = 1 - (1 - water) * (1 - glow[..., None] * np.array([1, .95, .8], np.float32) * a.bloom)
        # ---------- skin ----------
        g = np.clip(a.skin_target / np.maximum(self.sk_mean[i], 1e-3), 0.6, a.gain_max)
        g = g / g[1] * 1.0
        sk = np.clip(f * g, 0, 1)
        ys = luma(sk)
        k = np.clip(a.skin_mid / max(self.sk_med[i] * (luma(g * self.sk_mean[i]) / max(self.sk_mean[i].mean(), 1e-3)), 1e-3), 0.7, a.exp_max)
        ys_n = np.clip(ys * k, 0, 1)
        ys_n = 0.5 * ys_n + 0.5 * ys_n * ys_n * (3 - 2 * ys_n)      # gentle S-curve
        local = ys_n - blur(ys_n, 10.0)          # existing caustics / texture
        ys_n = np.clip(ys_n + a.caustic_boost * np.clip(local, 0, 0.12), 0, 1)
        skin = ramp(ys_n ** a.skin_gamma, SKIN_RAMP_Y, SKIN_RAMP_C)
        skin = 0.92 * skin + 0.08 * np.clip(sk * k, 0, 1)
        skin = skin + (np.array([1.0, 0.70, 0.40], np.float32) * (smoothstep(0.03, 0.14, local) * a.gold)[..., None])
        skin = np.clip(skin, 0, 1)
        # ---------- shorts / gear ----------
        sh = ramp(np.clip(Y / max(np.percentile(Y[mm["shorts"] > .5], 60), 0.05) * 0.24, 0, 1)
                  if (mm["shorts"] > .5).sum() > 500 else Y, SHORTS_RAMP_Y, SHORTS_RAMP_C)
        gear = ramp(np.clip(Y * 1.3, 0, 1), GEAR_RAMP_Y, GEAR_RAMP_C)
        # ---------- compose with feathered mattes ----------
        body = blur(cv2.erode(mm["body"], np.ones((3, 3), np.uint8)), a.feather)
        ws_raw = mm["shorts"]
        # No SAM mask for the dive mask/snorkel (by request): dark equipment inside the
        # diver silhouette is protected by luminance relative to the skin level instead.
        bsel = mm["body"] > 0.5
        ref = float(np.percentile(Y[bsel], 65)) if bsel.sum() > 2000 else 0.3
        Yb = blur(Y, 1.0)
        inner = cv2.erode(mm["body"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        dark = (1 - smoothstep(0.38 * ref, 0.62 * ref, Yb)) * (1 - ws_raw) * inner
        ws = blur(mm["shorts"], 1.2)
        wg = blur(np.maximum.reduce([mm["watch"], mm["stick"], blur(dark, 1.5)]), 1.2)
        wk = np.clip(1 - ws - wg, 0, 1)
        subj = skin * wk[..., None] + sh * ws[..., None] + gear * wg[..., None]
        subj = subj / np.maximum(wk + ws + wg, 1e-3)[..., None]
        out = water * (1 - body[..., None]) + subj * body[..., None]
        # filmic shoulder + gentle contrast
        t = 0.82
        out = np.where(out > t, t + (1 - t) * (1 - np.exp(-(out - t) / (1 - t))), out)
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
    ap.add_argument("--water-gamma", type=float, default=1.6)
    ap.add_argument("--ray-gain", type=float, default=0.55)
    ap.add_argument("--bloom", type=float, default=0.30)
    ap.add_argument("--skin-target", type=float, nargs=3, default=[0.83, 0.60, 0.45])
    ap.add_argument("--skin-mid", type=float, default=0.36)
    ap.add_argument("--skin-gamma", type=float, default=1.15)
    ap.add_argument("--gain-max", type=float, default=3.0)
    ap.add_argument("--exp-max", type=float, default=1.7)
    ap.add_argument("--caustic-boost", type=float, default=1.2)
    ap.add_argument("--gold", type=float, default=0.18)
    ap.add_argument("--feather", type=float, default=1.6)
    a = ap.parse_args()
    a.skin_target = np.array(a.skin_target, np.float32)
    stem = a.input.stem
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
         "-of", "json", str(a.input)], capture_output=True, text=True).stdout)["streams"][0]
    W, H = info["width"], info["height"]
    frames = list(decode(a.input, W, H))
    n = len(frames)
    parts = ["body", "skin", "shorts", "watch", "stick"]
    masks = {}
    for p in parts:
        masks[p] = np.stack([load_mask(p, stem, i, (H, W)) for i in range(n)]).astype(np.float32) \
            if p != "skin" else None
    if masks["skin"] is None:
        o = np.maximum.reduce([masks[k] for k in ("shorts", "watch", "stick")])
        masks["skin"] = np.clip(masks["body"] - o, 0, 1)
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
