#!/usr/bin/env python3
"""Mask-guided cinematic underwater grade + 1080p H.264 export.

Per frame (float32, BT.709 display RGB):
  1. global look  (fitted 3x3 mix + per-channel curves from the reference pairs)
  2. regional residuals through SAM-derived alphas:
       stone  -> stone residual look (cool slate, warm sand highlights) + micro-contrast
       water  -> water residual look (abyssal navy / petrol teal)
       fish   -> contrast/separation protection (keeps silhouettes crisp)
       grass  -> mild darkening/desaturation so blades keep texture
  3. TPDF dither, scale to 1080 high, pillarbox to 1920x1080, libx264 yuv420p, source audio copied.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwgrade.look import GlobalLook

REPO = Path(__file__).resolve().parents[1]
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lum(x): return x @ LUMA


def local_contrast(x, amount, sigma):
    y = lum(x)[..., None]; base = cv2.GaussianBlur(y, (0, 0), sigma)[..., None]
    return x + amount * (y - base)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


class Grader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.g = GlobalLook(cfg["global_look"])
        self.stone = GlobalLook(cfg["stone_look"]) if cfg.get("stone_look") else None
        self.water = GlobalLook(cfg["water_look"]) if cfg.get("water_look") else None

    def __call__(self, rgb, a_rock, a_fish, a_grass, rng):
        c = self.cfg
        base = self.g(rgb)
        out = base
        if self.stone is not None:
            out = out + a_rock[..., None] * (self.stone(base) - base) * c["stone_strength"]
        if self.water is not None:
            aw = (1 - a_rock)[..., None]
            out = out + aw * (self.water(base) - base) * c["water_strength"]
        # stone: micro-contrast, fine-scale only (no halos: small sigma)
        lc = local_contrast(out, c["stone_micro"], 3.0)
        out = out + a_rock[..., None] * (lc - out)
        # grass: subtle depth (darker, a little less saturated) -> blades read against the water
        if a_grass is not None:
            y = lum(out)[..., None]
            gr = y + (out - y) * 0.9; gr = gr * c["grass_gain"]
            out = out + (a_grass * (1 - a_rock))[..., None] * (gr - out)
        # fish: keep crisp, higher local contrast and slight lift of the darks against the water
        if a_fish is not None:
            lcf = local_contrast(out, c["fish_micro"], 2.0)
            out = out + a_fish[..., None] * (lcf - out)
        # overall filmic S-curve on luma, chroma preserved (rolloff keeps blacks open)
        y = lum(out)[..., None]
        s = c["s_curve"]
        ys = y + s * (smooth(0.0, 1.0, y) - y)
        out = out * (ys / np.maximum(y, 1e-4)) if s else out
        out = np.clip(out, 0, 1)
        # TPDF dither (<=1 LSB) removes banding in smooth teal/navy gradients without visible grain
        out = out + (rng.random(out.shape, dtype=np.float32) - rng.random(out.shape, dtype=np.float32)) / 255.0
        return np.clip(out, 0, 1)


def read_alpha(d, i, shape):
    if d is None: return None
    p = d / f"{i:05d}.png"
    return cv2.imread(str(p), 0).astype(np.float32) / 255 if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=REPO / "inputs/dive.mov")
    ap.add_argument("--config", type=Path, default=REPO / "uwgrade/config.json")
    ap.add_argument("--output", type=Path, default=REPO / "output/dive_graded_1080p.mp4")
    ap.add_argument("--frames", default=None, help="start:end preview range, writes PNGs instead of video")
    ap.add_argument("--preview-dir", type=Path, default=None)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    G = Grader(cfg)
    stem = a.input.stem
    ad = {k: REPO / ".cache" / f"alpha_{stem}_{k}" for k in ("rock", "fish", "grass")}
    ad = {k: (v if v.exists() else None) for k, v in ad.items()}
    pr = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                              "stream=width,height,r_frame_rate,nb_frames", "-of", "json", str(a.input)]))["streams"][0]
    W, H = pr["width"], pr["height"]; fps = pr["r_frame_rate"]; N = int(pr["nb_frames"])
    rng = np.random.default_rng(1)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(a.input), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE)
    fsz = W * H * 3
    enc = None
    if a.frames is None:
        a.output.parent.mkdir(exist_ok=True, parents=True)
        tmp = a.output.with_suffix(".part.mp4")
        enc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", fps, "-i", "-",
             "-i", str(a.input), "-map", "0:v", "-map", "1:a?",
             "-vf", "scale=-2:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,pad=1920:1080:(ow-iw)/2:0:black,format=yuv420p",
             "-c:v", "libx264", "-preset", "slow", "-crf", str(cfg.get("crf", 14)), "-profile:v", "high",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
             "-c:a", "copy", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    lo, hi = (0, N) if a.frames is None else map(int, a.frames.split(":"))
    t0 = time.time(); lums = []
    for i in range(N):
        buf = dec.stdout.read(fsz)
        if len(buf) < fsz: break
        if i < lo or i >= hi: continue
        rgb = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float32) / 255
        ar = read_alpha(ad["rock"], i, (H, W)); af = read_alpha(ad["fish"], i, (H, W)); ag = read_alpha(ad["grass"], i, (H, W))
        ar = ar if ar is not None else np.zeros((H, W), np.float32)
        out = G(rgb, ar, af, ag, rng)
        o8 = (out * 255 + 0.5).astype(np.uint8)
        lums.append(float(lum(out).mean()))
        if enc: enc.stdin.write(o8.tobytes())
        else:
            a.preview_dir.mkdir(exist_ok=True, parents=True)
            cv2.imwrite(str(a.preview_dir / f"{i:05d}.png"), o8[..., ::-1])
        if i % 30 == 0:
            import psutil
            print(f"[grade] frame {i}/{N} {time.time()-t0:.0f}s RSS {psutil.Process().memory_info().rss/2**30:.1f}GB", flush=True)
    dec.stdout.close()
    if enc:
        enc.stdin.close(); rc = enc.wait()
        if rc: raise SystemExit(f"encode failed rc={rc}")
        tmp.replace(a.output)
        print(f"[grade] wrote {a.output}")
    L = np.array(lums); d = np.abs(np.diff(L)) if len(L) > 1 else np.zeros(1)
    print(f"[grade] luma flicker: max frame-to-frame |dY| {d.max():.4f} (mean {d.mean():.4f})")

if __name__ == "__main__":
    main()
