#!/usr/bin/env python3
"""Step 7b + 8 + 9: interpolate (RIFE v4.26, CPU, arbitrary timestep), cut the 9:16 window, finish, encode.

    python -m fishgrade.s7b_render --ghost-scan           # forward/backward consistency of every slow-mo pair
    python -m fishgrade.s7b_render --render [--out PATH] [--frames K0 K1]

For every output frame k (30 fps) the timeline gives a fractional source position s_k. RIFE interpolates the
graded full-res frames floor(s_k) and floor(s_k)+1 at t = frac(s_k), only inside the union of the two crop
windows (+64 px) and carrying the alpha as a 4th channel; then the (smoothly interpolated) crop window is cut
out with a sub-pixel Lanczos warp to 1080x1920.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import cv2
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from fishgrade.common import *  # noqa
from fishgrade.rife_net import RIFE
from fishgrade.s5c_grade_all import load_graded, windows, PAD

OW, OH = 1080, 1920
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
SCALE = 1.0
RPAD = 32          # px around the union of the two crop windows that RIFE sees (graded regions hold PAD = 64)
_cache: dict = {}


def path_splines():
    cp = np.load(WORK / "crop_path.npz")
    x = np.arange(N)
    return CubicSpline(x, cp["cx"]), CubicSpline(x, cp["cy"]), CubicSpline(x, cp["w"])


def window_at(sp, s):
    cx, cy, w = float(sp[0](s)), float(sp[1](s)), float(sp[2](s))
    h = w * 16 / 9
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, w, h


def graded(i):
    if i not in _cache:
        if len(_cache) > 4:
            _cache.pop(next(iter(_cache)))
        _cache[i] = load_graded(i)
    return _cache[i]


def region_arrays(i, rect):
    """float32 RGB (0..1) + alpha crops of graded frame i for integer rect (x0,y0,x1,y1)."""
    rgb, a8, roi = graded(i)
    x0, y0, x1, y1 = rect
    assert x0 >= roi[0] and y0 >= roi[1] and x1 <= roi[2] and y1 <= roi[3], f"frame {i}: rect {rect} outside graded roi {roi}"
    sl = (slice(y0 - roi[1], y1 - roi[1]), slice(x0 - roi[0], x1 - roi[0]))
    return rgb[sl].astype(np.float32) / 65535.0, a8[sl].astype(np.float32) / 255.0


def union_rect(w0, w1):
    x0, y0 = min(w0[0], w1[0]) - RPAD, min(w0[1], w1[1]) - RPAD
    x1, y1 = max(w0[2], w1[2]) + RPAD, max(w0[3], w1[3]) + RPAD
    return int(np.floor(max(0, x0))), int(np.floor(max(0, y0))), int(np.ceil(min(W, x1))), int(np.ceil(min(H, y1)))


class Interp:
    def __init__(self):
        torch.set_num_threads(os.cpu_count())
        self.net = RIFE()

    def pair(self, i0, t, rect, scale=SCALE, reverse=False):
        """RGB+alpha at timestep t between graded frames i0 and i0+1 inside rect."""
        a_rgb, a_al = region_arrays(i0, rect)
        b_rgb, b_al = region_arrays(i0 + 1, rect)
        A = np.concatenate([a_rgb, a_al[..., None]], -1)
        B = np.concatenate([b_rgb, b_al[..., None]], -1)
        if reverse:
            A, B, t = B, A, 1.0 - t
        h, w = A.shape[:2]
        tmp = max(128, int(128 / scale))
        ph, pw = ((h - 1) // tmp + 1) * tmp, ((w - 1) // tmp + 1) * tmp
        tA = torch.from_numpy(A).permute(2, 0, 1)[None]
        tB = torch.from_numpy(B).permute(2, 0, 1)[None]
        pad = (0, pw - w, 0, ph - h)
        tA, tB = torch.nn.functional.pad(tA, pad, mode="replicate"), torch.nn.functional.pad(tB, pad, mode="replicate")
        out = self.net(tA, tB, float(t), scale)[0, :, :h, :w].permute(1, 2, 0).numpy()
        return out[..., :3], np.clip(out[..., 3], 0, 1)


def ghost_scan(it, sp, win, tl):
    s, spd = tl["s"], tl["speed"]
    pairs = sorted({int(min(np.floor(v), N - 2)) for v, sv in zip(s, spd) if sv < 0.95})
    print(f"[ghost] scanning {len(pairs)} slow-mo source pairs (RIFE t=0.5 forward vs backward)", flush=True)
    res = {}
    for i in pairs:
        rect = union_rect(win[i], win[i + 1])
        f, fa = it.pair(i, 0.5, rect)
        b, ba = it.pair(i, 0.5, rect, reverse=True)
        a0, al0 = region_arrays(i, rect)
        a1, al1 = region_arrays(i + 1, rect)
        fish = (np.maximum(al0, al1) > 0.05).astype(np.uint8)
        zone = cv2.dilate(fish, np.ones((81, 81), np.uint8)) > 0
        d = np.abs((f - b) @ LUMA)[zone] * 255
        mo = np.abs((a0 - a1) @ LUMA)[zone] * 255
        res[i] = dict(mean=float(d.mean()), p99=float(np.percentile(d, 99)), motion=float(mo.mean()),
                      alpha=float(np.abs(fa - ba)[zone].mean()))
        print(f"   pair {i:3d}: fwd/bwd luma diff mean {res[i]['mean']:.2f} p99 {res[i]['p99']:.1f} (frame diff mean {res[i]['motion']:.2f}); alpha diff {res[i]['alpha']:.4f}", flush=True)
    (WORK / "ghost.json").write_text(json.dumps(res))
    return res


def finish(rgb, alpha, rng):
    """Luma-only unsharp (radius ~1.0): strong inside the fish alpha, gentle (with coring) elsewhere; fine grain/dither."""
    Y = rgb @ LUMA
    det = Y - cv2.GaussianBlur(Y, (0, 0), 1.0)
    a_s = cv2.GaussianBlur(alpha, (0, 0), 1.5)
    amount = 0.20 + 0.65 * a_s
    thr = (1 - a_s) * 0.004
    detc = np.sign(det) * np.maximum(np.abs(det) - thr, 0)
    Y2 = np.clip(Y + amount * detc, 0, 1)
    out = np.clip(rgb * ((Y2 + 1e-4) / (Y + 1e-4))[..., None], 0, 1)
    n = cv2.GaussianBlur(rng.standard_normal(Y.shape).astype(np.float32), (0, 0), 0.6)
    n /= n.std() + 1e-6
    amp = (0.55 / 255.0) * (1.0 + 0.8 * (1.0 - Y2))
    out = out + (n * amp)[..., None]
    return np.clip(out, 0, 1)


def encoder(path):
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{OW}x{OH}", "-r", "30", "-i", "-",
           "-an", "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-r", "30", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render(it, sp, win, tl, out, k0=0, k1=None):
    s = tl["s"]
    k1 = len(s) if k1 is None else k1
    enc = encoder(out)
    rng = np.random.default_rng(12345)
    sheet_idx = set(np.linspace(0, len(s) - 1, 8).round().astype(int).tolist())     # frames kept for the contact sheet
    sheet = {}
    t0 = time.time()
    n_rife = 0
    for k in range(k0, k1):
        sk = float(np.clip(s[k], 0, N - 1))
        i0 = int(np.floor(sk + 1e-9))
        t = sk - i0
        if i0 >= N - 1:
            i0, t = N - 2, 1.0
        wx0, wy0, wx1, wy1, w, h = window_at(sp, sk)
        sx, sy = w / OW, h / OH
        if t < 0.015 or t > 0.985:
            i = i0 if t < 0.5 else i0 + 1
            rect = (int(np.floor(wx0)) - 8, int(np.floor(wy0)) - 8, int(np.ceil(wx1)) + 8, int(np.ceil(wy1)) + 8)
            rect = (max(rect[0], graded(i)[2][0]), max(rect[1], graded(i)[2][1]), min(rect[2], graded(i)[2][2]), min(rect[3], graded(i)[2][3]))
            rgb, al = region_arrays(i, rect)
        else:
            rect = union_rect(window_at(sp, i0), window_at(sp, i0 + 1))
            rgb, al = it.pair(i0, t, rect)
            n_rife += 1
        M = np.float32([[sx, 0, (wx0 - rect[0]) + 0.5 * sx - 0.5], [0, sy, (wy0 - rect[1]) + 0.5 * sy - 0.5]])
        # OpenCV's Lanczos does not band-limit when shrinking: low-pass first (~Lanczos cut-off for this scale), then
        # a sub-pixel Lanczos4 resample of the float data.
        sig = 0.38 * sx
        crop = cv2.warpAffine(cv2.GaussianBlur(rgb, (0, 0), sig), M, (OW, OH), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        acrop = cv2.warpAffine(cv2.GaussianBlur(al, (0, 0), sig), M, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        fr = finish(np.clip(crop, 0, 1), acrop, rng)
        enc.stdin.write((fr * 65535.0 + 0.5).astype("<u2").tobytes())
        if k in sheet_idx:
            sheet[k] = (np.rint(fr * 255).astype(np.uint8), np.rint(np.clip(acrop, 0, 1) * 255).astype(np.uint8))
        if (k - k0) % 20 == 0:
            el = time.time() - t0
            print(f"[render] frame {k + 1}/{k1} (s={sk:.2f}, speed {tl['speed'][k]:.2f}x) {el:.0f}s elapsed, {el / (k - k0 + 1):.1f}s/frame, {n_rife} RIFE calls", flush=True)
    enc.stdin.close()
    rc = enc.wait()
    if sheet:
        ks = sorted(sheet)
        np.savez(WORK / "sheet_frames.npz", k=np.array(ks), rgb=np.stack([sheet[q][0] for q in ks]), alpha=np.stack([sheet[q][1] for q in ks]))
    assert rc == 0, f"ffmpeg exited with {rc}"
    print(f"[render] wrote {out} ({k1 - k0} frames, {n_rife} RIFE interpolations) in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ghost-scan", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--frames", type=int, nargs=2)
    a = ap.parse_args()
    sp, win, tl = path_splines(), windows(), dict(np.load(WORK / "timeline.npz"))
    it = Interp()
    if a.ghost_scan:
        ghost_scan(it, sp, win, tl)
    if a.render:
        OUT.parent.mkdir(exist_ok=True)
        render(it, sp, win, tl, a.out, *(a.frames or (0, None)))


if __name__ == "__main__":
    main()
