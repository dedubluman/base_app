#!/usr/bin/env python3
"""Moray-eel grade v2: matte-based edge decontamination, teal background, gold subject, light shaft + marine snow.

    python eel_grade_v2.py light     # fixed dehaze light (once, from sample frames)
    python eel_grade_v2.py render [--frames a b]
    python eel_grade_v2.py sheet     # contact sheet of 6 frames from the final output
    python eel_grade_v2.py crop      # 100% crop of the matte edge, before/after
All parameters are fixed for every frame: no auto exposure, no auto white balance.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import eel_grade as g  # noqa: E402  (decode / dither / yuv helpers)

WORK, W, H = g.WORK, g.W, g.H
ALPHA = WORK / "alpha"
OUT = REPO / "outputs" / "eel_graded_v2_1080x1920_h264.mp4"
LIGHT = WORK / "v2_light.json"

P2 = dict(
    gain=0.90, crush=0.05,
    dh_omega=0.7, dh_patch=15, dh_blend=0.7, dh_tmin=0.3,
    water_top=0.40, water_sat=0.25, water_hues=[185, 215], water_mul=[0.85, 0.98, 1.05],
    hue_shift=20.0,                      # degrees TOWARD cyan (brief: "-20 ... toward cyan")
    hue_shift_hues=[80, 150], olive_desat=0.25, olive_hues=[50, 110],
    clarity_amt=0.5, clarity_sigma=25.0, usm_sigma=1.5, usm_amt=0.3,
    tone_pts=[(0, 0), (0.05, 0), (0.25, 0.17), (0.5, 0.48), (0.75, 0.80), (0.95, 0.98), (1, 1)],
    split_sh_off=[-0.015, 0.02, 0.03], split_hi_mul=[0.95, 1.00, 1.06],
    shaft_rgb=[0xA8 / 255, 0xEE / 255, 0xF5 / 255], shaft_cx=0.25, shaft_lean=15.0, shaft_w=0.18,
    shaft_fade=0.60, shaft_peak=0.18,
    n_particles=50, particle_op=0.4, particle_drift=0.5, particle_seed=7,
    s_lift=0.05, gold_gain=[1.10, 1.02, 0.80], gold_hi=0.55, gold_mid_add=[0.03, 0.015, -0.04],
    s_sat=0.25, s_sat_hues=[35, 70], s_clarity_sigma=4.0, s_clarity_amt=0.5,
    vig_amt=0.5, vig_center=[0.5, 0.42],
)
ss, luma = g.ss, g.luma


# ----------------------------------------------------------------------------- context (static maps)
class Ctx:
    def __init__(self, P, A):
        from scipy.interpolate import PchipInterpolator
        self.P, self.A = P, np.float32(A)
        pts = np.array(P["tone_pts"], float)
        self.grid = np.linspace(0, 1, 4097, dtype=np.float32)
        self.lut = PchipInterpolator(pts[:, 0], pts[:, 1])(self.grid).astype(np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xx, self.yy = xx, yy
        xn, yn = (xx + 0.5) / W, (yy + 0.5) / H
        self.yn = yn
        cx, cy = P["vig_center"]
        r = np.sqrt(((xn - cx) / 0.5) ** 2 + ((yn - cy) / 0.5) ** 2) / np.sqrt(2.0)
        self.vig = (1.0 - P["vig_amt"] * ss((r - 0.5) / 0.5)).astype(np.float32)
        # light shaft: soft beam entering at the top edge near 25% width, leaning 15 deg, ~18% wide, gone by 60% height
        t = np.tan(np.deg2rad(P["shaft_lean"]))
        self.sig_b = P["shaft_w"] * W / (2 * np.sqrt(np.log(2)))      # FWHM = 18% of the width
        xc = P["shaft_cx"] * W + t * yy
        beam = np.exp(-(((xx - xc) / self.sig_b) ** 2))
        fade = 1.0 - ss(yy / (P["shaft_fade"] * H))
        sh = cv2.GaussianBlur((beam * fade).astype(np.float32), (0, 0), 10.0)
        self.shaft = (P["shaft_peak"] * sh / sh.max()).astype(np.float32)
        self.tan = t
        rng = np.random.default_rng(P["particle_seed"])
        n = P["n_particles"]
        self.pv = rng.random(n)
        self.pdx = np.clip(rng.normal(0, 0.45, n), -1.2, 1.2) * self.sig_b
        self.prad = rng.uniform(0.7, 1.1, n)

    def particles(self, t):
        """50 marine-snow dots (sigma 0.7-1.1 px = 1-2 px), opacity 0.4, inside the shaft, drifting 0.5 px/frame."""
        P = self.P
        L = P["shaft_fade"] * H
        out = np.zeros((H, W), np.float32)
        ys = (self.pv * L + P["particle_drift"] * t) % L
        xs = P["shaft_cx"] * W + self.tan * ys + self.pdx
        for x, y, r in zip(xs, ys, self.prad):
            x0, y0 = int(x) - 3, int(y) - 3
            if x0 < 0 or y0 < 0 or x0 + 7 > W or y0 + 7 > H:
                continue
            gy, gx = np.mgrid[y0:y0 + 7, x0:x0 + 7].astype(np.float32)
            patch = P["particle_op"] * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * r * r))
            out[y0:y0 + 7, x0:x0 + 7] = np.maximum(out[y0:y0 + 7, x0:x0 + 7], patch)
        return out


# ----------------------------------------------------------------------------- masks / decontamination
def water_mask(I, ctx):
    """Top region, blue-dominant, low texture: where water (and only water) is."""
    y = luma(I)
    top = 1.0 - ss((ctx.yn - (ctx.P["water_top"] - 0.08)) / 0.08)
    blue = ss(((I[..., 2] - I[..., 0]) - 0.06) / 0.12)
    m = cv2.blur(y, (9, 9))
    std = np.sqrt(np.maximum(cv2.blur(y * y, (9, 9)) - m * m, 0))
    tex = 1.0 - ss((std - 0.012) / 0.02)
    return cv2.GaussianBlur((top * blue * tex).astype(np.float32), (0, 0), 3.0)


def decontaminate(I, alpha):
    """F = clamp((I - (1-alpha) B0) / alpha) at edge pixels, B0 from normalized convolution over background only."""
    F = I.copy()
    ys, xs = np.where(alpha > 0.001)
    if len(ys) == 0:
        return F
    M = 70
    y0, y1, x0, x1 = max(0, ys.min() - M), min(H, ys.max() + M), max(0, xs.min() - M), min(W, xs.max() + M)
    a = alpha[y0:y1, x0:x1]
    img = I[y0:y1, x0:x1]
    bgonly = (cv2.erode((a < 0.001).astype(np.uint8), np.ones((7, 7), np.uint8))).astype(np.float32)
    def nconv(s):
        num = cv2.GaussianBlur(img * bgonly[..., None], (0, 0), s)
        den = cv2.GaussianBlur(bgonly, (0, 0), s)[..., None]
        return num / np.maximum(den, 1e-4), den
    b0, den = nconv(12.0)
    b1, _ = nconv(40.0)
    B0 = np.where(den > 0.03, b0, b1)
    al = a[..., None]
    est = np.clip((img - (1.0 - al) * B0) / np.maximum(al, 0.05), 0.0, 1.0)
    wf = ss((al - 0.05) / 0.25)
    F[y0:y1, x0:x1] = img + wf * (est - img)
    return F


# ----------------------------------------------------------------------------- background B
def hsv_pass(x, ops):
    hsv = cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_RGB2HSV)
    h, s = ops(hsv[..., 0].copy(), hsv[..., 1].copy())      # ops(h, s) -> (h, s)
    hsv[..., 0], hsv[..., 1] = h % 360.0, np.clip(s, 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def grade_background(I, ctx, Wm, t):
    P = ctx.P
    x = I * np.float32(P["gain"])                                                    # 1 gain
    x = np.clip((x - P["crush"]) / (1.0 - P["crush"]), 0, 1).astype(np.float32)      # 2 shadow crush
    J = g.dehaze(x, ctx.A, P["dh_omega"], P["dh_patch"], P["dh_tmin"], 1.0)         # 3 dehaze (fixed light A)
    x = (1 - P["dh_blend"]) * x + P["dh_blend"] * J
    x = np.clip(x, 0, 1)
    top = (1.0 - ss((ctx.yn - (P["water_top"] - 0.08)) / 0.08))                      # 4 water gradient (top 40%, feathered)
    lo, hi = P["water_hues"]
    x = hsv_pass(x, lambda h, s: (h, s * (1.0 + P["water_sat"] * g.hue_window(h, lo, hi) * top)))
    x = x * (1.0 + Wm[..., None] * (np.float32(P["water_mul"]) - 1.0))
    x = np.clip(x, 0, 1)

    def hue_ops(h, s):                                                               # 5 hue: olive desat, then toward cyan
        s = s * (1.0 - P["olive_desat"] * g.hue_window(h, *P["olive_hues"]))
        w = g.hue_window(h, *P["hue_shift_hues"]) * ss((s - 0.02) / 0.10)
        return h + P["hue_shift"] * w, s
    x = hsv_pass(x, hue_ops)
    y = luma(x)                                                                      # 6 clarity, then unsharp (no denoise)
    x = x + (P["clarity_amt"] * (y - g.big_blur(y, P["clarity_sigma"])))[..., None]
    y = luma(x)
    x = x + (P["usm_amt"] * (y - cv2.GaussianBlur(y, (0, 0), P["usm_sigma"])))[..., None]
    x = np.clip(x, 0, 1)
    y = luma(x)                                                                      # 7 tone curve on luma
    x = np.clip(x + (np.interp(y, ctx.grid, ctx.lut).astype(np.float32) - y)[..., None], 0, 1)
    y = luma(x)                                                                      # 8 split tone
    wsh = (1.0 - ss((y - 0.25) / 0.10))[..., None]
    whi = ss((y - 0.65) / 0.10)[..., None]
    x = x + wsh * np.float32(P["split_sh_off"])
    x = np.clip(x * (1.0 + whi * (np.float32(P["split_hi_mul"]) - 1.0)), 0, 1)
    col = np.float32(P["shaft_rgb"])                                                 # 9 light shaft (water only) + marine snow
    x = x + (ctx.shaft * Wm)[..., None] * col * (1.0 - x)
    x = x + ctx.particles(t)[..., None] * col * (1.0 - x)
    return np.clip(x, 0, 1)


# ----------------------------------------------------------------------------- subject S
def mid_weight(y):
    return ss((y - 0.05) / 0.25) * (1.0 - ss((y - 0.55) / 0.30))


def grade_subject(F, alpha, eye, P):
    y = luma(F)
    x = F + (P["s_lift"] * mid_weight(y))[..., None]                                  # 1 midtone lift
    keep = np.clip(x, 0, 1)
    y = luma(x)
    gain = np.float32(P["gold_gain"])
    x = x * (1.0 + ss((y - P["gold_hi"]) / 0.10 + 0.5)[..., None] * (gain - 1.0))      # 2 gold in highlights (L > 0.55)
    x = x + mid_weight(y)[..., None] * np.float32(P["gold_mid_add"])                  #   warm midtones
    x = np.clip(x, 0, 1)
    lo, hi = P["s_sat_hues"]                                                          # 3 saturation on gold hues
    x = hsv_pass(x, lambda h, s: (h, s * (1.0 + P["s_sat"] * g.hue_window(h, lo, hi))))
    e = eye[..., None]
    x = e * keep + (1.0 - e) * x                                                      # 5 eye untouched
    y = luma(x)                                                                       # 4 speckle clarity inside alpha
    s = P["s_clarity_sigma"]
    num, den = cv2.GaussianBlur(y * alpha, (0, 0), s), cv2.GaussianBlur(alpha, (0, 0), s)
    yb = np.where(den > 1e-3, num / np.maximum(den, 1e-3), y)
    x = x + (P["s_clarity_amt"] * (y - yb))[..., None]
    return np.clip(x, 0, 1)


def grade_frame(I, alpha, ctx, eye_thr, t):
    P = ctx.P
    Wm = water_mask(I, ctx)
    B = grade_background(I, ctx, Wm, t)
    F = decontaminate(I, alpha)
    eye = g.eye_weight(F, alpha, 1.0, eye_thr)
    S = grade_subject(F, alpha, eye, P)
    a = alpha[..., None]
    out = a * S + (1.0 - a) * B
    return np.clip(out * ctx.vig[..., None], 0, 1)


# ----------------------------------------------------------------------------- stages
def estimate_light(P, frames=(0, 90, 180, 270, 361)):
    mm = g.mm_frames()
    As = []
    for i in frames:
        x = g.yuv_to_rgb(*g.read_frame_yuv(mm, i)) * np.float32(P["gain"])
        x = np.clip((x - P["crush"]) / (1 - P["crush"]), 0, 1).astype(np.float32)
        dc = g.dark_channel(x, 15)
        As.append(x[dc >= np.quantile(dc, 0.999)].mean(axis=0))
    return np.mean(As, axis=0)


def load_ctx():
    d = json.loads(LIGHT.read_text())
    P = {**P2, **d.get("P", {})}
    return Ctx(P, d["A"]), d.get("eye_thr"), d


def read_alpha(i):
    a = cv2.imread(str(ALPHA / f"{i:05d}.png"), 0)
    return a.astype(np.float32) / 255


def _init():
    global _C
    cv2.setNumThreads(1)
    ctx, eye_thr, _ = load_ctx()
    _C = (ctx, eye_thr, g.mm_frames())


def _work(i):
    ctx, eye_thr, mm = _C
    I = g.yuv_to_rgb(*g.read_frame_yuv(mm, i))
    out = grade_frame(I, read_alpha(i), ctx, eye_thr, i)
    return i, b"".join(p.tobytes() for p in g.rgb_to_yuv8(out, 4321 + i))


def cmd_light(_):
    cv2.setNumThreads(4)
    P = dict(P2)
    A = estimate_light(P)
    eye = json.loads((WORK / "grade_params.json").read_text())["eye_thr"]
    LIGHT.write_text(json.dumps({"A": [float(x) for x in A], "eye_thr": eye, "P": {}}))
    print("fixed dehaze light A =", np.round(A, 3))


def cmd_render(a):
    ctx, eye_thr, d = load_ctx()
    n = len(g.mm_frames())
    OUT.parent.mkdir(exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", g.FPS, "-i", "-",
           "-i", str(g.SRC), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k",
           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-chroma_sample_location", "left", "-r", g.FPS, "-movflags", "+faststart",
           str(WORK / "test_v2.mp4" if a.frames else OUT)]
    first, last = (a.frames if a.frames else (0, n))
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs, initializer=_init) as pool:
        for k, (i, buf) in enumerate(pool.imap(_work, range(first, last), chunksize=1)):
            enc.stdin.write(buf)
            if k % 40 == 0:
                print(f"frame {i + 1}/{last} {time.time() - t0:.0f}s", flush=True)
    enc.stdin.close()
    print("ffmpeg exit", enc.wait(), f"{time.time() - t0:.0f}s")


def decode_video(path, raw):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p",
                    "-fps_mode", "passthrough", str(raw)], check=True)
    return np.memmap(raw, dtype=np.uint8, mode="r").reshape(-1, g.FB)


def cmd_sheet(_):
    mm = decode_video(OUT, WORK / "v2_out.yuv")
    idx = [10, 70, 130, 200, 270, 340]
    tw, th = 288, 512
    top = [cv2.resize((g.yuv_to_rgb(*g.read_frame_yuv(g.mm_frames(), i))[..., ::-1] * 255).astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA) for i in idx]
    bot = [cv2.resize((g.yuv_to_rgb(*g.read_frame_yuv(mm, i))[..., ::-1] * 255).astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA) for i in idx]
    cv2.imwrite(str(WORK / "contact_sheet_v2.jpg"), np.vstack([np.hstack(top), np.hstack(bot)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("sheet frames", idx)


# ----------------------------------------------------------------------------- acceptance numbers + crop
CHECK_FRAMES = [10, 60, 110, 160, 210, 260, 310, 350]


def _hsv(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2HSV)


def _circ(deg):
    r = np.deg2rad(deg)
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def metrics(frames):
    """frames: {idx: rgb}. Pooled over frames; alpha = the eel matte."""
    k = np.ones((31, 31), np.uint8)
    ws, rock, edge, core_h, hi, ll = [], [], [], [], [], []
    for i, rgb in frames.items():
        al = read_alpha(i)
        h, y = _hsv(rgb), luma(rgb)
        ws.append(h[: int(.3 * H), :, 1].mean())
        sel = cv2.dilate((al > 0.01).astype(np.uint8), k) == 0
        sel[: int(.4 * H)] = False
        rock.append(h[..., 0][sel][::7])
        edge.append(h[..., 0][(al > 0.05) & (al < 0.95)])
        core = cv2.erode((al > 0.99).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        core_h.append(h[..., 0][core])
        hi.append(y[(al > 0.95) & (y > 0.55)])
        ll.append(y[int(.8 * H):, : int(.2 * W)].mean())
    rock, edge, core_h, hi = map(np.concatenate, (rock, edge, core_h, hi))
    e, c = _circ(edge), _circ(core_h)
    gap = abs(e - c) % 360
    return dict(water_sat=float(np.mean(ws)), rock_hue_med=float(np.median(rock)), edge_hue=e, eel_hue=c,
                edge_gap=min(gap, 360 - gap), eel_hi_luma=float(hi.mean()), eel_hi_px=int(len(hi)), lower_left=float(np.mean(ll)))


def _fmt(name, m):
    return (f"{name:13s} water_sat {m['water_sat']:.3f} | rock_hue_med {m['rock_hue_med']:6.1f} | edge/eel hue "
            f"{m['edge_hue']:5.1f}/{m['eel_hue']:5.1f} gap {m['edge_gap']:5.1f} | eel_hi_luma {m['eel_hi_luma']:.3f} "
            f"(n={m['eel_hi_px']}) | lower_left {m['lower_left']:.3f}")


def _frames(mm):
    return {i: g.yuv_to_rgb(*g.read_frame_yuv(mm, i)) for i in CHECK_FRAMES}


def cmd_check(_):
    out = decode_video(OUT, WORK / "v2_out.yuv")
    old = np.memmap(WORK / "old" / "first_render.yuv", dtype=np.uint8, mode="r").reshape(-1, g.FB)
    res = {n: metrics(_frames(m)) for n, m in (("original", g.mm_frames()), ("first render", old), ("v2", out))}
    for n, m in res.items():
        print(_fmt(n, m))
    o, f, v2 = res["original"], res["first render"], res["v2"]
    print("PASS water_sat > original:", v2["water_sat"] > o["water_sat"])
    print("PASS rock hue median in 160-200:", 160 <= v2["rock_hue_med"] <= 200)
    print("PASS edge hue within 15 deg of eel interior:", v2["edge_gap"] <= 15)
    print("PASS eel highlight luma > first render:", v2["eel_hi_luma"] > f["eel_hi_luma"])
    print("PASS lower-left corner luma < 0.12:", v2["lower_left"] < 0.12)
    (WORK / "v2_check.json").write_text(json.dumps(res, indent=1))


def cmd_crop(a):
    """100% crop of the matte edge (mouth, jaw, top of body): first render | v2, same frame, no resizing."""
    i = a.frame
    out = decode_video(OUT, WORK / "v2_out.yuv")
    old = np.memmap(WORK / "old" / "first_render.yuv", dtype=np.uint8, mode="r").reshape(-1, g.FB)
    al = read_alpha(i)
    ys, xs = np.where(al > 0.5)
    x0, y0 = max(0, xs.min() - 30), max(0, ys.min() + int(0.12 * (ys.max() - ys.min())))
    cw, ch = 520, 400
    tiles = [(g.yuv_to_rgb(*g.read_frame_yuv(m, i))[y0:y0 + ch, x0:x0 + cw][..., ::-1] * 255).astype(np.uint8) for m in (old, out)]
    sheet = np.hstack([tiles[0], np.full((ch, 6, 3), 255, np.uint8), tiles[1]])
    cv2.imwrite(str(WORK / "edge_crop.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("crop", (x0, y0, cw, ch), "frame", i, "-> before | after (100%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("light")
    sp.add_parser("sheet")
    sp.add_parser("check")
    c = sp.add_parser("crop")
    c.add_argument("--frame", type=int, default=210)
    r = sp.add_parser("render")
    r.add_argument("--procs", type=int, default=4)
    r.add_argument("--frames", type=int, nargs=2, default=None)
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)
