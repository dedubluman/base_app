#!/usr/bin/env python3
"""Moray-eel grade v3: gold eel (hue remap), gentle teal background, frozen airlight + frozen water mask, visible shaft.

    python eel_grade_v3.py freeze            # airlight + water mask, from frame 0 only
    python eel_grade_v3.py tune              # fixed-parameter calibration on sample frames (prints the target table)
    python eel_grade_v3.py render [--frames a b]
    python eel_grade_v3.py check             # target table from the delivered file, every 30 frames
    python eel_grade_v3.py crop | sheet
All parameters are constants for every frame: no per-frame exposure, airlight or white balance.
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
import eel_grade as g  # noqa: E402
import eel_grade_v2 as v  # noqa: E402  (shaft / particles / vignette maps, matte decontamination, hsv_pass)

WORK, W, H = g.WORK, g.W, g.H
OUT = REPO / "outputs" / "eel_graded_v3_1080x1920_h264.mp4"
FROZEN = WORK / "v3_frozen.json"
WMASK = WORK / "v3_water_mask.npy"
TUNED = WORK / "v3_params.json"
ss, luma = g.ss, g.luma

P3 = dict(
    # background
    gain=0.97, crush=0.04, hz_omega=0.5, hz_patch=15, hz_tmin=0.6, hz_blend=0.5,
    mul=[0.88, 0.98, 1.04], hue_shift=20.0, hue_shift_hues=[80, 150], olive_desat=0.15, olive_hues=[50, 110],
    clar_amt=0.25, clar_r=8, clar_eps=1e-3,
    tone_pts=[(0, 0), (0.04, 0), (0.25, 0.18), (0.5, 0.49), (0.75, 0.80), (0.95, 0.98), (1, 1)],
    split_sh_off=[-0.012, 0.02, 0.03], split_hi_mul=[0.95, 1.00, 1.06],
    # water tone: fixed compressive map toward a target (source water drifts +20% sat over the clip)
    w_S1=0.885, w_cs=0.30, w_S0=0.45, w_V1=0.61, w_cv=0.40, w_V0=0.70, w_hue=190.0, w_hue_k=0.3,
    # shaft + snow (geometry frozen)
    shaft_rgb=[0xA8 / 255, 0xEE / 255, 0xF5 / 255], shaft_cx=0.25, shaft_lean=15.0, shaft_w=0.18, shaft_fade=0.60,
    shaft_peak=0.22, n_particles=50, particle_op=0.4, particle_drift=0.5, particle_seed=7,
    # subject
    hue_anchors=[[0, 0], [40, 40], [60, 48], [80, 56], [110, 64], [150, 66], [190, 70], [196, 130], [200, 200], [360, 360]],
    s_sat_scale=0.72, s_lift=0.07, gold_gain=[1.12, 1.04, 0.75], gold_y=0.40, s_clar_sigma=3.0, s_clar_amt=0.25,
    s_gain=1.0, s_gamma=1.0, wrap=0.30, rim=0.0, alpha_soft=1.2,
    post_pts=[[0, 0], [0.1, 0.1], [0.25, 0.25], [0.45, 0.45], [0.65, 0.65], [1, 1]],   # fixed global contrast curve (tuned)
    vig_amt=0.45, vig_center=[0.5, 0.42],
)


def params():
    P = dict(P3)
    if TUNED.exists():
        P.update(json.loads(TUNED.read_text()))
    return P


# ----------------------------------------------------------------------------- frozen resources (frame 0 only)
def cmd_freeze(_):
    P = params()
    I = g.yuv_to_rgb(*g.read_frame_yuv(g.mm_frames(), 0))
    x = np.clip((I * P["gain"] - P["crush"]) / (1 - P["crush"]), 0, 1).astype(np.float32)
    top = x[: int(0.25 * H)]
    y = luma(top)
    sel = y >= np.quantile(y, 0.999)
    A = np.median(top[sel], axis=0)
    yy = (np.arange(H, dtype=np.float32) + 0.5) / H
    geo = (1.0 - ss((yy - 0.45 + 40.0 / H) / (40.0 / H)))[:, None]            # top 45%, 40 px feather
    blue = ss(((I[..., 2] - I[..., 0]) - 0.10) / 0.10)
    gm = cv2.magnitude(*(cv2.Sobel(cv2.GaussianBlur(luma(I), (0, 0), 2.0), cv2.CV_32F, d[0], d[1]) for d in ((1, 0), (0, 1))))
    low = 1.0 - ss((gm - 0.02) / 0.03)
    m = cv2.GaussianBlur((geo * blue * low).astype(np.float32), (0, 0), 13.0)    # ~40 px feather
    np.save(WMASK, m.astype(np.float32))
    FROZEN.write_text(json.dumps({"A": [float(a) for a in A]}))
    print("airlight A (frame 0, top 25%, brightest 0.1%) =", np.round(A, 3), "| water mask coverage top 30%:", round(float(m[: int(.3 * H)].mean()), 2))


class Ctx:
    def __init__(self, P):
        self.P = P
        self.A = np.float32(json.loads(FROZEN.read_text())["A"])
        self.wm = np.load(WMASK)
        pv = {**v.P2, **P}
        self.base = v.Ctx(pv, self.A)                        # tone LUT, vignette, shaft map, particles
        self.hue_x = np.float32([a[0] for a in P["hue_anchors"]])
        self.hue_y = np.float32([a[1] for a in P["hue_anchors"]])
        yy = (np.arange(H, dtype=np.float32) + 0.5)
        from scipy.interpolate import PchipInterpolator
        pp = np.array(P["post_pts"], float)
        self.post = PchipInterpolator(pp[:, 0], pp[:, 1])(self.base.grid).astype(np.float32)
        self.wgeo = (1.0 - ss((yy - (0.40 * H - 120.0)) / 120.0))[:, None]   # top 40%, 120 px feather


# ----------------------------------------------------------------------------- background
def grade_background(I, ctx, t):
    P, b = ctx.P, ctx.base
    x = np.clip((I * np.float32(P["gain"]) - P["crush"]) / (1 - P["crush"]), 0, 1).astype(np.float32)
    J = g.dehaze(x, ctx.A, P["hz_omega"], P["hz_patch"], P["hz_tmin"], 1.0)              # frozen airlight, t >= 0.6
    x = np.clip((1 - P["hz_blend"]) * x + P["hz_blend"] * J, 0, 1)

    def hue_ops(h, s):                                                                    # rock: olive desat, hues toward cyan
        s = s * (1.0 - P["olive_desat"] * g.hue_window(h, *P["olive_hues"]))
        return h + P["hue_shift"] * g.hue_window(h, *P["hue_shift_hues"]) * ss((s - 0.02) / 0.10), s
    x = v.hsv_pass(x, hue_ops)
    y = luma(x)                                                                           # clarity: edge-aware, not in water
    base = cv2.ximgproc.guidedFilter(np.ascontiguousarray(y), np.ascontiguousarray(y), P["clar_r"], P["clar_eps"])
    x = x + (P["clar_amt"] * (y - base) * (1.0 - ctx.wm))[..., None]
    x = np.clip(x, 0, 1)
    y = luma(x)
    x = np.clip(x + (np.interp(y, b.grid, b.lut).astype(np.float32) - y)[..., None], 0, 1)   # tone curve
    y = luma(x)
    wsh = (1.0 - ss((y - 0.25) / 0.10))[..., None]
    whi = ss((y - 0.65) / 0.10)[..., None]
    x = x + wsh * np.float32(P["split_sh_off"])
    x = np.clip(x * (1.0 + whi * (np.float32(P["split_hi_mul"]) - 1.0)), 0, 1)
    # water tone (top 40%, 120 px feather): blue-dominant pixels only, compressive fixed map
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    gate = ss(((x[..., 2] - x[..., 0]) - 0.12) / 0.10) * ss((hsv[..., 0] - 168.0) / 10.0)
    ww = (ctx.wgeo * gate).astype(np.float32)
    x = np.clip(x * (1.0 + ww[..., None] * (np.float32(P["mul"]) - 1.0)), 0, 1)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    h, s, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    s_t = P["w_S1"] + P["w_cs"] * (s - P["w_S0"])
    v_t = P["w_V1"] + P["w_cv"] * (val - P["w_V0"])
    h_t = P["w_hue"] + P["w_hue_k"] * (h - 185.0)
    hsv[..., 1] = np.clip(s + ww * (s_t - s), 0, 1)
    hsv[..., 2] = np.clip(val + ww * (v_t - val), 0, 1)
    hsv[..., 0] = (h + ww * (h_t - h)) % 360.0
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    col = np.float32(P["shaft_rgb"])                                                      # shaft: frozen mask > 0.5, geometry fixed
    gate_s = ss((ctx.wm - 0.45) / 0.10)
    x = x + (b.shaft * gate_s)[..., None] * col * (1.0 - x)
    x = x + b.particles(t)[..., None] * col * (1.0 - x)                                   # only the particles move
    return np.clip(x, 0, 1)


# ----------------------------------------------------------------------------- subject
def soft_limit(x, k=0.8):
    return np.where(x < k, x, k + (1 - k) * np.tanh((x - k) / (1 - k)))


def grade_subject(F, alpha, eye, Bsoft, ctx):
    P = ctx.P
    hsv = cv2.cvtColor(np.ascontiguousarray(F), cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    spec = ss((luma(F) - 0.6) / 0.05) * (1.0 - ss((s - 0.25) / 0.05))                     # eye whites / speculars stay
    hn = np.interp(h, ctx.hue_x, ctx.hue_y).astype(np.float32)
    hsv[..., 0] = h + (1 - spec) * (hn - h)
    hsv[..., 1] = np.clip(s * (1.0 + (P["s_sat_scale"] - 1.0) * (1 - spec)), 0, 1)       # saturation only reduced
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    y = luma(x)
    x = x + (P["s_lift"] * ss((y - 0.10) / 0.08) * (1.0 - ss((y - 0.37) / 0.08)))[..., None]   # +0.07 for luma 0.10-0.45
    y = luma(x)
    gain = np.float32(P["gold_gain"])
    x = x * (1.0 + ss((y - P["gold_y"]) / 0.10)[..., None] * (gain - 1.0))                # gold highlights, then soft limit
    x = soft_limit(np.clip(x, 0, None))
    y = luma(x)
    y2 = np.clip(P["s_gain"] * np.power(np.clip(y, 1e-4, 1), P["s_gamma"]), 0, 1)         # fixed eel tone curve (calibrated)
    x = np.clip(x * np.minimum(y2 / np.maximum(y, 1e-4), 3.0)[..., None], 0, 1)
    e = eye[..., None]
    x = e * np.clip(F, 0, 1) + (1.0 - e) * x                                              # iris unchanged
    y = luma(x)                                                                           # speckle clarity inside alpha
    s_ = P["s_clar_sigma"]
    num, den = cv2.GaussianBlur(y * alpha, (0, 0), s_), cv2.GaussianBlur(alpha, (0, 0), s_)
    yb = np.where(den > 1e-3, num / np.maximum(den, 1e-3), y)
    x = np.clip(x + (P["s_clar_amt"] * (y - yb))[..., None], 0, 1)
    inner = cv2.GaussianBlur(cv2.erode(alpha, np.ones((7, 7), np.uint8)), (0, 0), 3.0)   # light wrap: water light on the rim
    wrap = np.clip(alpha - inner, 0, 1)[..., None]
    return x + P["wrap"] * wrap * (Bsoft - x)


def composite(I, alpha, ctx, eye_thr, t):
    """alpha * S(F) + (1 - alpha) * B, before the global curve and the vignette."""
    B = grade_background(I, ctx, t)
    alpha_raw = alpha
    alpha = cv2.GaussianBlur(alpha, (0, 0), ctx.P["alpha_soft"])             # slightly wider feather: less cut-out
    if ctx.P["rim"] > 0:                                    # faint water light spilling onto the silhouette (outside rim)
        r = np.clip(cv2.GaussianBlur(alpha, (0, 0), 3.5) - alpha, 0, 1)[..., None]
        B = B + ctx.P["rim"] * r * np.float32(ctx.P["shaft_rgb"]) * (1.0 - B)
    F = v.decontaminate(I, alpha_raw)
    eye = eye_disc(F, alpha_raw, eye_thr)
    S = grade_subject(F, alpha, eye, cv2.GaussianBlur(B, (0, 0), 5.0), ctx)
    a = alpha[..., None]
    return np.clip(a * S + (1.0 - a) * B, 0, 1)


def finish(x, ctx):
    y = luma(x)
    y2 = np.interp(y, ctx.base.grid, ctx.post).astype(np.float32)
    x = np.clip(x * np.clip(y2 / np.maximum(y, 0.02), 0.0, 3.0)[..., None], 0, 1)
    return np.clip(x * ctx.base.vig[..., None], 0, 1)


def grade_frame(I, alpha, ctx, eye_thr, t):
    return finish(composite(I, alpha, ctx, eye_thr, t), ctx)


def eye_disc(F, alpha, thr):
    """Iris protection: filled disc (not a mask hull) around the detected bright cool blob, feathered."""
    e0 = g.eye_weight(F, alpha, 1.0, thr) > 0.5
    out = np.zeros(alpha.shape, np.float32)
    ys, xs = np.where(e0)
    if len(ys) == 0:
        return out
    r = float(np.sqrt(len(ys) / np.pi)) + 7.0
    cv2.circle(out, (int(xs.mean()), int(ys.mean())), int(round(r)), 1.0, -1)
    return cv2.GaussianBlur(out, (0, 0), 2.5)


# ----------------------------------------------------------------------------- measurement (brief definitions)
sys.path.insert(0, str(WORK))
from m3 import measure  # noqa: E402

TARGETS = [  # key, label, lo, hi
    ("body_hue", "Eel body median hue", 60, 70), ("head_dh", "Eel head hue - body hue (abs)", 0, 15),
    ("head_sat", "Eel head median sat", 0.30, 0.42), ("body_sat", "Eel body median sat", 0.30, 0.42),
    ("e_med", "Eel median luma", 0.30, 0.33), ("e_p95", "Eel p95 luma", 0.55, 0.65),
    ("w_sat", "Water median sat", 0.85, 0.92), ("w_v", "Water median V", 0.52, 0.56),
    ("w_tex", "Water fine texture", 0, 1.5), ("r_tex", "Rock fine texture", 0, 5.3), ("r_hue", "Rock median hue", 170, 185),
    ("mean", "Mean frame luma", 0.20, 0.23), ("p99", "p99 luma", 0.65, 0.72), ("ll", "Lower-left luma", 0.13, 0.15),
    ("lt002", "% pixels luma<0.02", 4, 7), ("gt098", "% pixels luma>0.98", 0, 0.5), ("halo", "Halo ring", 0.0, 0.03),
]


def ctx_init():
    global _C
    cv2.setNumThreads(1)
    g.tpdf = lambda shape, rng: np.float32(0.5) * (rng.random(shape, dtype=np.float32) + rng.random(shape, dtype=np.float32) - np.float32(1.0))   # triangular, +-0.5 LSB
    P = params()
    _C = (Ctx(P), json.loads((WORK / "grade_params.json").read_text())["eye_thr"], g.mm_frames())


def render_float(i):
    ctx, thr, mm = _C
    I = g.yuv_to_rgb(*g.read_frame_yuv(mm, i))
    al = v.read_alpha(i)
    return grade_frame(I, al, ctx, thr, i), al


def _eval(i):
    out, al = render_float(i)
    m = measure(out, al)
    m["frame_mean"] = float(luma(out).mean())
    return i, m


def summarize(ms, frames):
    first, last = ms[frames[0]], ms[frames[-1]]
    agg = {k: float(np.mean([m[k] for m in ms.values() if k in m])) for k in first}
    agg["head_dh"] = float(np.mean([abs(m["head_hue"] - m["body_hue"]) for m in ms.values()]))
    return agg, first, last


def table(ms, frames):
    agg, first, last = summarize(ms, frames)
    ok_all = True
    print(f"{'metric':36s} {'target':>14s} {'measured':>10s}")
    for k, lab, lo, hi in TARGETS:
        val = agg[k]
        ok = lo <= val <= hi
        ok_all &= ok
        print(f"{lab:36s} {f'{lo}-{hi}':>14s} {val:10.3f} {'ok' if ok else 'MISS'}")
    for k, lab, rel in (("w_sat", "Water sat drift first->last", 0.05), ("w_v", "Water V drift first->last", 0.03)):
        d = abs(last[k] - first[k]) / first[k]
        ok_all &= d < rel
        print(f"{lab:36s} {f'<{rel:.0%}':>14s} {d:10.1%} {'ok' if d < rel else 'MISS'}   ({first[k]:.3f} -> {last[k]:.3f})")
    fm = np.array([ms[i]["frame_mean"] for i in frames])
    return ok_all, agg


def run_eval(frames, procs=4):
    with mp.get_context("spawn").Pool(procs, initializer=ctx_init) as pool:
        return dict(pool.map(_eval, frames))


def cmd_tune(a):
    frames = [0, 90, 180, 270, 361]
    ms = run_eval(frames)
    ok, agg = table(ms, frames)
    print("ALL OK" if ok else "has misses")


# ----------------------------------------------------------------------------- render
def _init():
    ctx_init()


def _work(i):
    ctx, thr, mm = _C
    I = g.yuv_to_rgb(*g.read_frame_yuv(mm, i))
    out = grade_frame(I, v.read_alpha(i), ctx, thr, i)
    return i, b"".join(p.tobytes() for p in g.rgb_to_yuv8(out, 9876 + i))


def cmd_render(a):
    n = len(g.mm_frames())
    OUT.parent.mkdir(exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", g.FPS, "-i", "-",
           "-i", str(g.SRC), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k",
           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-chroma_sample_location", "left", "-r", g.FPS, "-movflags", "+faststart",
           str(WORK / "test_v3.mp4" if a.frames else OUT)]
    first, last = a.frames if a.frames else (0, n)
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs, initializer=_init) as pool:
        for k, (i, buf) in enumerate(pool.imap(_work, range(first, last), chunksize=1)):
            enc.stdin.write(buf)
            if k % 60 == 0:
                print(f"frame {i + 1}/{last} {time.time() - t0:.0f}s", flush=True)
    enc.stdin.close()
    print("ffmpeg exit", enc.wait(), f"{time.time() - t0:.0f}s")


def decode_out():
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(OUT), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                    str(WORK / "v3_out.yuv")], check=True)
    return np.memmap(WORK / "v3_out.yuv", dtype=np.uint8, mode="r").reshape(-1, g.FB)


def cmd_check(_):
    mm = decode_out()
    n = len(mm)
    frames = sorted(set(list(range(0, n, 30)) + [n - 1]))
    ms = {}
    fm = []
    for i in range(n):
        y = luma(g.yuv_to_rgb(*g.read_frame_yuv(mm, i)))
        fm.append(float(y.mean()))
    for i in frames:
        rgb = g.yuv_to_rgb(*g.read_frame_yuv(mm, i))
        ms[i] = measure(rgb, v.read_alpha(i))
        ms[i]["frame_mean"] = fm[i]
    ok, agg = table(ms, frames)
    flick = float(np.mean(np.abs(np.diff(fm))))
    print(f"{'Mean |d frame luma| consecutive':36s} {'<=0.001':>14s} {flick:10.5f} {'ok' if flick <= 0.001 else 'MISS'}")
    print("water sat by frame:", " ".join(f"{ms[i]['w_sat']:.3f}" for i in frames))
    print("water V   by frame:", " ".join(f"{ms[i]['w_v']:.3f}" for i in frames))
    (WORK / "v3_check.json").write_text(json.dumps({"agg": agg, "flicker": flick, "frames": {str(k): m for k, m in ms.items()}}, indent=1))


def cmd_crop(a):
    mm3 = decode_out()
    mm2 = np.memmap(WORK / "v2_out.yuv", dtype=np.uint8, mode="r").reshape(-1, g.FB)
    al = v.read_alpha(0)
    ys, xs = np.where(al > 0.5)
    x0, y0 = max(0, xs.min() - 20), max(0, ys.min() - 10)
    cw, ch = min(g.W - x0, xs.max() - xs.min() + 40), min(g.H - y0, ys.max() - ys.min() + 20)
    tiles = [(g.yuv_to_rgb(*g.read_frame_yuv(m, 0))[y0:y0 + ch, x0:x0 + cw][..., ::-1] * 255).astype(np.uint8) for m in (mm2, mm3)]
    cv2.imwrite(str(WORK / "v3_crop.jpg"), np.hstack([tiles[0], np.full((ch, 6, 3), 255, np.uint8), tiles[1]]), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print("crop", (x0, y0, cw, ch), "v2 | v3 frame 0 at 100%")


def cmd_sheet(_):
    mm = decode_out()
    idx = list(range(0, len(mm), 36))[:10]
    t = [cv2.resize((g.yuv_to_rgb(*g.read_frame_yuv(mm, i))[..., ::-1] * 255).astype(np.uint8), (216, 384), interpolation=cv2.INTER_AREA) for i in idx]
    cv2.imwrite(str(WORK / "v3_sheet.jpg"), np.vstack([np.hstack(t[:5]), np.hstack(t[5:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("sheet frames", idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("freeze", "tune", "check", "crop", "sheet"):
        sp.add_parser(c)
    r = sp.add_parser("render")
    r.add_argument("--procs", type=int, default=4)
    r.add_argument("--frames", type=int, nargs=2, default=None)
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)
