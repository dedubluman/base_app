#!/usr/bin/env python3
"""Step 4: grade every frame (parallel, lossless PNG intermediates) and encode ONE final H.264 MP4.

    python starart_render.py --input inputs/player_export.mov --output output/player_export_graded_1080p.mp4
Layouts: pillarbox (default, exactly 1920x1080), blur (1920x1080, blurred-fill sides), portrait (1080x1920).
"""
from __future__ import annotations
import argparse, json, subprocess, shutil
import multiprocessing as mp
from pathlib import Path
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
from starart import grade as G

REPO = Path(__file__).resolve().parent
_ctx = {}


def smooth(v, sigma=3.0):
    v = np.array(v, np.float64)
    ok = ~np.isnan(v)
    if ok.sum() == 0:
        return v
    v = np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok])
    return gaussian_filter1d(v, sigma, mode="nearest")


def load_alpha(root, name, i):
    m = cv2.imread(str(root / "final" / name / f"{i:05d}.png"), 0)
    return m.astype(np.float32) / 255


def render_one(i):
    c = _ctx
    rgb = cv2.cvtColor(cv2.imread(str(c["png"] / f"{i:05d}.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    star, art = load_alpha(c["root"], "starfish", i), load_alpha(c["root"], "artifact", i)
    st = {k: float(c["stats"][k][i]) for k in c["stats"]}
    star, art, art_w = G.prepare_mattes(rgb, star, art)
    out = G.render_frame(rgb, c["params"], star, art, c["P"], st, art_w)
    # TPDF dither (+/-1 LSB) so deep teal gradients do not band after 8-bit quantisation + x264
    rng = np.random.default_rng(1000 + i)
    d = (rng.random(out.shape, np.float32) - rng.random(out.shape, np.float32)) / 255.0
    q = np.clip(out + d, 0, 1)
    cv2.imwrite(str(c["gdir"] / f"{i:05d}.png"), cv2.cvtColor((q * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return i


def init(ctx):
    global _ctx
    _ctx = ctx
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--layout", choices=["pillarbox", "blur", "portrait"], default="pillarbox")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--frames", default=None, help="a:b subset for tests (skips encode)")
    a = ap.parse_args()
    stem = a.input.stem
    root = REPO / "masks" / f"{stem}__sa"
    cache = REPO / ".cache"
    png = cache / f"frames_png_{stem}"
    if not (png / "00000.png").exists():
        png.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a.input), "-fps_mode", "passthrough",
                        "-start_number", "0", str(png / "%05d.png")], check=True)
    n = len(list(png.glob("*.png")))
    look = json.loads((REPO / "starart/look.json").read_text())
    P = look["params"]
    P["art_clarity"] = tuple(P["art_clarity"])

    # pre-pass: per-frame region statistics, temporally smoothed (kills flicker in the regional looks)
    raw = {"art_Lm": [], "star_mu": [], "star_cm": []}
    for i in range(n):
        rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(png / f"{i:05d}.png")), (540, 960), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        s = cv2.resize(load_alpha(root, "starfish", i), (540, 960)); r = cv2.resize(load_alpha(root, "artifact", i), (540, 960))
        for k, v in G.region_stats(rgb, s, r).items():
            raw[k].append(v)
    stats = {k: smooth(v) for k, v in raw.items()}
    ang = np.array(raw["star_mu"], float)
    ok = ~np.isnan(ang)
    if ok.any():  # circular smoothing for the hue angle
        ang = np.interp(np.arange(n), np.flatnonzero(ok), ang[ok])
        stats["star_mu"] = np.arctan2(gaussian_filter1d(np.sin(ang), 3, mode="nearest"),
                                      gaussian_filter1d(np.cos(ang), 3, mode="nearest"))
    gdir = cache / f"graded_{stem}"
    shutil.rmtree(gdir, ignore_errors=True); gdir.mkdir(parents=True)
    lo, hi = (0, n) if a.frames is None else map(int, a.frames.split(":"))
    ctx = dict(png=png, gdir=gdir, root=root, params=look["global"], P=P, stats=stats)
    print(f"[render] grading frames {lo}-{hi - 1} on {a.workers} workers", flush=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(ctx,)) as pool:   # fork + OpenCV threads deadlocks
        for k, _ in enumerate(pool.imap_unordered(render_one, range(lo, hi))):
            if k % 25 == 0:
                print(f"[render] {k}/{hi - lo}", flush=True)
    if a.frames:
        print("[render] subset done (no encode)"); return
    encode(a, gdir)


def encode(a, gdir):
    pr = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                             "stream=r_frame_rate", "-of", "json", str(a.input)]))
    fps = pr["streams"][0]["r_frame_rate"]
    if a.layout == "portrait":
        vf = "scale=1080:1920:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p"
    elif a.layout == "blur":
        vf = ("split[a][b];[a]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,boxblur=40:4,eq=brightness=-0.12[bg];"
              "[b]scale=-2:1080:flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:0,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
    else:
        vf = ("scale=-2:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,"
              "pad=1920:1080:(ow-iw)/2:0:black,format=yuv420p")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-i", str(gdir / "%05d.png"), "-i", str(a.input),
           "-map", "0:v:0", "-map", "1:a:0?", "-vf", vf,
           "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-x264-params", "aq-mode=3:aq-strength=0.9:deblock=-1,-1", "-r", fps,
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(a.output)]
    print("[encode]", " ".join(cmd[-8:]), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[encode] wrote {a.output} ({a.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
