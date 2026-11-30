#!/usr/bin/env python3
"""Render the graded film.

    python -m uwc.render --stills 0 113 296 --out DIR       # QC stills (graded | raw), no encode
    python -m uwc.render --full --out FILE.mp4              # full grade + H.264 encode

Per frame: fixed look weights (B -> A -> C) blend the fitted LUTs; diver skin / hair / gear are graded
through their SAM 3.1 mattes; edge-preserving local contrast is added (not on the stick);
TPDF dither; Lanczos scale to 1080p inside ffmpeg; x264 High, yuv420p, BT.709, source audio copied.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import FRAMES, WORK
from uwc.colormodel import apply_lut
from uwc.grade import look_weights, blend_luts, clarity, dither, luma, LOOKS
from uwc.matte import soft_alpha, temporal_stabilise
from uwc.flow import flow, warp_back, fb_consistency

FIN = WORK / "masks_final"
SRC = "/root/.claude/uploads/d6437d5a-f7b6-5791-88da-bad48d6cea22/daf252ec-player_export.mov"
N_FRAMES = 304
FPS = "30000/1001"
GEAR = ["snorkel", "shorts", "watch", "mask", "stick"]

CFG = {
    "knots": {"b_end": 10, "a_start": 55, "a_end": 244, "c_start": 272},
    "clarity_r": 40, "clarity_eps": 0.15 ** 2,
    "clarity_water": {"B": 1.0, "A": 1.2, "C": 0.6},
    "clarity_skin": 0.35, "clarity_hair": 0.0, "clarity_gear": 0.0,
    "beta": 0.35,
}


def read_mask(obj, t):
    p = FIN / obj / f"{t:05d}.png"
    m = cv2.imread(str(p), 0) if p.exists() else None
    return None if m is None else m > 127


class Renderer:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.L = {k: v for k, v in np.load(WORK / "looks.npz").items()}
        self.conf = json.loads((WORK / "conf.json").read_text()) if (WORK / "conf.json").exists() else {}
        self.prev = None        # (bgr, alphas) of the previous frame
        self.rng = np.random.default_rng(1234)

    def alphas(self, t, img_bgr):
        h, w = img_bgr.shape[:2]
        z = np.zeros((h, w), bool)
        skin_m = read_mask("skin", t); skin_m = z if skin_m is None else skin_m
        hair = read_mask("hair", t); hair = z if hair is None else hair
        gear = z.copy()
        for n in GEAR:
            m = read_mask(n, t)
            if m is not None:
                gear |= m
        person = skin_m | hair | gear
        c = float(self.conf.get(str(t), 1.0))
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        a_gear = soft_alpha(gear, g)
        a_hair = soft_alpha(hair & ~gear, g) * (1 - a_gear)
        a_person = soft_alpha(person | gear | hair, g)
        a_skin = np.clip(a_person - a_gear - a_hair, 0, 1)
        # a pixel the person mask covers but no gear/hair mask claims is skin; confidence fades the whole diver grade
        return {"skin": a_skin * c, "hair": a_hair * c, "gear": a_gear * c}

    def stabilise(self, t, img_bgr, al):
        if self.prev is not None and self.prev[2] == t - 1:
            pimg, pal, _ = self.prev
            fl = flow(img_bgr, pimg)                     # t -> t-1 in t's grid
            err = fb_consistency(fl, flow(pimg, img_bgr))
            trust = np.clip(1.0 - err / 1.5, 0, 1).astype(np.float32)
            for k in al:
                al[k] = temporal_stabilise(al[k], warp_back(pal[k], fl), trust, self.cfg["beta"])
        self.prev = (img_bgr, {k: v.copy() for k, v in al.items()}, t)
        return al

    def grade(self, t, img_bgr, al):
        c = self.cfg
        x = img_bgr[..., ::-1].astype(np.float32) / 255.0
        w = look_weights(t, c["knots"])
        out_w = apply_lut(x, blend_luts(self.L, "water", w))
        out_s = apply_lut(x, blend_luts(self.L, "skin", w))
        out_h = apply_lut(x, blend_luts(self.L, "hair", w))
        out_g = apply_lut(x, blend_luts(self.L, "gear", w))
        a_s, a_h, a_g = al["skin"], al["hair"], al["gear"]
        a_w = np.clip(1 - a_s - a_h - a_g, 0, 1)
        out = out_w * a_w[..., None] + out_s * a_s[..., None] + out_h * a_h[..., None] + out_g * a_g[..., None]
        kw = sum(w[k] * c["clarity_water"][k] for k in LOOKS)
        amt = kw * a_w + c["clarity_skin"] * a_s + c["clarity_hair"] * a_h + c["clarity_gear"] * a_g
        out = clarity(out, amt.astype(np.float32), r=c["clarity_r"], eps=c["clarity_eps"])
        return np.clip(out, 0, 1)

    def render(self, t, sequential=False):
        img = cv2.imread(str(FRAMES / f"{t:05d}.png"))
        al = self.alphas(t, img)
        al = self.stabilise(t, img, al)
        return self.grade(t, img, al), img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", type=int, nargs="*")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=1234)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--crf", type=int, default=14)
    a = ap.parse_args()
    R = Renderer()
    if a.stills is not None:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        for t in a.stills:
            R.prev = None
            for tt in (max(0, t - 2), max(0, t - 1), t):      # warm up the temporal state like a sequential render
                g, img = R.render(tt)
            g8 = (np.clip(g, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(str(out / f"graded_{t:05d}.png"), g8)
        return
    if a.full:
        outp = Path(a.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        tmp = outp.with_suffix(".tmp.mp4")
        vf = (f"scale={a.w}:{a.h}:flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=tv,"
              "format=yuv420p")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", "1232x1078",
               "-framerate", FPS, "-i", "-", "-i", SRC, "-map", "0:v", "-map", "1:a?", "-vf", vf,
               "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-profile:v", "high", "-level", "4.1",
               "-x264-params", "aq-mode=3:aq-strength=0.9:deblock=-1,-1", "-pix_fmt", "yuv420p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-r", FPS, "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(tmp)]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for t in range(N_FRAMES):
            g, _ = R.render(t, True)
            g = dither(g, R.rng)
            pr.stdin.write((np.clip(g, 0, 1) * 65535 + 0.5).astype(np.uint16).tobytes())
            if t % 20 == 0:
                print(f"[render] {t}/{N_FRAMES} {time.time() - t0:.0f}s", flush=True)
        pr.stdin.close(); rc = pr.wait()
        if rc != 0:
            raise SystemExit(f"ffmpeg failed rc={rc}")
        tmp.rename(outp)
        print("RENDER_DONE", outp, flush=True)


if __name__ == "__main__":
    main()
