#!/usr/bin/env python3
"""Verification of the final MP4 against the brief.

 1. container / codec / geometry / frame count / audio (ffprobe)
 2. skin-tone consistency: per-frame lit-skin hue / chroma / lightness of the
    OUTPUT inside the skin mask (hue must stay warm, never cyan/green)
 3. temporal stability of the skin colour (frame-to-frame change)
 4. reference match: output vs the three graded stills (non-person pixels)
 5. contact sheets: before/after, mask overlay
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa
from uwskin.skin import srgb2lin, LUMA

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR / "diver_graded_1080p.mp4"
H, W, NEW_W = 1078, 1232, 1234
PAD = (1920 - NEW_W) // 2


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=index,codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,duration,color_space,color_range,sample_rate,channels:format=format_name,duration",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def decode_frames(path, ids):
    """Decode selected frames of the output as RGB uint8 1920x1080."""
    sel = "+".join(f"eq(n\\,{i})" for i in ids)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select='{sel}',scale=in_range=tv:in_color_matrix=bt709:out_range=pc,format=rgb24",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)
    return {i: fr[k] for k, i in enumerate(sorted(ids))}


def to_1080(mask):
    sc = cv2.resize(mask, (NEW_W, 1080), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((1080, 1920), np.float32)
    canvas[:, PAD:PAD + NEW_W] = sc
    return canvas


def main():
    info = probe(OUT)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    print("== 1. container / stream checks")
    print(f"   container {info['format']['format_name']}, video {v['codec_name']} ({v.get('profile')}), {v['width']}x{v['height']}, {v['pix_fmt']}, "
          f"fps {v['r_frame_rate']} (avg {v['avg_frame_rate']}), frames {v.get('nb_frames')}, duration {v.get('duration')}s, "
          f"colour {v.get('color_space')}/{v.get('color_range')}")
    print(f"   audio: {None if a is None else (a['codec_name'], a['sample_rate'], a['channels'], a.get('duration'))}")
    ok = (v["codec_name"] == "h264" and v["width"] == 1920 and v["height"] == 1080 and "mp4" in info["format"]["format_name"] and v.get("nb_frames") == "294")
    print(f"   -> H.264 / mp4 / 1920x1080 / 294 frames: {'PASS' if ok else 'FAIL'}")

    # ---- 2/3 skin colour across the swimmer frames ---------------------------------
    rows = []
    ids = list(range(148, 294, 4))
    dec = decode_frames(OUT, ids)
    for i in ids:
        al = cv2.imread(str(WORK / "masks" / "skin_alpha" / f"{i:05d}.png"), 0)
        if al is None:
            continue
        al = to_1080(al.astype(np.float32) / 255)
        m = al >= 0.5
        if m.sum() < 300:
            continue
        out = dec[i].astype(np.float32) / 255
        src = cv2.cvtColor(cv2.imread(str(frame_path(i))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        src1080 = np.zeros((1080, 1920, 3), np.float32)
        src1080[:, PAD:PAD + NEW_W] = cv2.resize(src, (NEW_W, 1080), interpolation=cv2.INTER_AREA)
        ysrc = cv2.GaussianBlur(srgb2lin(src1080), (0, 0), 1.2) @ LUMA
        lit = m & (ysrc >= 0.7 * np.percentile(ysrc[m], 80))
        sh = m & (ysrc < 0.35 * np.percentile(ysrc[m], 80))
        rec = {"frame": i, "n": int(m.sum())}
        for tag, mm in (("lit", lit), ("shade", sh), ("all", m)):
            if mm.sum() > 100:
                lab = rgb2lab(np.clip(out[mm], 0, 1).reshape(-1, 1, 3).astype(np.float64)).reshape(-1, 3)
                med = np.median(lab, 0)
                rec[tag] = {"L": float(med[0]), "a": float(med[1]), "b": float(med[2]),
                            "hue": float(np.degrees(np.arctan2(med[2], med[1]))), "C": float(np.hypot(med[1], med[2]))}
        rows.append(rec)
    print("== 2. skin colour in the OUTPUT (median Lab inside the skin mask)")
    print("   frame   skin_px |  lit: L    a     b   hue   C  |  shaded: L   a    b   hue   C |  all-skin hue")
    for r in rows:
        li, sh, al_ = r.get("lit"), r.get("shade"), r.get("all")
        f = lambda d: "   n/a              " if d is None else f"{d['L']:5.1f} {d['a']:5.1f} {d['b']:5.1f} {d['hue']:5.0f} {d['C']:4.1f}"
        print(f"   {r['frame']:5d} {r['n']:8d} | {f(li)} | {f(sh)} | {al_['hue']:5.0f}")
    lit_rows = [r for r in rows if "lit" in r and r["frame"] >= 152]
    hues_lit = np.array([r["lit"]["hue"] for r in lit_rows])
    bad_lit = [r["frame"] for r in lit_rows if not (40 <= r["lit"]["hue"] <= 95)]
    sh_rows = [r for r in rows if "shade" in r and r["frame"] >= 152]
    bad_sh = [r["frame"] for r in sh_rows if r["shade"]["C"] > 6 or r["shade"]["a"] < -2.0]
    print(f"   lit skin (frames >= 152): hue {hues_lit.min():.0f}..{hues_lit.max():.0f} deg, chroma {min(r['lit']['C'] for r in lit_rows):.1f}..{max(r['lit']['C'] for r in lit_rows):.1f}; "
          f"frames with hue outside the warm band 40..95: {bad_lit or 'none'}")
    print(f"   shaded skin: max chroma {max(r['shade']['C'] for r in sh_rows):.1f}, min a* {min(r['shade']['a'] for r in sh_rows):.1f} "
          f"(neutral = chroma<=6 and a*>=-2); frames failing: {bad_sh or 'none'}")
    if len(hues_lit) > 2:
        d = np.abs(np.diff(hues_lit))
        print(f"   frame-to-frame (4-frame step) change in lit-skin hue: {d.mean():.1f} deg mean, {d.max():.1f} max")

    # ---- 4. reference match ------------------------------------------------------
    meta = json.loads((WORK / "ref_match.json").read_text())
    gids = [210, 172, meta["2"]["graded_frame"]]
    dec2 = decode_frames(OUT, gids)
    print("== 4. match to the graded reference stills (non-person pixels, dE2000 median / p90), output vs reference")
    P = WORK / "probe"
    for (frame, gname, exm) in [(gids[0], meta["0"]["graded"], "f210_person_0.png"), (gids[1], meta["1"]["graded"], "f172_person_0.png"), (gids[2], meta["2"]["graded"], "f73_diver_0.png")]:
        o = dec2[frame][:, PAD:PAD + NEW_W].astype(np.float32) / 255
        ref = cv2.cvtColor(cv2.imread(str(UPLOADS / gname)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        h, w = ref.shape[:2]
        o = cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA)
        pm = cv2.imread(str(P / exm), 0) > 127
        pm = cv2.resize(pm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        valid = ~(cv2.dilate(pm.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
        lo, lr = cv2.GaussianBlur(o, (0, 0), 1.5), cv2.GaussianBlur(ref, (0, 0), 1.5)
        d = deltaE_ciede2000(rgb2lab(np.clip(lo, 0, 1)), rgb2lab(np.clip(lr, 0, 1)))[valid]
        print(f"   frame {frame}: dE00 median {np.median(d):.2f} p90 {np.percentile(d, 90):.2f}")
    return rows


if __name__ == "__main__":
    main()
