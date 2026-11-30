#!/usr/bin/env python3
"""Quality-control helpers.

    python -m uwc.qc masks  --frames 0 30 ... --out sheet.jpg      # overlay of the fused masks
    python -m uwc.qc video  --video FILE.mp4 --out report.json     # temporal stability metrics of an encoded video
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import FRAMES, WORK
from uwc.flow import flow, warp_back, iou

RAW = WORK / "masks_raw"
OBJS = ["person", "hair", "snorkel", "shorts", "watch", "mask", "stick"]
COL = {"person": (0, 255, 255), "hair": (255, 255, 0), "snorkel": (0, 0, 255), "shorts": (0, 255, 0),
       "watch": (255, 255, 255), "mask": (255, 0, 255), "stick": (0, 128, 255)}


def mask_sheet(frames, out, cols=4, scale=0.4, crop=None):
    tiles = []
    for f in frames:
        img = cv2.imread(str(FRAMES / f"{f:05d}.png"))
        o = img.copy()
        for n in OBJS:
            p = RAW / n / f"{f:05d}.png"
            if not p.exists():
                continue
            m = cv2.imread(str(p), 0) > 127
            o[m] = (0.5 * o[m] + 0.5 * np.array(COL[n])).astype(np.uint8)
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(o, cnt, -1, COL[n], 2)
        if crop:
            x0, y0, x1, y1 = crop
            o = o[y0:y1, x0:x1]
        o = cv2.resize(o, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.putText(o, str(f), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(o)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 86])


def decode(video):
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(video)]))
    w, h = probe["streams"][0]["width"], probe["streams"][0]["height"]
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                          stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = pr.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)


def video_metrics(video):
    """Per frame: mean luma / chroma of the whole frame, of the skin region (person minus gear/hair masks)
    and of the water region, plus the hue of each. Pumping = jumps in these between neighbouring frames."""
    rows = []
    for t, fr in enumerate(decode(video)):
        h, w = fr.shape[:2]
        def mk(name):
            p = RAW / name / f"{t:05d}.png"
            m = cv2.imread(str(p), 0) if p.exists() else None
            return None if m is None else cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        person = mk("person"); gear = np.zeros((h, w), bool)
        for n in ("hair", "snorkel", "shorts", "watch", "mask", "stick"):
            m = mk(n)
            if m is not None:
                gear |= m
        skin = None if person is None else cv2.erode((person & ~cv2.dilate(gear.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        water = None if person is None else ~cv2.dilate((person | gear).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV).astype(np.float32)
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB).astype(np.float32)
        def stats(m):
            if m is None or m.sum() < 200:
                return None
            hh = hsv[..., 0][m] * 2 * np.pi / 180
            return {"L": float(lab[..., 0][m].mean() * 100 / 255), "a": float(lab[..., 1][m].mean() - 128),
                    "b": float(lab[..., 2][m].mean() - 128),
                    "hue": float((np.degrees(np.arctan2(np.sin(hh).mean(), np.cos(hh).mean())) % 360)),
                    "sat": float(hsv[..., 1][m].mean() / 255)}
        rows.append({"t": t, "all": stats(np.ones((h, w), bool)), "skin": stats(skin), "water": stats(water),
                     "clip_hi": float((fr.max(2) >= 250).mean()), "clip_lo": float((fr.max(2) <= 4).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("masks"); m.add_argument("--frames", type=int, nargs="+", required=True)
    m.add_argument("--out", required=True); m.add_argument("--cols", type=int, default=4)
    m.add_argument("--scale", type=float, default=0.4); m.add_argument("--crop", type=int, nargs=4)
    v = sub.add_parser("video"); v.add_argument("--video", required=True); v.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "masks":
        mask_sheet(a.frames, a.out, a.cols, a.scale, a.crop)
    else:
        Path(a.out).write_text(json.dumps(video_metrics(a.video)))


if __name__ == "__main__":
    main()
