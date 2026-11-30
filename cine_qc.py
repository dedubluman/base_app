#!/usr/bin/env python3
"""Temporal / spatial QC of the final SAM 3.1 class alphas.

Per frame and class:
  area, centroid, bbox                        -> sudden jumps (vs +-3 frame median)
  flow IoU   warp(mask[t-1]) vs mask[t]       -> boundary displacement / lag / drift
  n_comp     disconnected components > 0.4 % of the silhouette -> floating fragments
  flicker    mean |alpha[t] - warp(alpha[t-1])| in the edge band
Writes masks/dive_cine/qc_final.json and prints the flagged frames.

    python cine_qc.py [--stage final|final_raw] [--sheet out.jpg]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from cine_final import CLS, flow_to, warp  # noqa: E402
from cine_util import MROOT, frame, overlay, save_rgb, sheet  # noqa: E402

THR = {"body": dict(flow_iou=0.93, area_jump=0.10), "shorts": dict(flow_iou=0.85, area_jump=0.25),
       "stick": dict(flow_iou=0.90, area_jump=0.15), "fins": dict(flow_iou=0.75, area_jump=0.40)}


def rd(stage: str, c: str, t: int):
    m = cv2.imread(str(MROOT / stage / c / f"{t:05d}.png"), 0)
    return None if m is None else m.astype(np.float32) / 255.0


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def edge_band(m: np.ndarray, r: int = 4) -> np.ndarray:
    b = (m > 0.5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return (cv2.dilate(b, k) - cv2.erode(b, k)) > 0


def run(stage="final", n=433, log=print):
    rows = []
    prev = {}
    for t in range(n):
        cur = {c: rd(stage, c, t) for c in CLS}
        for c in CLS:
            m = cur[c]
            r = {"t": t, "cls": c}
            if m is None:
                r["missing"] = True; rows.append(r); continue
            b = m > 0.5
            r["area"] = int(b.sum())
            if b.any():
                ys, xs = np.nonzero(b)
                r["cx"], r["cy"] = round(float(xs.mean()), 1), round(float(ys.mean()), 1)
                if c == "body":
                    nlab, lbl, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
                    areas = sorted(st[1:, 4], reverse=True)
                    r["n_comp"] = int(sum(1 for a in areas[1:] if a > 0.004 * max(areas[0], 1)))
            if t > 0 and prev.get(c) is not None:
                fl = flow_to(t - 1, t)
                w = warp(prev[c], fl)
                r["flow_iou"] = round(iou(w > 0.5, b), 4)
                band = edge_band(m)
                if band.any():
                    r["flicker"] = round(float(np.abs(m - w)[band].mean()), 4)
            rows.append(r)
        prev = cur
        if t % 100 == 0:
            log("qc", t)
    # area jumps against the +-3 median
    for c in CLS:
        rc = [r for r in rows if r["cls"] == c and "area" in r]
        ar = np.array([r["area"] for r in rc], np.float32)
        for i, r in enumerate(rc):
            lo, hi = max(0, i - 3), min(len(rc), i + 4)
            med = float(np.median(np.delete(ar[lo:hi], i - lo)))
            if med > 200:
                r["area_jump"] = round(abs(float(ar[i]) - med) / med, 4)
    (MROOT / f"qc_{stage}.json").write_text(json.dumps(rows))
    return rows


def flagged(rows):
    out = []
    for r in rows:
        th = THR[r["cls"]]
        why = []
        if r.get("flow_iou", 1) < th["flow_iou"]:
            why.append(f"flow_iou {r['flow_iou']}")
        if r.get("area_jump", 0) > th["area_jump"]:
            why.append(f"area_jump {r['area_jump']}")
        if r.get("n_comp", 0) > 0:
            why.append(f"{r['n_comp']} extra comps")
        if r.get("missing"):
            why.append("missing")
        if why:
            out.append((r["t"], r["cls"], ", ".join(why)))
    return out


def summary(rows):
    for c in CLS:
        rc = [r for r in rows if r["cls"] == c]
        fi = [r["flow_iou"] for r in rc if "flow_iou" in r]
        fl = [r["flicker"] for r in rc if "flicker" in r]
        ar = [r["area"] for r in rc if "area" in r]
        if fi:
            print(f"{c:7s} frames {len(ar):3d} area med {int(np.median(ar)):6d} | flow IoU mean {np.mean(fi):.3f} "
                  f"min {np.min(fi):.3f} p5 {np.percentile(fi, 5):.3f} | edge flicker mean {np.mean(fl):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="final")
    ap.add_argument("--sheet", default="")
    a = ap.parse_args()
    rows = run(a.stage)
    summary(rows)
    fl = flagged(rows)
    print(f"{len(fl)} flagged (frame, class, reason):")
    for f in fl[:120]:
        print(" ", f)
    if a.sheet and fl:
        ts = sorted({t for t, _, _ in fl})[:16]
        tiles = []
        for t in ts:
            m = {c: (rd(a.stage, c, t) > 0.5) if rd(a.stage, c, t) is not None else None for c in CLS}
            tiles.append(overlay(frame(t), m, alpha=0.35, label=str(t)))
        save_rgb(a.sheet, sheet(tiles, 4, 0.4))
