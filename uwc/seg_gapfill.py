#!/usr/bin/env python3
"""Temporal gap-fill of the small parts (dive mask, shorts, watch).

The tracker occasionally loses one of these for a few frames and picks it up again; for those frames the region
would be graded as skin and flicker. Where a part is present on both sides of a short gap it is carried across it
with chained optical-flow warps from both ends and blended (a gap touching only one valid side is filled for a few
frames only). Gaps longer than the limit are genuine absences (e.g. the diver looks away) and stay empty.

masks_raw -> masks_filled (all objects copied; filled frames replaced)
"""
from __future__ import annotations
import shutil, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *
from uwc.flow import flow, warp_back

RAW = WORK / "masks_raw"
OUT = WORK / "masks_filled"
# object -> (min area for a valid frame, max area, longest two-sided gap, longest one-sided fill)
RULES = {"mask": (3500, 22000, 30, 12), "shorts": (1200, 40000, 20, 8), "watch": (150, 6000, 14, 6)}


def rd(obj, t):
    return cv2.imread(str(RAW / obj / f"{t:05d}.png"), 0) > 127


def main(n=304):
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(RAW, OUT)
    imgs = {}
    def img(t):
        if t not in imgs:
            if len(imgs) > 40: imgs.pop(next(iter(imgs)))
            imgs[t] = cv2.imread(str(FRAMES / f"{t:05d}.png"))
        return imgs[t]
    report = {}
    for obj, (amin, amax, gap2, gap1) in RULES.items():
        area = np.array([rd(obj, t).sum() if (RAW / obj / f"{t:05d}.png").exists() else 0 for t in range(n)])
        valid = (area >= amin) & (area <= amax)
        filled = []
        t = 0
        while t < n:
            if valid[t]:
                t += 1; continue
            s = t
            while t < n and not valid[t]:
                t += 1
            e = t - 1                                   # invalid run [s, e]
            before = s - 1 if s > 0 and valid[s - 1] else None
            after = e + 1 if e + 1 < n and valid[e + 1] else None
            L = e - s + 1
            if before is not None and after is not None and L <= gap2:
                mode = "both"
            elif (before is not None) != (after is not None) and L > 0:
                mode = "one"; L_eff = min(L, gap1)
            else:
                continue
            Fm, Bm = {}, {}
            if before is not None:
                M = rd(obj, before).astype(np.float32)
                lim = e if mode == "both" else min(e, before + gap1)
                for tt in range(before + 1, lim + 1):
                    M = warp_back(M, flow(img(tt), img(tt - 1))); Fm[tt] = M
            if after is not None:
                M = rd(obj, after).astype(np.float32)
                lim = s if mode == "both" else max(s, after - gap1)
                for tt in range(after - 1, lim - 1, -1):
                    M = warp_back(M, flow(img(tt), img(tt + 1))); Bm[tt] = M
            for tt in range(s, e + 1):
                if tt in Fm and tt in Bm:
                    w = (tt - before) / (after - before)
                    m = ((1 - w) * Fm[tt] + w * Bm[tt]) > 0.5
                elif tt in Fm:
                    m = Fm[tt] > 0.5
                elif tt in Bm:
                    m = Bm[tt] > 0.5
                else:
                    continue
                if m.sum() < amin * 0.5:
                    continue
                cv2.imwrite(str(OUT / obj / f"{tt:05d}.png"), m.astype(np.uint8) * 255); filled.append(tt)
        report[obj] = {"valid_before": int(valid.sum()), "filled": len(filled), "filled_frames": filled[:60]}
        print(f"{obj:7s} valid {int(valid.sum()):3d}/{n}  gap-filled {len(filled):3d} frames")
    return report


if __name__ == "__main__":
    main()
