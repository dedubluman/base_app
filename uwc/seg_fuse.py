#!/usr/bin/env python3
"""Fuse the forward/backward SAM 3.1 tracks of every anchor interval and validate them.

Per interval and object:  M_t = (1-w) F_t + w B_t  thresholded at 0.5, w = (t-a)/(b-a): the pass seeded
closest to a frame dominates it; where both passes agree the result is the common mask.
Validation (written to work/seg_report.json, flagged frames printed):
  * forward/backward agreement  IoU(F_t, B_t), area ratio
  * optical-flow temporal consistency: DIS flow between consecutive frames warps M_t into t+1 and is
    compared with M_{t+1} (IoU, area change)
Frames that fail are candidate new anchors (re-detection + re-tracking) -- never silently accepted.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *
from uwc.seg_track import TRK, CUR, OBJS, load_track
from uwc.flow import flow, warp_back, iou

RAW = WORK / "masks_raw"


def read_cur(f, n):
    p = CUR / f"{f:05d}_{n}.png"
    return (cv2.imread(str(p), 0) > 127) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", type=int, nargs="+", required=True)
    a = ap.parse_args()
    anchors = sorted(a.anchors)
    diag = {}
    for n in OBJS:
        (RAW / n).mkdir(parents=True, exist_ok=True)
    for lo, hi in zip(anchors[:-1], anchors[1:]):
        fp, bp = TRK / f"{lo:05d}_{hi:05d}_f.npz", TRK / f"{lo:05d}_{hi:05d}_b.npz"
        frames, F = load_track(fp) if fp.exists() else (list(range(lo, hi + 1)), {})
        _, B = load_track(bp) if bp.exists() else (frames, {})
        for n in OBJS:
            f_, b_ = F.get(n), B.get(n)
            for i, t in enumerate(frames):
                w = (t - lo) / max(1, hi - lo)
                if f_ is not None and b_ is not None:
                    m = ((1 - w) * f_[i] + w * b_[i]) > 0.5
                    agree = iou(f_[i], b_[i])
                    ar = float(f_[i].sum() / max(1, b_[i].sum()))
                elif f_ is not None or b_ is not None:
                    m = (f_ if f_ is not None else b_)[i]; agree, ar = -1.0, 1.0   # single-source
                else:
                    continue
                cm = read_cur(t, n)
                if cm is not None and t in (lo, hi):
                    m = cm                                     # curated anchor mask wins on its own frame
                cv2.imwrite(str(RAW / n / f"{t:05d}.png"), m.astype(np.uint8) * 255)
                diag.setdefault(n, {})[t] = {"area": int(m.sum()), "iou_fb": round(agree, 3), "area_ratio_fb": round(ar, 3)}
    # frames SAM did not track (stride > 1): flow-interpolate from the two neighbouring tracked masks
    n_fr = max(max(d) for d in diag.values()) + 1
    for t in range(n_fr):
        miss = [n for n in OBJS if n in diag and t not in diag[n]]
        if not miss:
            continue
        img = cv2.imread(str(FRAMES / f"{t:05d}.png"))
        fls = {}
        for n in miss:
            t0 = max(k for k in diag[n] if k < t); t1 = min(k for k in diag[n] if k > t)
            ws = []
            for tt in (t0, t1):
                if tt not in fls:
                    fls[tt] = flow(img, cv2.imread(str(FRAMES / f"{tt:05d}.png")))
                m = cv2.imread(str(RAW / n / f"{tt:05d}.png"), 0)
                ws.append(warp_back((m > 127).astype(np.float32), fls[tt]))
            wgt0 = (t1 - t) / (t1 - t0)
            m = (wgt0 * ws[0] + (1 - wgt0) * ws[1]) > 0.5
            cv2.imwrite(str(RAW / n / f"{t:05d}.png"), m.astype(np.uint8) * 255)
            diag[n][t] = {"area": int(m.sum()), "iou_fb": -2.0, "area_ratio_fb": 1.0,
                          "interp_iou": round(iou(ws[0] > 0.5, ws[1] > 0.5), 3)}
    # flow-consistency of consecutive fused masks (person + stick are the large, reliable ones)
    prev_img = None
    for t in range(n_fr):
        img = cv2.imread(str(FRAMES / f"{t:05d}.png"))
        if prev_img is not None:
            fl = flow(img, prev_img)             # t -> t-1, in t's grid
            for n in OBJS:
                pm = cv2.imread(str(RAW / n / f"{t - 1:05d}.png"), 0)
                cm = cv2.imread(str(RAW / n / f"{t:05d}.png"), 0)
                if pm is None or cm is None or n not in diag or t not in diag[n]:
                    continue
                wm = warp_back((pm > 127).astype(np.float32), fl) > 0.5
                diag[n][t]["iou_flow"] = round(iou(wm, cm > 127), 3)
                diag[n][t]["area_chg"] = round(float((cm > 127).sum() / max(1, (pm > 127).sum())), 3)
        prev_img = img
    (WORK / "seg_report.json").write_text(json.dumps(diag))
    # summary + flagged frames
    for n in OBJS:
        if n not in diag:
            print(f"{n}: no masks"); continue
        d = diag[n]
        fb = [(t, v["iou_fb"]) for t, v in d.items() if v["iou_fb"] >= 0]
        bad_fb = [t for t, x in fb if x < 0.90]
        bad_in = [t for t, v in d.items() if v.get("interp_iou", 1) < 0.85]
        bad_fl = [t for t, v in d.items() if v.get("iou_flow", 1) < 0.90 or not (0.85 < v.get("area_chg", 1) < 1.18)]
        miss = [t for t in range(n_fr) if t not in d or d[t]["area"] < 25]
        print(f"{n:8s} frames {len(d):3d}  fb-IoU mean {np.mean([x for _, x in fb]) if fb else float('nan'):.3f} "
              f"min {min([x for _, x in fb]) if fb else float('nan'):.3f} | fb<0.90: {bad_fb[:25]} | interp<0.85: {bad_in[:20]} | flow-flag: {bad_fl[:25]} | empty: {miss[:15]}")


if __name__ == "__main__":
    main()
