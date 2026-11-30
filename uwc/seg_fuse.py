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
    img_cache = {}
    def img_of(t):
        if t not in img_cache:
            if len(img_cache) > 40:
                img_cache.clear()
            img_cache[t] = cv2.imread(str(FRAMES / f"{t:05d}.png"))
        return img_cache[t]

    def densify(frames, arrs, lo, hi):
        """{obj: {t: bool mask}} for every t in lo..hi; frames SAM did not track (stride>1) are
        interpolated from the two neighbouring tracked masks with DIS optical flow."""
        out = {}
        flows = {}
        for n, st in arrs.items():
            have = {t: st[k] for k, t in enumerate(frames)}
            full = dict(have)
            for t in range(lo, hi + 1):
                if t in have:
                    continue
                prev = [k for k in have if k < t]; nxt = [k for k in have if k > t]
                if not prev or not nxt:
                    full[t] = have[min(have, key=lambda k: abs(k - t))]; continue
                t0, t1 = max(prev), min(nxt)
                ws = []
                for tt in (t0, t1):
                    if (t, tt) not in flows:
                        flows[(t, tt)] = flow(img_of(t), img_of(tt))
                    ws.append(warp_back(have[tt].astype(np.float32), flows[(t, tt)]))
                w0 = (t1 - t) / (t1 - t0)
                full[t] = (w0 * ws[0] + (1 - w0) * ws[1]) > 0.5
            out[n] = full
        return out

    for lo, hi in zip(anchors[:-1], anchors[1:]):
        fp, bp = TRK / f"{lo:05d}_{hi:05d}_f.npz", TRK / f"{lo:05d}_{hi:05d}_b.npz"
        Ff, F0 = load_track(fp) if fp.exists() else ([], {})
        Bf, B0 = load_track(bp) if bp.exists() else ([], {})
        # SAM yields no output for the frame a pass is seeded on: use the curated anchor mask there
        for arrs, fr, seed in ((F0, Ff, lo), (B0, Bf, hi)):
            for n, st in arrs.items():
                cm = read_cur(seed, n)
                if cm is not None and seed in fr:
                    st[fr.index(seed)] = cm
        # the tracker's first output after a seed is unreliable (warm-up): drop it, flow-interpolate instead
        def drop(frames, arrs, k):
            if len(frames) <= 3:
                return frames, arrs
            keep = [i for i in range(len(frames)) if i != k % len(frames)]
            return [frames[i] for i in keep], {n: st[keep] for n, st in arrs.items()}
        Ff, F0 = drop(Ff, F0, 1) if F0 else (Ff, F0)
        Bf, B0 = drop(Bf, B0, -2) if B0 else (Bf, B0)
        F = densify(Ff, F0, lo, hi); B = densify(Bf, B0, lo, hi)
        for n in OBJS:
            for t in range(lo, hi + 1):
                w = (t - lo) / max(1, hi - lo)
                fm = F.get(n, {}).get(t); bm = B.get(n, {}).get(t)
                if fm is not None and bm is not None:
                    m = ((1 - w) * fm + w * bm) > 0.5
                    agree = iou(fm, bm)
                    ar = float(fm.sum() / max(1, bm.sum()))
                elif fm is not None or bm is not None:
                    m = fm if fm is not None else bm; agree, ar = -1.0, 1.0   # single-source
                else:
                    continue
                cm = read_cur(t, n)
                if cm is not None and t in (lo, hi):
                    m = cm                                     # curated anchor mask wins on its own frame
                cv2.imwrite(str(RAW / n / f"{t:05d}.png"), m.astype(np.uint8) * 255)
                diag.setdefault(n, {})[t] = {"area": int(m.sum()), "iou_fb": round(agree, 3), "area_ratio_fb": round(ar, 3)}
    n_fr = max(max(d) for d in diag.values()) + 1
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
