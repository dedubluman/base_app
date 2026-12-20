#!/usr/bin/env python3
"""Stage 3b-3d: cleanup -> full-res soft alpha -> numeric QC -> work/mask_qc.csv

    python -m fishgrade.s3b_process            # all frames
    python -m fishgrade.s3b_process --frames 3 4 5

Mask source priority per frame: work/sam/fixed (re-prompted) > work/sam/raw (pass 1).
Writes work/masks/clean/{i}.png (1008-px binary), work/masks/alpha/{i}.png (full-frame 8-bit soft alpha),
work/masks/state.json (per-frame ROI + stats) and work/mask_qc.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from fishgrade import alpha as A
from fishgrade import qc
from fishgrade.common import *  # noqa

RAW = SAM_DIR / "raw"
FIXED = SAM_DIR / "fixed"
CLEAN = MASK_DIR / "clean"
ALPHA = MASK_DIR / "alpha"
STATE = MASK_DIR / "state.json"
CSV = WORK / "mask_qc.csv"


def read_lr(i):
    for d in (FIXED, RAW):
        p = d / f"f{i:04d}.png"
        if p.exists():
            return cv2.imread(str(p), 0) > 127, d.name
    return None, None


def _work(args):
    i, lr = args
    cv2.setNumThreads(1)
    lroi = A.roi_from_lowres(lr)
    x0, y0, x1, y1 = A.roi_to_fullres(lroi)
    img = load_frame_f32(i, (x0, y0, x1, y1))
    al = A.refine_fullres(img, lr, lroi)
    ucov, ucblob, ucnt = qc.under_coverage(img, al)
    ew = qc.edge_width(al)
    a8 = np.rint(al * 255).astype(np.uint8)
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = a8
    cv2.imwrite(str(ALPHA / f"{i:04d}.png"), full)
    return i, dict(roi=[x0, y0, x1, y1], ucov=ucov, ucblob=ucblob, ucnt=ucnt, edge_w=ew), a8


def process(frames=None, workers=4, verbose=True):
    CLEAN.mkdir(parents=True, exist_ok=True)
    ALPHA.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    todo = list(range(N)) if frames is None else sorted(frames)
    # sequential cleanup (component choice follows the previous frame)
    lrs, src = {}, {}
    prev = None
    for i in range(N):
        m, s = read_lr(i)
        if m is None:
            prev = None
            continue
        lrs[i] = A.cleanup_lowres(m, prev)
        src[i] = s
        prev = lrs[i]
        cv2.imwrite(str(CLEAN / f"{i:04d}.png"), lrs[i].astype(np.uint8) * 255)
    jobs = [(i, lrs[i]) for i in todo if i in lrs]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for i, st, a8 in ex.map(_work, jobs):
            state[str(i)] = {**st, "source": src[i]}
    STATE.write_text(json.dumps(state))
    return state


def load_alpha_roi(i, state):
    x0, y0, x1, y1 = state[str(i)]["roi"]
    a = cv2.imread(str(ALPHA / f"{i:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
    return a.astype(np.float32) / 255.0, (x0, y0)


def full_mask(i, state):
    a, (x0, y0) = load_alpha_roi(i, state)
    m = np.zeros((H, W), bool)
    m[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a > 0.5
    return m


def shifted_iou(ma, mb, ca, cb):
    """IoU of mask a and b after translating b by the centroid difference (shape stability)."""
    dx, dy = int(round(ca[0] - cb[0])), int(round(ca[1] - cb[1]))
    Mx = np.float32([[1, 0, dx], [0, 1, dy]])
    mb2 = cv2.warpAffine(mb.astype(np.uint8), Mx, (mb.shape[1], mb.shape[0]), flags=cv2.INTER_NEAREST) > 0
    u = (ma | mb2).sum()
    return float((ma & mb2).sum() / u) if u else 0.0


def evaluate(state, spill=None, reprompts=None, only=None):
    """Compute per-frame QC rows; returns (rows, failing frame list)."""
    rows, st, masks = [], {}, {}
    for i in range(N):
        if str(i) not in state:
            rows.append(dict(frame=i, status="FAIL", reasons="missing"))
            continue
        a, (x0, y0) = load_alpha_roi(i, state)
        s = qc.mask_stats(a)
        s["cx"] += x0; s["cy"] += y0
        s["bbox"] = (s["bbox"][0] + x0, s["bbox"][1] + y0, s["bbox"][2] + x0, s["bbox"][3] + y0)
        st[i] = s
        masks[i] = (a > 0.5, (x0, y0))
    lens = {i: st[i]["length"] for i in st}
    _lr, _gr = {}, {}

    def lr_mask(k):
        if k not in _lr:
            p = CLEAN / f"{k:04d}.png"
            _lr[k] = (cv2.imread(str(p), 0) > 127) if p.exists() else None
        return _lr[k]

    def lr_gray(k):
        if k not in _gr:
            _gr[k] = cv2.imread(str(SAM_DIR / "frames" / f"{k:05d}.jpg"), 0)
        return _gr[k]
    for i in range(N):
        if i not in st or (only is not None and i not in only):
            continue
        j = i - 1 if i > 0 and (i - 1) in st else (i + 1 if (i + 1) in st else None)
        row = dict(frame=i, source=state[str(i)]["source"], area_px=st[i]["area"], cx=round(st[i]["cx"], 1),
                   cy=round(st[i]["cy"], 1), length_px=round(st[i]["length"], 1),
                   bbox="%d,%d,%d,%d" % st[i]["bbox"])
        reasons = []
        if j is not None:
            ma = np.zeros((H, W), bool); ma[masks[i][1][1]:masks[i][1][1] + masks[i][0].shape[0], masks[i][1][0]:masks[i][1][0] + masks[i][0].shape[1]] = masks[i][0]
            mb = np.zeros((H, W), bool); mb[masks[j][1][1]:masks[j][1][1] + masks[j][0].shape[0], masks[j][1][0]:masks[j][1][0] + masks[j][0].shape[1]] = masks[j][0]
            u = (ma | mb).sum()
            iou = float((ma & mb).sum() / u) if u else 0.0
            cur_lr, prv_lr = lr_mask(i), lr_mask(j)
            raw_lr, sim_lr, fl_lr, mc = qc.motion_compensated_iou(prv_lr, cur_lr, lr_gray(j), lr_gray(i)) if (cur_lr is not None and prv_lr is not None) else (iou, 0, 0, iou)
            ach = abs(st[i]["area"] - st[j]["area"]) / max(1, st[j]["area"]) * 100
            cj = float(np.hypot(st[i]["cx"] - st[j]["cx"], st[i]["cy"] - st[j]["cy"]))
            row.update(iou_prev=round(iou, 4), iou_mc=round(mc, 4), iou_sim=round(sim_lr, 4), iou_flow=round(fl_lr, 4),
                       area_chg_pct=round(ach, 2), centroid_jump_px=round(cj, 1))
            if mc < qc.IOU_MIN: reasons.append("iou")
            if ach > qc.AREA_CHG_MAX: reasons.append("area")
            if cj > qc.CENTROID_MAX_FRAC * st[i]["length"]: reasons.append("centroid")
        deficit = qc.length_deficit(lens, i)
        row["len_deficit_pct"] = round(deficit, 2)
        # a short fish alone is not evidence (fish turn / foreshorten): need a 2nd signal
        if deficit > qc.LEN_DEFICIT_MAX and (state[str(i)]["ucblob"] >= 150 or row.get("iou_mc", 1.0) < 0.955):
            reasons.append("tip_cut")
        row.update(under_cov=round(state[str(i)]["ucov"], 3), under_cov_blob_px=state[str(i)]["ucblob"],
                   under_cov_px=state[str(i)]["ucnt"], edge_w_px=round(state[str(i)]["edge_w"], 2))
        if state[str(i)]["ucblob"] > qc.UNDER_COV_BLOB_MAX: reasons.append("under_cov")
        if spill is not None and i in spill:
            row["spill"] = round(spill[i], 3)
            if spill[i] > qc.SPILL_MAX: reasons.append("spill")
        if reprompts:
            row["reprompts"] = reprompts.get(str(i), 0)
        row["status"] = "FAIL" if reasons else "pass"
        row["reasons"] = "+".join(reasons)
        rows.append(row)
    vp = SAM_DIR / "verified.json"
    verified = json.loads(vp.read_text()) if vp.exists() else {}
    for r in rows:      # frames whose flagged feature was verified by an independent re-prompt are exempt for those reasons only
        if r.get("status") == "FAIL" and str(r["frame"]) in verified and \
                set(filter(None, r["reasons"].split("+"))) <= set(verified[str(r["frame"])]):
            r["status"], r["reasons"] = "pass", "verified:" + r["reasons"]
    bad = [r["frame"] for r in rows if r["status"] == "FAIL"]
    return rows, bad


def write_csv(rows):
    keys = ["frame", "status", "reasons", "source", "reprompts", "area_px", "area_chg_pct", "iou_prev", "iou_mc", "iou_sim", "iou_flow",
            "centroid_jump_px", "length_px", "len_deficit_pct", "under_cov", "under_cov_blob_px", "under_cov_px", "edge_w_px", "spill",
            "cx", "cy", "bbox"]
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="*")
    a = ap.parse_args()
    set_threads()
    state = process(a.frames)
    rows, bad = evaluate(state)
    write_csv(rows)
    print(f"[qc] {N - len(bad)}/{N} pass; failing: {bad}")
