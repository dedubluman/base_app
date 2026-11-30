#!/usr/bin/env python3
"""Selfie-stick masks. SAM 3.1 text prompts rarely find the pole, so each anchor is seeded
geometrically (dark, elongated component entering from the bottom edge) and the seed is
turned into positive/negative point prompts for SAM 3.1, which draws the final mask.

    python -m uwc.seg_stick --frames 113 0 ...            # SAM-refined (needs SAM, ~1 min/frame)
    python -m uwc.seg_stick --frames 0 113 296 --heuristic-only   # provisional masks, no SAM
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *
from uwc.seg_track import CUR, OID, seed_points


def _hull_fill(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    out = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(out, [cv2.convexHull(c)], 1)
    return out > 0


def stick_heuristic(img, prior=None):
    """Dark elongated strip entering from the bottom edge, as a filled hull (the grip pattern punches holes
    in any threshold). Candidates come from several absolute thresholds and a local-contrast fallback; with a
    `prior` (neighbouring stick mask) they are confined to a corridor around it and ranked by overlap with it."""
    H, W = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    loc = cv2.blur(g, (81, 81))
    corridor = None
    if prior is not None:
        corridor = cv2.dilate(prior.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121))) > 0
    cands = [(g < T, f"T{T}") for T in (30, 36, 42, 48, 55, 62)] + [((g < 0.6 * loc) & (g < 90), "local")]
    best = None
    for dark, tag in cands:
        d = dark if corridor is None else dark & corridor
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(d)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if y + h < H - 3 or a < 8000 or w > 450:
                continue
            m = _hull_fill(lab == i)
            ys, xs = np.nonzero(m)
            c = np.stack([xs, ys], 1).astype(np.float32); c -= c.mean(0)
            ev = np.linalg.eigvalsh(np.cov(c.T))
            el = float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
            if el < 3.5 or not (350 < xs[ys > H - 10].mean() < 1250):
                continue
            sc = float((m & prior).sum() / (m | prior).sum()) if prior is not None else min(1.0, m.sum() / 40000.0)
            if best is None or sc > best[0]:
                best = (sc, m, tag)
    return (best[1], best[2]) if best else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--heuristic-only", action="store_true")
    a = ap.parse_args()
    CUR.mkdir(parents=True, exist_ok=True)
    pred = None if a.heuristic_only else build_predictor()
    ensure_jpgs()
    done = {}                       # frame -> accepted stick mask; neighbours seed each other
    for f in a.frames:
        img = cv2.imread(str(FRAMES / f"{f:05d}.png"))
        prior = done[min(done, key=lambda k: abs(k - f))] if done else None
        m, T = stick_heuristic(img, prior)
        if m is None:
            print(f"[stick] {f}: heuristic found nothing", flush=True); continue
        print(f"[stick] {f}: heuristic area {int(m.sum())} (T={T})", flush=True)
        out = m
        if pred is not None:
            d = make_chunk_dir(f"stick{f}", [f])
            sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
            pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": "person"})
            pts, lab = seed_points(m, n_pos=6, n_neg=6)
            r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0,
                                     "points": pts, "point_labels": lab, "obj_id": OID["stick"]})
            o = r["outputs"]
            sm = None
            for oid, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
                if int(oid) == OID["stick"]:
                    sm = np.asarray(mm) > 0
            pred.handle_request({"type": "close_session", "session_id": sid})
            if sm is not None:
                iou = float((sm & m).sum() / max(1, (sm | m).sum()))
                print(f"[stick] {f}: SAM area {int(sm.sum())}  IoU vs heuristic {iou:.2f}", flush=True)
                out = sm if iou > 0.5 else m
        cv2.imwrite(str(CUR / f"{f:05d}_stick.png"), out.astype(np.uint8) * 255)
        done[f] = out


if __name__ == "__main__":
    main()
