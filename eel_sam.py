#!/usr/bin/env python3
"""SAM 3.1 masks for a moray eel in a vertical clip (CPU port, chunked, resumable).

Stages (one model load):
  1. reference still   -> .cache/eel/ref_mask.png
  2. video tracking    -> .cache/eel/masks_raw/<frame:05d>.png   (0/255, source res)
       text prompt "moray eel", overlapping chunks, one checkpoint per chunk
  3. QC + re-prompt    frames whose mask is empty while the eel is in frame, or whose
       area jumps by more than 40% from the previous frame, are re-prompted with SAM
       on that frame and re-propagated from it.
Output: .cache/eel/masks_raw/meta.json (areas, probs, re-prompted frames)

    .cache/eel/venv/bin/python eel_sam.py [--chunk 50 --overlap 4]
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from shades.config import Masking  # noqa: E402
from shades.masking import _build_predictor, _chunks, _iou, _PeakRSS  # noqa: E402

WORK = REPO / ".cache" / "eel"
FRAMES = WORK / "frames_full"
RAW = WORK / "masks_raw"
PROMPT = "moray eel"
JUMP = 0.40          # max allowed consecutive-frame area change
BORDER = 6           # px: a mask touching the frame edge may legitimately leave the frame


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_session(pred, paths: list[Path], frame_index: int = 0, points=None, direction="both"):
    """Text-prompt SAM on paths[frame_index] and propagate. Returns {obj: {local_frame: (mask, prob)}}."""
    import torch

    cdir = WORK / "sam_chunk"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir()
    for i, p in enumerate(paths):
        (cdir / f"{i:05d}.jpg").symlink_to(p)
    sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
    first = pred.handle_request({"type": "add_prompt", "session_id": sid,
                                 "frame_index": frame_index, "text": PROMPT})
    if points:  # (x_rel, y_rel, label) corrective points on the prompted frame
        for k, (x, y, lab) in enumerate(points):
            pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": frame_index,
                                 "points": torch.tensor([[x, y]], dtype=torch.float32),
                                 "point_labels": torch.tensor([lab], dtype=torch.int32),
                                 "obj_id": 1000 + k})
    out: dict[int, dict[int, tuple]] = {}

    def take(fi, o):
        pr = list(o.get("out_probs", [])) or [None] * len(o["out_obj_ids"])
        for oid, m, p in zip(o["out_obj_ids"], o["out_binary_masks"], pr):
            m = np.asarray(m) > 0
            if m.any():
                out.setdefault(int(oid), {})[fi] = (m, None if p is None else float(p))

    take(int(first["frame_index"]), first["outputs"])   # the prompted frame itself (1-frame sessions)
    for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                            "propagation_direction": direction,
                                            "start_frame_index": frame_index}):
        take(int(resp["frame_index"]), resp["outputs"])
    pred.handle_request({"type": "close_session", "session_id": sid})
    del first
    gc.collect()
    return out


def pick(objs, ref_masks: dict[int, np.ndarray]):
    """Choose the object that continues `ref_masks` (frame -> mask) best; else the biggest/most confident."""
    if not objs:
        return None

    def score(o):
        fr = objs[o]
        shared = [f for f in fr if f in ref_masks]
        if shared:
            return float(np.mean([_iou(fr[f][0], ref_masks[f]) for f in shared]))
        return sum((p or 0.5) * m.sum() for m, p in fr.values())
    return max(objs, key=score)


def read_mask(i):
    m = cv2.imread(str(RAW / f"{i:05d}.png"), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 127


def area_series(n):
    a = np.zeros(n, np.int64)
    border = np.zeros(n, bool)
    for i in range(n):
        m = read_mask(i)
        if m is not None and m.any():
            a[i] = m.sum()
            ys, xs = np.where(m)
            h, w = m.shape
            border[i] = xs.min() <= BORDER or ys.min() <= BORDER or xs.max() >= w - 1 - BORDER or ys.max() >= h - 1 - BORDER
    return a, border


def find_anomalies(a, border):
    """Frames that need a re-prompt: empty-but-visible, or area jump > JUMP vs previous frame."""
    bad = []
    n = len(a)
    for t in range(n):
        prev_ok = t > 0 and a[t - 1] > 0 and not border[t - 1]
        next_ok = t < n - 1 and a[t + 1] > 0 and not border[t + 1]
        if a[t] == 0:
            if (prev_ok or next_ok):
                bad.append((t, "empty while eel in frame"))
        elif t > 0 and a[t - 1] > 0 and not border[t] and not border[t - 1]:
            if abs(int(a[t]) - int(a[t - 1])) / a[t - 1] > JUMP:
                bad.append((t, f"area jump {a[t - 1]}->{a[t]}"))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--overlap", type=int, default=4)
    ap.add_argument("--window", type=int, default=30, help="frames re-propagated after a re-prompt")
    ap.add_argument("--max-rounds", type=int, default=6)
    a = ap.parse_args()

    paths = sorted(FRAMES.glob("*.jpg"))
    n = len(paths)
    h, w = cv2.imread(str(paths[0])).shape[:2]
    RAW.mkdir(parents=True, exist_ok=True)

    cfg = Masking(max_num_objects=4, detector_batch=2)
    rss = _PeakRSS()
    t0 = time.time()
    pred, on_gpu = _build_predictor(cfg, REPO, REPO / ".cache")
    log(f"SAM 3.1 multiplex loaded on {'CUDA' if on_gpu else 'CPU'} in {time.time() - t0:.0f}s; "
        f"{n} frames {w}x{h}")

    # ---- 1. reference still -------------------------------------------------
    ref_png = WORK / "ref_mask.png"
    if not ref_png.exists():
        r = run_session(pred, [WORK / "reference.jpg"])
        oid = pick(r, {})
        if oid is None:
            log("ERROR: SAM found no moray eel in the reference still")
            return 2
        m, p = r[oid][0]
        cv2.imwrite(str(ref_png), m.astype(np.uint8) * 255)
        log(f"reference: obj {oid} prob {p:.3f} area {int(m.sum())}")

    # ---- 2. chunked tracking with checkpoints --------------------------------
    chunks = _chunks(n, a.chunk, a.overlap)
    prog_f = RAW / "progress.json"
    key = {"n": n, "chunks": [list(c) for c in chunks], "prompt": PROMPT}
    prog = {"key": key, "done": [], "frames": {}}
    if prog_f.exists() and json.loads(prog_f.read_text()).get("key") == key:
        prog = json.loads(prog_f.read_text())
        log(f"resuming: {len(prog['done'])}/{len(chunks)} chunks done")
    elif RAW.exists():
        for p in RAW.glob("*.png"):
            p.unlink()
    for ci, (cs, ce) in enumerate(chunks):
        if ci in prog["done"]:
            continue
        t0 = time.time()
        objs = run_session(pred, paths[cs:ce])
        have = {i: read_mask(i) for i in range(cs, ce) if (RAW / f"{i:05d}.png").exists()}
        have = {i - cs: m for i, m in have.items() if m is not None and m.any()}
        oid = pick(objs, have)
        seam_iou = None
        if oid is not None and have:
            sh = [f for f in objs[oid] if f in have]
            seam_iou = float(np.mean([_iou(objs[oid][f][0], have[f]) for f in sh])) if sh else None
        for li in range(ce - cs):
            i = cs + li
            m, p = objs.get(oid, {}).get(li, (None, None)) if oid is not None else (None, None)
            # later chunk wins on the overlap: its first frames are fresh detections
            cv2.imwrite(str(RAW / f"{i:05d}.png"),
                        (np.zeros((h, w), np.uint8) if m is None else m.astype(np.uint8) * 255))
            prog["frames"][str(i)] = {"chunk": ci, "obj": oid, "prob": p}
        prog["done"].append(ci)
        prog_f.write_text(json.dumps(prog))
        log(f"chunk {ci + 1}/{len(chunks)} frames {cs}-{ce - 1}: objs {sorted(objs)} -> {oid}, "
            f"seam IoU {seam_iou if seam_iou is None else round(seam_iou, 3)}, "
            f"{time.time() - t0:.0f}s ({(time.time() - t0) / (ce - cs):.1f}s/frame), peak RSS {rss.take():.1f} GB")
        del objs
        gc.collect()

    # ---- 3. QC + SAM re-prompt ---------------------------------------------
    reprompted: list[dict] = []
    for rnd in range(a.max_rounds):
        area, border = area_series(n)
        bad = find_anomalies(area, border)
        log(f"QC round {rnd}: {len(bad)} anomalous frames {[b[0] for b in bad][:20]}")
        if not bad:
            break
        t, why = bad[0]
        # prompt on the first anomalous frame, propagate forward through the window
        cs, ce = t, min(n, t + a.window)
        prevm = read_mask(t - 1) if t > 0 and area[t - 1] > 0 else None

        def choose(objs):
            """Object whose fresh mask on frame t best continues the last good frame."""
            cand = [o for o in objs if 0 in objs[o]]
            if not cand:
                return None
            if prevm is None:
                return max(cand, key=lambda o: objs[o][0][0].sum())
            return max(cand, key=lambda o: _iou(objs[o][0][0], prevm))

        objs = run_session(pred, paths[cs:ce], 0)
        oid = choose(objs)
        if oid is None and prevm is not None:
            # last resort: positive point at the centroid of the previous good mask
            ys, xs = np.where(prevm)
            objs = run_session(pred, paths[cs:ce], 0, points=[(xs.mean() / w, ys.mean() / h, 1)])
            oid = choose(objs)
        rec = {"frame": t, "reason": why, "window": [cs, ce - 1], "object": oid}
        if oid is not None:
            for li in range(ce - cs):
                m, _ = objs[oid].get(li, (None, None))
                cv2.imwrite(str(RAW / f"{cs + li:05d}.png"),
                            np.zeros((h, w), np.uint8) if m is None else m.astype(np.uint8) * 255)
        else:
            rec["note"] = "SAM re-prompt returned nothing; kept previous masks"
        reprompted.append(rec)
        log(f"re-prompted frame {t} ({why}): {rec}")
        del objs
        gc.collect()

    area, border = area_series(n)
    meta = {"num_frames": n, "width": w, "height": h, "prompt": PROMPT, "chunk": a.chunk,
            "overlap": a.overlap, "reprompted": reprompted,
            "remaining_anomalies": [list(b) for b in find_anomalies(area, border)],
            "frames": {str(i): {"area": int(area[i]), "touches_border": bool(border[i]),
                                **prog["frames"].get(str(i), {})} for i in range(n)}}
    (RAW / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"done. empty frames: {int((area == 0).sum())}, re-prompted: {[r['frame'] for r in reprompted]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
