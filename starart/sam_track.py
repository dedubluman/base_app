"""SAM 3.1 tracking for the starfish + artifact clip (tracker-only, chunk-chained).

Why chained chunks: SAM keeps ~100 MB of features per frame, so a clip cannot
be one session on a 15 GB CPU box. Each chunk is seeded on the frame closest
to the previous chunk (or the original seed), propagated away from the seed,
and chunks overlap so the seam frames are tracked a short distance from a seed.

Seeds (frame 298 starfish via text prompt, frame 200 artifact via clicks) are
cached in masks/<stem>__sa/seeds/.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent


def prompts_from_mask(m: np.ndarray, n_pos=6, n_neg=6):
    """Positive clicks deep inside / spread along the object, negatives on a
    ring just outside it; ring distance scales with object size."""
    h, w = m.shape
    m8 = m.astype(np.uint8)
    sc = float(np.sqrt(max(m8.sum(), 1)))
    dist = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(dist >= max(1.5, 0.45 * dist.max()))
    if len(ys) == 0:
        ys, xs = np.nonzero(m8)
    pts, labels = [], []
    c = np.stack([xs, ys], 1).astype(np.float32)
    mu = c.mean(0)
    _, _, vt = np.linalg.svd(c - mu, full_matrices=False)
    order = np.argsort((c - mu) @ vt[0])
    for k in np.linspace(0, len(order) - 1, n_pos).astype(int):
        x, y = c[order[k]]
        pts.append([x / w, y / h]); labels.append(1)
    outer = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)
    lo, hi = 0.10 * sc, 0.18 * sc
    ys, xs = np.nonzero((outer > lo) & (outer < hi))
    if len(ys):
        ang = np.arctan2(ys - ys.mean(), xs - xs.mean())
        for a in np.linspace(-np.pi, np.pi, n_neg, endpoint=False):
            k = np.argmin(np.abs(np.angle(np.exp(1j * (ang - a)))))
            pts.append([xs[k] / w, ys[k] / h]); labels.append(0)
    return pts, labels


def kmeans_prompts(m: np.ndarray, kp=24, kn=14):
    """Positives = k-means centres of the (eroded) mask, so EVERY part of the object (lobes, thin
    appendages) carries a click; negatives = k-means centres of a ring just outside it.
    A 6-click seed lost the dome lobe and the side cylinder at chunk seams (see README)."""
    h, w = m.shape
    m8 = m.astype(np.uint8)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    ys, xs = np.nonzero(cv2.erode(m8, np.ones((5, 5), np.uint8)))
    if len(ys) < kp:
        ys, xs = np.nonzero(m8)
    c = np.stack([xs, ys], 1).astype(np.float32)
    _, _, cen = cv2.kmeans(c, min(kp, len(c)), None, crit, 3, cv2.KMEANS_PP_CENTERS)
    pts = [[x / w, y / h] for x, y in cen]; lab = [1] * len(pts)
    sc = float(np.sqrt(max(m8.sum(), 1)))
    outer = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)
    ys, xs = np.nonzero((outer > 0.07 * sc) & (outer < 0.12 * sc))
    if len(ys) >= kn:
        c = np.stack([xs, ys], 1).astype(np.float32)
        _, _, cn = cv2.kmeans(c, kn, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        pts += [[x / w, y / h] for x, y in cn]; lab += [0] * kn
    return pts, lab


def patch_tracker_only(pred):
    """Tracker-only propagation: frames without a cached detector pass would
    otherwise return {} (see diver_masks_bwd.py)."""
    def _build(inference_state, frame_idx, refined_obj_id_to_mask=None):
        out = dict(inference_state["cached_frame_outputs"].get(frame_idx, {}))
        out.update(refined_obj_id_to_mask or {})
        return out
    pred.model._build_sam2_output = _build


def _session(pred, frames_dir, cache, tag, a, b):
    cdir = cache / f"sam_chunk_{tag}"
    shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir(parents=True)
    for i in range(a, b):
        (cdir / f"{i - a:05d}.jpg").symlink_to(frames_dir / f"{i:05d}.jpg")
    return pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]


def track_chunk(pred, frames_dir, cache, tag, a, b, seed, text, direction, points=None,
                labels=None, shape=(1920, 1080), obj_id=1):
    """Track one object through frames [a,b) from `seed` (absolute index)."""
    import torch
    h, w = shape
    sid = _session(pred, frames_dir, cache, tag, a, b)
    pred.handle_request({"type": "add_prompt", "session_id": sid,
                         "frame_index": seed - a, "text": text})
    pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed - a,
                         "points": torch.tensor(points, dtype=torch.float32),
                         "point_labels": torch.tensor(labels, dtype=torch.int32),
                         "obj_id": obj_id})
    got, probs = {}, {}
    for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                            "propagation_direction": direction,
                                            "start_frame_index": seed - a}):
        fi = a + int(resp["frame_index"])
        o = resp["outputs"]
        m = np.zeros((h, w), bool)
        pr = list(o.get("out_probs", [])) or [None] * len(o["out_obj_ids"])
        for oid, mm, p in zip(o["out_obj_ids"], o["out_binary_masks"], pr):
            if int(oid) == obj_id:
                m = np.asarray(mm) > 0
                probs[fi] = None if p is None else float(p)
        got[fi] = m
    pred.handle_request({"type": "close_session", "session_id": sid})
    return got, probs


def chain(pred, frames_dir, cache, out_dir, name, text, seed_frame, seed_mask, direction,
          lo, hi, chunk=40, overlap=6, seed_points=None, log=print, prompt_fn=None):
    """Chain chunks from seed_frame away to lo (backward) or hi-1 (forward).
    Writes out_dir/<frame>.png; returns {frame: mask}. Seam frames keep the
    mask tracked closest to its seed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[int, np.ndarray] = {seed_frame: seed_mask}
    cv2.imwrite(str(out_dir / f"{seed_frame:05d}.png"), seed_mask.astype(np.uint8) * 255)
    cur, first = seed_frame, True
    while True:
        if direction == "backward":
            if cur <= lo: break
            a, b = max(lo, cur - chunk + 1), cur + 1
        else:
            if cur >= hi - 1: break
            a, b = cur, min(hi, cur + chunk)
        t0 = time.time()
        if first and seed_points is not None:
            pts, lab = seed_points
        else:
            pts, lab = (prompt_fn or prompts_from_mask)(res[cur])
        got, _ = track_chunk(pred, frames_dir, cache, f"{name}", a, b, cur, text, direction, pts, lab)
        for fi, m in got.items():
            if fi == cur:
                continue
            if fi not in res:
                res[fi] = m
                cv2.imwrite(str(out_dir / f"{fi:05d}.png"), m.astype(np.uint8) * 255)
        areas = [int(got[f].sum()) for f in sorted(got)]
        log(f"[{name}] {direction} chunk {a}-{b - 1} seed {cur}: area {areas[0]}..{areas[-1]} "
            f"min {min(areas)} {time.time() - t0:.0f}s")
        first = False
        # next seed: the frame `overlap` back from the chunk's far end
        nxt = (a + overlap - 1) if direction == "backward" else (b - overlap)
        nxt = max(lo, nxt) if direction == "backward" else min(hi - 1, nxt)
        if (direction == "backward" and a == lo) or (direction == "forward" and b == hi):
            break
        # re-seed on a frame already tracked (inside the overlap)
        if nxt not in res or not res[nxt].any():
            log(f"[{name}] LOST object at frame {nxt}; stopping chain"); break
        cur = nxt
    return res
