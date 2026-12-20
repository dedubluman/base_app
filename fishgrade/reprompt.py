"""Re-prompt SAM 3.1 on frames that fail the numeric QC.

For a failing frame f the nearest *good* frames before/after give: the fish interior (positive
points along the body axis), nearby rock/sand (negative points sampled in a ring around the
fish), and a box (union bbox of the neighbours, grown with the temporal gap). The points + box
are given to SAM's interactive head on frame f alone (one-frame session -> one backbone pass).
Several prompt recipes are tried until one produces a mask that agrees with the neighbours.
"""
from __future__ import annotations

import shutil

import cv2
import numpy as np

from fishgrade.common import *  # noqa

SW, SH = 1008, 882


def _ell(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _body_points(R: np.ndarray, k: int = 3):
    """k points along the major axis of R, each snapped to the deepest interior pixel nearby."""
    ys, xs = np.nonzero(R)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0]
    t = (pts - c) @ ax
    dt = cv2.distanceTransform(R.astype(np.uint8), cv2.DIST_L2, 3)
    out = []
    for q in np.linspace(0.25, 0.75, k):
        tq = np.quantile(t, q)
        sel = np.abs(t - tq) < max(3.0, 0.08 * (t.max() - t.min()))
        idx = np.nonzero(sel)[0]
        best = idx[np.argmax(dt[ys[idx], xs[idx]])]
        out.append((float(xs[best]), float(ys[best])))
    return out


def _neg_points(U: np.ndarray, rgb_small: np.ndarray, n: int = 4, r0: int = 12, r1: int = 45):
    """Points in a ring just outside the fish (rock / sand / water) that are NOT fish-like in colour."""
    ring = (cv2.dilate(U.astype(np.uint8), _ell(r1)) > 0) & (cv2.dilate(U.astype(np.uint8), _ell(r0)) == 0)
    ys, xs = np.nonzero(ring)
    if len(xs) == 0:
        return []
    lab = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2LAB).astype(np.float32)
    fish = lab[U].mean(0)
    far = np.linalg.norm(lab[ys, xs] - fish, axis=1) > 18
    ys, xs = ys[far], xs[far]
    if len(xs) == 0:
        return []
    rng = np.random.default_rng(7)
    pts, idx = [], rng.permutation(len(xs))
    for j in idx:
        p = (float(xs[j]), float(ys[j]))
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 28 for q in pts):
            pts.append(p)
        if len(pts) >= n:
            break
    return pts


def neighbour_info(f, clean, good):
    """Nearest good frames on each side -> (reference interior R, union U, gap)."""
    before = [k for k in range(f - 1, max(-1, f - 7), -1) if k in good and k in clean]
    after = [k for k in range(f + 1, min(N, f + 7)) if k in good and k in clean]
    nb = ([before[0]] if before else []) + ([after[0]] if after else [])
    if not nb:
        return None
    ms = [clean[k] for k in nb]
    U = np.logical_or.reduce(ms)
    R = np.logical_and.reduce(ms) if len(ms) > 1 else cv2.erode(ms[0].astype(np.uint8), _ell(2)) > 0
    if R.sum() < 40:                      # fast motion: neighbours barely overlap -> use the larger one eroded
        R = cv2.erode(max(ms, key=lambda m: m.sum()).astype(np.uint8), _ell(2)) > 0
    gap = max(abs(f - k) for k in nb)
    return R, U, gap


def recipes(R, U, gap, rgb_small):
    """Prompt recipes in the order they are tried. Each: (points[x,y], labels)."""
    ys, xs = np.nonzero(U)
    g = 3 + 2 * gap
    x0, x1 = max(0, xs.min() - g), min(SW - 1, xs.max() + g)
    y0, y1 = max(0, ys.min() - g), min(SH - 1, ys.max() + g)
    pos = _body_points(R, 3)
    neg = _neg_points(U, rgb_small, 4)
    box = [(x0, y0), (x1, y1)]
    A = pos + neg + box
    LA = [1] * len(pos) + [0] * len(neg) + [2, 3]
    B = pos + box
    LB = [1] * len(pos) + [2, 3]
    C = pos[1:2] + neg[:2]
    LC = [1] + [0] * len(neg[:2])
    return [(A, LA), (B, LB), (pos + neg, [1] * len(pos) + [0] * len(neg)), (C, LC)]


def blob_point(f, state):
    """Low-res (x, y) of the deepest pixel of the largest fish-coloured blob that touches the mask of frame f, or None."""
    from fishgrade import qc
    from fishgrade import s3b_process as P
    x0, y0, x1, y1 = state[str(f)]["roi"]
    img = load_frame_f32(f, (x0, y0, x1, y1))
    a = cv2.imread(str(P.ALPHA / f"{f:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1].astype(np.float32) / 255.0
    _, big, _, blob = qc.under_coverage(img, a, return_blob=True)
    if big < 25:
        return None
    blob = (cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_OPEN, _ell(1)) > 0)
    if not blob.any():
        return None
    dt = cv2.distanceTransform(blob.astype(np.uint8), cv2.DIST_L2, 3)
    yy, xx = np.unravel_index(np.argmax(dt), dt.shape)
    S = W / SW
    return float((xx + x0) / S), float((yy + y0) / S)


class FrameSession:
    """One-frame SAM session for frame f. The first add_prompt of a session computes the backbone features and
    returns no output (observed with SAM 3.1 point prompts), so it is repeated once; every further prompt on the
    same session costs <1 s, so several recipes can be tried per frame."""

    def __init__(self, pred, f):
        import torch
        self.torch = torch
        self.pred = pred
        cdir = SAM_DIR / "chunk_one"
        shutil.rmtree(cdir, ignore_errors=True)
        cdir.mkdir(parents=True)
        (cdir / "00000.jpg").symlink_to(SAM_DIR / "frames" / f"{f:05d}.jpg")
        self.sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
        self.primed = False

    def _call(self, points, labels):
        t = self.torch
        pts = t.tensor([[x / SW, y / SH] for x, y in points], dtype=t.float32)
        r = self.pred.handle_request({"type": "add_prompt", "session_id": self.sid, "frame_index": 0, "points": pts,
                                      "point_labels": t.tensor(labels, dtype=t.int32), "obj_id": 1, "rel_coordinates": True})
        o = r["outputs"]
        if o is None or len(np.asarray(o["out_obj_ids"])) == 0:
            return None
        ids = np.asarray(o["out_obj_ids"]).astype(int)
        ms = np.asarray(o["out_binary_masks"]) > 0
        for k, m in zip(ids, ms):
            if int(k) == 1:
                return m
        return ms[0]

    def mask(self, points, labels):
        if not self.primed:
            self._call(points, labels)
            self.primed = True
        return self._call(points, labels)

    def close(self):
        self.pred.handle_request({"type": "close_session", "session_id": self.sid})
