#!/usr/bin/env python3
"""SAM 3.1 tracker passes between anchor frames, in both directions.

For each consecutive anchor pair (a, b): a forward session seeded at `a` and a
backward session seeded at `b` (all objects together through SAM 3.1's multiplex
tracker head). The forward/backward results of an interval are stored separately
so seg_fuse.py can validate them against each other and against optical flow.

Seeds are the curated anchor masks (uwc/seg_curate.py) converted to positive/negative
point prompts; the anchor frame itself keeps the curated mask unchanged.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *

TRK = WORK / "trk"
CUR = WORK / "curated"          # curated anchor masks: CUR/{frame:05d}_{obj}.png
OBJS = ["person", "hair", "snorkel", "shorts", "watch", "mask", "stick"]
OID = {n: 101 + i for i, n in enumerate(OBJS)}


def seed_points(m, n_pos=4, n_neg=5):
    """Positive clicks deep inside the object spread along its main axis; negative clicks
    in a thin ring just outside it. Normalised xy."""
    h, w = m.shape
    m8 = m.astype(np.uint8)
    dist = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
    r_in = float(dist.max())
    ys, xs = np.nonzero(dist >= max(1.5, 0.5 * r_in))
    if len(ys) == 0:
        ys, xs = np.nonzero(m8)
    c = np.stack([xs, ys], 1).astype(np.float32)
    mu = c.mean(0)
    _, _, vt = np.linalg.svd(c - mu, full_matrices=False)
    proj = (c - mu) @ vt[0]
    order = np.argsort(proj)
    pts, lab = [], []
    npos = n_pos if len(c) > 20 else 1
    for k in np.linspace(0, len(order) - 1, npos).astype(int):
        x, y = c[order[k]]
        pts.append([x / w, y / h]); lab.append(1)
    outer = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)
    r0 = max(5.0, 1.1 * r_in)
    ring = (outer > r0) & (outer < r0 + 10)
    ys, xs = np.nonzero(ring)
    if len(ys):
        ang = np.arctan2(ys - ys.mean(), xs - xs.mean())
        for a in np.linspace(-np.pi, np.pi, n_neg, endpoint=False):
            k = np.argmin(np.abs(np.angle(np.exp(1j * (ang - a)))))
            pts.append([xs[k] / w, ys[k] / h]); lab.append(0)
    return pts, lab


def load_cur(f):
    out = {}
    for n in OBJS:
        p = CUR / f"{f:05d}_{n}.png"
        if p.exists():
            m = cv2.imread(str(p), 0) > 127
            if m.sum() >= 25:
                out[n] = m
    return out


def track_one(pred, frames, seed_local, seeds, direction):
    import torch
    d = make_chunk_dir(f"trk_{frames[0]}_{frames[-1]}_{direction}", frames)
    sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
    # text prompt on the seed frame makes the wrapper process/keep that frame
    pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local, "text": "person"})
    for n, m in seeds.items():
        pts, lab = seed_points(m)
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": seed_local,
                             "points": pts, "point_labels": lab, "obj_id": OID[n]})
    got = {n: {} for n in seeds}
    for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                            "propagation_direction": direction,
                                            "start_frame_index": seed_local}):
        fi = frames[int(resp["frame_index"])]
        o = resp["outputs"]
        for oid, mm in zip(o["out_obj_ids"], o["out_binary_masks"]):
            for n in seeds:
                if int(oid) == OID[n]:
                    got[n][fi] = np.asarray(mm) > 0
    pred.handle_request({"type": "close_session", "session_id": sid})
    return got


def save_track(path, got, frames, shape):
    arr = {}
    for n, fr in got.items():
        stack = np.zeros((len(frames), *shape), bool)
        for i, f in enumerate(frames):
            if f in fr:
                stack[i] = fr[f]
        arr[n] = np.packbits(stack.reshape(len(frames), -1), axis=1)
    np.savez_compressed(path, frames=np.array(frames), shape=np.array(shape), **arr)


def load_track(path):
    z = np.load(path)
    frames = list(z["frames"]); h, w = [int(v) for v in z["shape"]]
    out = {}
    for n in OBJS:
        if n in z.files:
            out[n] = np.unpackbits(z[n], axis=1, count=h * w).reshape(len(frames), h, w).astype(bool)
    return frames, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", type=int, nargs="+", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stride", type=int, default=1, help="track every n-th frame; the rest is flow-interpolated by seg_fuse")
    ap.add_argument("--stride1", nargs="*", default=[], help="intervals lo-hi tracked at every frame (fast motion)")
    ap.add_argument("--phase", default="FB", help="F, B or FB")
    ap.add_argument("--only", nargs="*", default=[], help="restrict phase B to intervals lo-hi")
    ap.add_argument("--nocarry", nargs="*", default=[], help="intervals lo-hi across which masks are never carried")
    a = ap.parse_args()
    ensure_jpgs()
    TRK.mkdir(parents=True, exist_ok=True)
    pred = build_predictor(tracker_mode=True)
    anchors = sorted(a.anchors)
    pairs = list(zip(anchors[:-1], anchors[1:]))

    def run(lo, hi, direction):
        st = 1 if f"{lo}-{hi}" in a.stride1 else a.stride
        frames = list(range(lo, hi + 1, st))
        if frames[-1] != hi:
            frames.append(hi)
        dst = TRK / f"{lo:05d}_{hi:05d}_{direction[0]}.npz"
        seed_f = lo if direction == "forward" else hi
        seeds = load_cur(seed_f)
        if dst.exists() and not a.force:
            _, old = load_track(dst)
            if set(old) >= set(seeds):          # nothing new to seed since the last sweep
                return False
        if not seeds:
            return False
        t = time.time()
        got = track_one(pred, frames, frames.index(seed_f), seeds, direction)
        h, w = next(iter(next(iter(got.values())).values())).shape
        save_track(dst, got, frames, (h, w))
        print(f"[track] {lo}-{hi} {direction}: {len(frames)} frames, objs {list(seeds)}, {time.time() - t:.0f}s", flush=True)
        # objects SAM text detection missed at the far anchor are carried over from this pass
        far = hi if direction == "forward" else lo
        if f"{lo}-{hi}" in a.nocarry:
            return True
        _, T = load_track(dst)
        k = -1 if direction == "forward" else 0
        for n, st in T.items():
            pth = CUR / f"{far:05d}_{n}.png"
            if not pth.exists() and st[k].sum() >= 25:
                cv2.imwrite(str(pth), st[k].astype(np.uint8) * 255)
                (CUR / f"{far:05d}_{n}.carried").touch()
                print(f"[track] anchor {far}: {n} carried ({int(st[k].sum())} px)", flush=True)
        return True

    # phase F: left -> right, objects missing at `hi` are carried forward; phase B: right -> left, objects
    # missing at `lo` are carried backward. Run order guarantees every object is seeded without re-running.
    if "F" in a.phase:
        for lo, hi in pairs:
            run(lo, hi, "forward")
        print("[track] forward phase done", flush=True)
    if "B" in a.phase:
        for lo, hi in reversed(pairs):
            if a.only and f"{lo}-{hi}" not in a.only:
                continue
            run(lo, hi, "backward")
        print("[track] backward phase done", flush=True)
    print("TRACK_DONE", flush=True)


if __name__ == "__main__":
    main()
