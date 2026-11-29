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
    a = ap.parse_args()
    ensure_jpgs()
    TRK.mkdir(parents=True, exist_ok=True)
    pred = build_predictor()
    anchors = sorted(a.anchors)
    for lo, hi in zip(anchors[:-1], anchors[1:]):
        frames = list(range(lo, hi + 1))
        fdst = TRK / f"{lo:05d}_{hi:05d}_f.npz"
        if not fdst.exists() or a.force:
            seeds = load_cur(lo)
            if not seeds:
                print(f"[track] no curated masks at anchor {lo}", flush=True); continue
            t = time.time()
            got = track_one(pred, frames, 0, seeds, "forward")
            h, w = next(iter(next(iter(got.values())).values())).shape
            save_track(fdst, got, frames, (h, w))
            print(f"[track] {lo}-{hi} forward: {len(frames)} frames, objs {list(seeds)}, {time.time() - t:.0f}s", flush=True)
        # objects SAM text detection missed at `hi` are carried over from the forward pass
        _, F = load_track(fdst)
        for n, st in F.items():
            p = CUR / f"{hi:05d}_{n}.png"
            if not p.exists() and st[-1].sum() >= 25:
                cv2.imwrite(str(p), st[-1].astype(np.uint8) * 255)
                (CUR / f"{hi:05d}_{n}.carried").touch()
                print(f"[track] anchor {hi}: {n} carried from forward pass ({int(st[-1].sum())} px)", flush=True)
        bdst = TRK / f"{lo:05d}_{hi:05d}_b.npz"
        if not bdst.exists() or a.force:
            seeds = load_cur(hi)
            t = time.time()
            got = track_one(pred, frames, len(frames) - 1, seeds, "backward")
            h, w = next(iter(next(iter(got.values())).values())).shape
            save_track(bdst, got, frames, (h, w))
            print(f"[track] {lo}-{hi} backward: {len(frames)} frames, objs {list(seeds)}, {time.time() - t:.0f}s", flush=True)
    print("TRACK_DONE", flush=True)


if __name__ == "__main__":
    main()
