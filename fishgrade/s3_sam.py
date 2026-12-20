#!/usr/bin/env python3
"""Stage 3a: SAM 3.1 (CPU, fp32) text-prompt "fish" on the 1008-px stabilized frames.

* The clip is processed in overlapping chunks (SAM keeps per-frame features in RAM).
* In every chunk the text prompt is tried on a couple of candidate frames; the most
  confident / largest / most central detection becomes the anchor and the prompt is
  propagated FORWARD AND BACKWARD from it.
* Exactly ONE object id is kept per chunk (the main fish); chunks are linked into a
  single track by mask IoU on the overlap frames. Other fish are ignored.

Output: work/sam/raw/f{frame:04d}.png   binary main-fish mask at 1008x882
        work/sam/raw_meta.json          per-frame chunk / obj id / prob / area / anchor
Resumable: finished chunks are skipped.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time

import cv2
import numpy as np

from fishgrade.common import *  # noqa

RAW = SAM_DIR / "raw"
META = SAM_DIR / "raw_meta.json"
SW, SH = 1008, 882


def chunk_plan(n=N, size=26, overlap=4):
    k = int(np.ceil((n - overlap) / (size - overlap)))
    size = int(np.ceil((n + overlap * (k - 1)) / k))
    out, s = [], 0
    for _ in range(k):
        e = min(n, s + size)
        out.append((s, e))
        s = e - overlap
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def centrality(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return 0.0
    cx, cy = xs.mean() / m.shape[1], ys.mean() / m.shape[0]
    return 1.0 - min(1.0, float(np.hypot(cx - 0.5, cy - 0.5)) / 0.7071)


def parse(outputs):
    ids = np.asarray(outputs["out_obj_ids"]).astype(int)
    masks = np.asarray(outputs["out_binary_masks"]) > 0
    probs = np.asarray(outputs.get("out_probs", np.zeros(len(ids))), dtype=float)
    return ids, masks, probs


def obj_score(m, p):
    return float(p) * (m.sum() / m.size) ** 0.5 * (0.5 + 0.5 * centrality(m))


def session_for(pred, cs, ce, tag):
    cdir = SAM_DIR / f"chunk_{tag}"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True)
    for i in range(cs, ce):
        (cdir / f"{i - cs:05d}.jpg").symlink_to(SAM_DIR / "frames" / f"{i:05d}.jpg")
    return pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="fish")
    ap.add_argument("--size", type=int, default=26)
    ap.add_argument("--overlap", type=int, default=4)
    a = ap.parse_args()

    from fishgrade import sam_cpu
    import psutil

    RAW.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META.read_text()) if META.exists() else {"chunks": {}, "frames": {}}
    plan = chunk_plan(N, a.size, a.overlap)
    print("[sam] chunk plan", plan, flush=True)
    t0 = time.time()
    pred = sam_cpu.build_predictor("fp32")
    print(f"[sam] model (fp32, cpu) loaded in {time.time() - t0:.0f}s", flush=True)

    acc: dict[int, np.ndarray] = {}      # accepted main masks (final, per frame)
    acc_dist: dict[int, int] = {}         # distance to the anchor of the chunk that produced it
    for f, fm in meta["frames"].items():
        acc[int(f)] = cv2.imread(str(RAW / f"f{int(f):04d}.png"), 0) > 127
        acc_dist[int(f)] = fm["dist"]

    for ci, (cs, ce) in enumerate(plan):
        if str(ci) in meta["chunks"]:
            continue
        t0 = time.time()
        L = ce - cs
        sid = session_for(pred, cs, ce, "main")
        # --- anchor: most confident detection among a few candidate frames
        cands = sorted({L // 2, max(0, L // 2 - 6)}, key=lambda c: abs(c - L // 2))
        best = None
        for c in cands:
            r = pred.handle_request({"type": "add_prompt", "session_id": sid,
                                     "frame_index": int(c), "text": a.prompt})
            ids, ms, ps = parse(r["outputs"])
            sc = [obj_score(m, p) for m, p in zip(ms, ps)]
            top = max(sc) if sc else 0.0
            print(f"[sam]   chunk {ci} candidate f{cs + c}: {len(ids)} obj, best score {top:.3f}", flush=True)
            if best is None or top > best[1]:
                best = (c, top)
        anchor = best[0]
        if anchor != cands[-1]:  # state belongs to the last candidate; re-prompt the best one
            pred.handle_request({"type": "add_prompt", "session_id": sid,
                                 "frame_index": int(anchor), "text": a.prompt})
        per_obj: dict[int, dict[int, np.ndarray]] = {}
        probs: dict[int, dict[int, float]] = {}
        for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                                "propagation_direction": "both",
                                                "start_frame_index": int(anchor)}):
            fi = int(resp["frame_index"])
            ids, ms, ps = parse(resp["outputs"])
            for oid, m, p in zip(ids, ms, ps):
                if m.any():
                    per_obj.setdefault(int(oid), {})[fi] = m
                    probs.setdefault(int(oid), {})[fi] = float(p)
        pred.handle_request({"type": "close_session", "session_id": sid})

        # --- pick the ONE main-fish id of this chunk
        overlap_fr = [cs + i for i in range(L) if (cs + i) in acc]

        def score(oid):
            fr = per_obj[oid]
            if overlap_fr:
                s = np.mean([iou(fr[f - cs], acc[f]) if (f - cs) in fr else 0.0 for f in overlap_fr])
                if s > 0.3:
                    return 10 + s
            return sum(m.sum() / m.size * (0.5 + 0.5 * centrality(m)) for m in fr.values())

        chosen = max(per_obj, key=score) if per_obj else None
        summary = {oid: (len(fr), int(np.median([m.sum() for m in fr.values()]))) for oid, fr in per_obj.items()}
        for i in range(L):
            f = cs + i
            m = per_obj.get(chosen, {}).get(i) if chosen is not None else None
            if m is None:
                continue
            d = abs(i - anchor)
            if f in acc and acc_dist[f] <= d:
                continue                                   # keep the mask closer to its anchor
            acc[f], acc_dist[f] = m, d
            cv2.imwrite(str(RAW / f"f{f:04d}.png"), m.astype(np.uint8) * 255)
            meta["frames"][str(f)] = {"chunk": ci, "obj": int(chosen), "prob": probs[chosen][i],
                                      "area": int(m.sum()), "dist": d, "anchor": cs + anchor,
                                      "n_objs": len(per_obj)}
        meta["chunks"][str(ci)] = {"range": [cs, ce], "anchor": cs + anchor, "chosen": None if chosen is None else int(chosen),
                                   "objects(frames,median_area)": {str(k): v for k, v in summary.items()}}
        META.write_text(json.dumps(meta, indent=1))
        print(f"[sam] chunk {ci + 1}/{len(plan)} frames {cs}-{ce - 1} anchor f{cs + anchor} objects {summary} -> "
              f"main {chosen}  {time.time() - t0:.0f}s  rss {psutil.Process().memory_info().rss / 2**30:.1f} GB", flush=True)
        del per_obj, probs
        gc.collect()
    have = sorted(int(f) for f in meta["frames"])
    print(f"[sam] pass 1 done: {len(have)}/{N} frames have a mask; missing: {sorted(set(range(N)) - set(have))}", flush=True)


if __name__ == "__main__":
    main()
