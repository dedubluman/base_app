#!/usr/bin/env python3
"""Per-frame SAM 3.1 text detection (independent of any tracking) for one prompt.

Used as the reference segmentation of the diver ("person") on every second frame: it cannot drift,
so it validates the tracker and replaces it wherever the two disagree.

    python -m uwc.seg_detect --prompt person --frames 0 2 4 ... --out DIR   (resumable)
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *

DET = WORK / "det"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="person")
    ap.add_argument("--name", default="person")
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    a = ap.parse_args()
    ensure_jpgs()
    out = DET / a.name
    out.mkdir(parents=True, exist_ok=True)
    pred = build_predictor()
    t_all = time.time()
    for k, f in enumerate(a.frames):
        dst = out / f"{f:05d}.npz"
        if dst.exists():
            continue
        t = time.time()
        d = make_chunk_dir(f"det{f}", [f])
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
        r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": a.prompt})
        o = r["outputs"]
        ms = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
        pr = [float(p) for p in o.get("out_probs", [])] or [0.0] * len(ms)
        pred.handle_request({"type": "close_session", "session_id": sid})
        h, w = ms[0].shape if ms else (0, 0)
        np.savez_compressed(dst, masks=np.packbits(np.stack(ms).reshape(len(ms), -1), axis=1) if ms else np.zeros((0, 1), np.uint8),
                            shape=np.array([h, w]), probs=np.array(pr))
        print(f"[det] {f:3d} ({k + 1}/{len(a.frames)}): {len(ms)} inst, areas {[int(m.sum()) for m in ms]}, "
              f"probs {[round(p, 2) for p in pr]}  {time.time() - t:.0f}s  (total {time.time() - t_all:.0f}s)", flush=True)
    print("DETECT_DONE", flush=True)


def load_det(name, f):
    p = DET / name / f"{f:05d}.npz"
    if not p.exists():
        return [], []
    z = np.load(p)
    h, w = [int(v) for v in z["shape"]]
    if h == 0:
        return [], []
    ms = np.unpackbits(z["masks"], axis=1, count=h * w).reshape(-1, h, w).astype(bool)
    return list(ms), list(z["probs"])


if __name__ == "__main__":
    main()
