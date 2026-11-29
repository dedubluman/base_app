#!/usr/bin/env python3
"""SAM 3.1 anchor detection: run the text-prompted detector on selected anchor frames.

For every anchor frame the full SAM 3.1 detector is run with one text prompt per
body part / gear item (each prompt = its own detector pass) and every returned
instance (mask + probability) is stored. Objects that SAM 3.1 cannot find from text
(dive mask, selfie stick) are seeded later from geometry + point prompts.

    python -m uwc.seg_anchors --frames 0 25 50 ...      (resumable)
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwc.samtool import *

# name -> text prompts tried in order until one returns an instance
PROMPTS = {"person": ["person"], "hair": ["hair"], "snorkel": ["snorkel"], "shorts": ["shorts"],
           "watch": ["wristwatch"],
           "mask": ["scuba mask", "diving mask", "goggles"], "stick": ["pole", "selfie stick", "monopod"]}
OUT = WORK / "anchors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--prompts", nargs="*", default=list(PROMPTS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ensure_jpgs()
    OUT.mkdir(parents=True, exist_ok=True)
    pred = build_predictor()
    for f in a.frames:
        d = make_chunk_dir(f"anchor{f}", [f])
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
        for name in a.prompts:
            dst = OUT / f"{f:05d}_{name}.npz"
            if dst.exists() and not a.force:
                continue
            t = time.time()
            for txt in PROMPTS[name]:
                r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0,
                                         "text": txt})
                o = r["outputs"]
                ms = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
                pr = [float(p) for p in o.get("out_probs", [])] or [0.0] * len(ms)
                if ms:
                    break
            np.savez_compressed(dst, masks=np.packbits(np.stack(ms).reshape(len(ms), -1), axis=1) if ms else np.zeros((0, 1), np.uint8),
                                shape=np.array(ms[0].shape if ms else (0, 0)), probs=np.array(pr))
            print(f"[anchor] frame {f:3d} {name:8s} -> {len(ms)} inst, areas {[int(m.sum()) for m in ms]}, "
                  f"probs {[round(p, 2) for p in pr]}  {time.time() - t:.0f}s", flush=True)
        pred.handle_request({"type": "close_session", "session_id": sid})
    print("ANCHORS_DONE", flush=True)


def load_anchor(f, name):
    p = OUT / f"{f:05d}_{name}.npz"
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
