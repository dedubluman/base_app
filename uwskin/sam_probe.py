#!/usr/bin/env python3
"""Probe which SAM 3.1 text prompts find the person and each piece of gear."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.sam_util import *  # noqa

FRAMES_TO_TEST = [210, 172, 73]
PROMPTS = ["person", "diver", "snorkel", "flipper", "swim fin", "selfie stick", "pole", "diving mask",
           "swim goggles", "shorts", "swim trunks", "hair", "watch", "arm", "face"]

t0 = time.time(); n = write_sam_frames(); print(f"[probe] {n} sam jpgs in {time.time()-t0:.0f}s", flush=True)
t0 = time.time(); pred, on_gpu = build_predictor(); print(f"[probe] predictor ready in {time.time()-t0:.0f}s gpu={on_gpu}", flush=True)
out_dir = WORK / "probe"; out_dir.mkdir(exist_ok=True)
log = {}
for f in FRAMES_TO_TEST:
    sid = one_frame_session(pred, f)
    for p in PROMPTS:
        t0 = time.time()
        r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": p})
        o = r["outputs"]; dt = time.time() - t0
        masks = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
        probs = [float(x) for x in o.get("out_probs", [])]
        areas = [int(m.sum()) for m in masks]
        print(f"[probe] f{f} '{p}': {len(masks)} obj, probs {np.round(probs,2).tolist()}, areas {areas}, {dt:.1f}s", flush=True)
        log[f"{f}|{p}"] = {"probs": probs, "areas": areas, "sec": round(dt, 1)}
        for k, m in enumerate(masks):
            cv2.imwrite(str(out_dir / f"f{f}_{p.replace(' ','_')}_{k}.png"), m.astype(np.uint8) * 255)
    pred.handle_request({"type": "close_session", "session_id": sid})
(out_dir / "probe_log.json").write_text(json.dumps(log, indent=1))
print("[probe] DONE", flush=True)
