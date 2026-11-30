#!/usr/bin/env python3
"""Does any text prompt segment the dive-mask lens in close-up frames?"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.sam_util import *  # noqa

FRAMES = [150, 164, 180]
PROMPTS = ["diving mask", "snorkel mask", "goggles", "scuba mask", "glasses", "mask"]
pred, _ = build_predictor(2)
out = WORK / "probe2"; out.mkdir(exist_ok=True)
for f in FRAMES:
    sid = one_frame_session(pred, f)
    for p in PROMPTS:
        t0 = time.time()
        r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": p})
        o = r["outputs"]; ms = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
        pr = [float(x) for x in o.get("out_probs", [])]
        print(f"[probe2] f{f} '{p}': {len(ms)} obj probs {np.round(pr,2).tolist()} areas {[int(m.sum()) for m in ms]} ({time.time()-t0:.0f}s)", flush=True)
        for k, m in enumerate(ms):
            cv2.imwrite(str(out / f"f{f}_{p.replace(' ','_')}_{k}.png"), m.astype(np.uint8) * 255)
    pred.handle_request({"type": "close_session", "session_id": sid})
print("[probe2] DONE", flush=True)
