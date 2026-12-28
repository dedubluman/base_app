#!/usr/bin/env python3
"""SAM 3.1 (CPU fp32) text prompts on individual frames of a small frame folder.
   python -m pipeline.sam_text --frames DIR --texts rocks,bubbles --out OUT [--boxes JSON] [--threads 1]"""
import argparse, json, sys, time, shutil
from pathlib import Path
import numpy as np, cv2
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=Path, required=True)
ap.add_argument("--texts", required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--max-objects", type=int, default=24)
a = ap.parse_args()
import torch
torch.set_num_threads(a.threads)
from pipeline.sam_cpu_fp32 import load_predictor
a.out.mkdir(parents=True, exist_ok=True)
pred = load_predictor(REPO, max_num_objects=a.max_objects)
files = sorted(a.frames.glob("*.jpg"))
summary = {}
for text in a.texts.split(","):
    sid = pred.handle_request({"type": "start_session", "resource_path": str(a.frames)})["session_id"]
    for fi in range(len(files)):
        t = time.time()
        r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": fi, "text": text})
        o = r["outputs"]
        ms = np.asarray(o["out_binary_masks"]) > 0
        pr = np.asarray(o["out_probs"]).tolist()
        union = ms.any(0) if len(ms) else np.zeros(cv2.imread(str(files[fi]), 0).shape, bool)
        cv2.imwrite(str(a.out / f"{text.replace(' ', '_')}_{fi}.png"), union.astype(np.uint8) * 255)
        summary[f"{text}_{fi}"] = dict(n=len(ms), probs=[round(p, 2) for p in pr], area_frac=float(union.mean()), sec=round(time.time() - t, 1))
        print(text, fi, summary[f"{text}_{fi}"], flush=True)
    pred.handle_request({"type": "close_session", "session_id": sid})
(a.out / "summary.json").write_text(json.dumps(summary, indent=1))
