#!/usr/bin/env python3
"""Step 2b: drift check. Runs the SAM 3.1 *detector* (text prompt, independent of the tracker)
on sparse keyframes and the chunk seams, compares with the tracked starfish matte and saves
confident detections to masks/<stem>__sa/det/starfish/ (starart_stabilize.py overrides any
tracked frame that disagrees, IoU < 0.85).  Log: out/diag/detector_check.json

    python starart_validate.py --input inputs/player_export.mov [--every 20]
"""
import argparse, json, shutil
from pathlib import Path
import cv2, numpy as np
from shades.config import Masking
from shades.masking import _build_predictor
from starart.sam_track import REPO

ap = argparse.ArgumentParser()
ap.add_argument("--input", type=Path, required=True)
ap.add_argument("--every", type=int, default=20)
ap.add_argument("--min-prob", type=float, default=0.8)
a = ap.parse_args()
stem = a.input.stem
root = REPO / "masks" / f"{stem}__sa"; cache = REPO / ".cache"; fr = cache / f"sam_frames_{stem}"
n = len(list(fr.glob("*.jpg")))
pred, _ = _build_predictor(Masking(max_num_objects=4, detector_batch=1), REPO, cache)
seams = [s for s in range(0, n, 34)]            # chunk seams of the tracker (40 frames, overlap 6)
keys = sorted(set(range(0, n, a.every)) | set(seams[::1]) | {n - 1})
(root / "det" / "starfish").mkdir(parents=True, exist_ok=True)
rows = []
for i in keys:
    tr = root / "starfish" / f"{i:05d}.png"
    tm = cv2.imread(str(tr), 0) > 127 if tr.exists() else None
    cdir = cache / "sam_chunk_det"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
    (cdir / "00000.jpg").symlink_to(fr / f"{i:05d}.jpg")
    sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
    o = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": "starfish"})["outputs"]
    pred.handle_request({"type": "close_session", "session_id": sid})
    ms = [np.asarray(m) > 0 for m in o["out_binary_masks"]]; pr = [float(p) for p in o.get("out_probs", [])]
    best = None
    if ms:
        # the instance overlapping the tracked mask most (or the biggest if no tracked mask)
        sc = [(float((m & tm).sum()) if tm is not None else m.sum()) for m in ms]
        k = int(np.argmax(sc)); best = (ms[k], pr[k] if pr else None)
    iou = None
    if best is not None and tm is not None:
        u = (best[0] | tm).sum(); iou = float((best[0] & tm).sum() / u) if u else 1.0
    if best is not None and (best[1] or 0) >= a.min_prob:
        cv2.imwrite(str(root / "det/starfish" / f"{i:05d}.png"), best[0].astype(np.uint8) * 255)
    rows.append({"frame": i, "prob": None if best is None else best[1], "iou_vs_tracked": iou,
                 "n_detections": len(ms)})
    print(f"[det] frame {i}: prob {rows[-1]['prob']} IoU {iou}", flush=True)
(a_out := Path("out/diag")).mkdir(parents=True, exist_ok=True)
(a_out / "detector_check.json").write_text(json.dumps(rows, indent=1))
