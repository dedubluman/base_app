#!/usr/bin/env python3
"""Step 1: SAM 3.1 masks for `starfish` and `artifact`, all frames.

    python starart_masks.py --input inputs/player_export.mov
Output: masks/<stem>__sa/{starfish,artifact}/<frame>.png (0/255, source res)
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import cv2, numpy as np, torch
from shades.config import Masking
from shades.masking import _build_predictor, extract_jpeg_frames
from starart.sam_track import chain, patch_tracker_only, kmeans_prompts, REPO

W, H = 1080, 1920
STAR_SEED = 298                      # last frame: starfish largest, detected by text
ART_SEED = 200                       # artifact fully visible (it leaves frame at the end)
ART_POS = [(650, 1000), (520, 950), (700, 1080), (620, 880), (800, 1060), (920, 1070)]
ART_NEG = [(600, 700), (300, 1150), (650, 1250), (950, 900)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--overlap", type=int, default=6)
    a = ap.parse_args()
    stem = a.input.stem
    cache = REPO / ".cache"; cache.mkdir(exist_ok=True)
    out = REPO / "masks" / f"{stem}__sa"
    frames = cache / f"sam_frames_{stem}"
    if not (frames / "00000.jpg").exists():
        extract_jpeg_frames(a.input, frames, 2)
    n = len(list(frames.glob("*.jpg")))
    pred, _ = _build_predictor(Masking(max_num_objects=4, detector_batch=1), REPO, cache)
    patch_tracker_only(pred)
    seeds = out / "seeds"; seeds.mkdir(parents=True, exist_ok=True)

    # --- seeds -------------------------------------------------------------
    def detect(frame, text, points=None, labels=None):
        import shutil
        cdir = cache / "sam_chunk_seed"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
        (cdir / "00000.jpg").symlink_to(frames / f"{frame:05d}.jpg")
        sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
        r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": text})
        if points is not None:
            r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0,
                                     "points": torch.tensor(points, dtype=torch.float32),
                                     "point_labels": torch.tensor(labels, dtype=torch.int32), "obj_id": 1})
        o = r["outputs"]
        pred.handle_request({"type": "close_session", "session_id": sid})
        ms = [np.asarray(m) > 0 for m in o["out_binary_masks"]]
        return max(ms, key=lambda m: m.sum()) if ms else None

    sf = seeds / f"starfish_{STAR_SEED}.png"
    if not sf.exists():
        m = detect(STAR_SEED, "starfish"); cv2.imwrite(str(sf), m.astype(np.uint8) * 255)
    star_seed = cv2.imread(str(sf), 0) > 127
    af = seeds / f"artifact_{ART_SEED}.png"
    pos, neg = ART_POS, ART_NEG
    art_pts = ([[x / W, y / H] for x, y in pos + neg], [1] * len(pos) + [0] * len(neg))
    if not af.exists():
        m = detect(ART_SEED, "artifact", *art_pts); cv2.imwrite(str(af), m.astype(np.uint8) * 255)
    art_seed = cv2.imread(str(af), 0) > 127
    print(f"[seed] starfish area {star_seed.sum()}, artifact area {art_seed.sum()}", flush=True)

    # --- chained tracking ---------------------------------------------------
    t0 = time.time()
    done = lambda nm: len(list((out / nm).glob("*.png"))) >= n      # resume: skip finished objects
    if not done("artifact"):
      chain(pred, frames, cache, out / "artifact", "artifact_b", "artifact", ART_SEED, art_seed,
          "backward", 0, n, a.chunk, a.overlap, seed_points=art_pts, log=lambda s: print(s, flush=True), prompt_fn=kmeans_prompts)
      chain(pred, frames, cache, out / "artifact", "artifact_f", "artifact", ART_SEED, art_seed,
          "forward", 0, n, a.chunk, a.overlap, seed_points=art_pts, log=lambda s: print(s, flush=True), prompt_fn=kmeans_prompts)
    if not done("starfish"):
      chain(pred, frames, cache, out / "starfish", "starfish_b", "starfish", STAR_SEED, star_seed,
          "backward", 0, n, a.chunk, a.overlap, log=lambda s: print(s, flush=True))
    print(f"[done] {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
