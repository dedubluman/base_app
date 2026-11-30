"""Shared SAM 3.1 helpers for the underwater cinematic pipeline (CPU port aware)."""
from __future__ import annotations
import inspect, shutil, sys, time
from pathlib import Path
import cv2, numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SP = Path("/tmp/claude-0/-home-user-base-app/d6437d5a-f7b6-5791-88da-bad48d6cea22/scratchpad")
FRAMES = SP / "frames"           # lossless PNG frames of the source (00000.png ...)
JPG = SP / "jpg"                 # JPEG frames for SAM's loader
WORK = SP / "work"

def ensure_jpgs(q=2):
    if (JPG / "00303.jpg").exists():
        return
    JPG.mkdir(exist_ok=True)
    for p in sorted(FRAMES.glob("*.png")):
        cv2.imwrite(str(JPG / (p.stem + ".jpg")), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 97])

def build_predictor(max_objects=12, threads=0, tracker_mode=False):
    import torch
    from shades.config import Masking
    from shades.masking import _build_predictor
    cfg = Masking(parts={}, max_num_objects=max_objects)
    if threads: cfg.cpu_threads = threads
    pred, on_gpu = _build_predictor(cfg, REPO, REPO / ".cache")
    def _build_sam2_output(inference_state, frame_idx, refined_obj_id_to_mask=None):
        o = dict(inference_state["cached_frame_outputs"].get(frame_idx, {}))
        o.update(refined_obj_id_to_mask or {})
        return o
    pred.model._build_sam2_output = _build_sam2_output
    if tracker_mode:
        # The video predictor ships with detector-centric suppression (hotstart_delay=15, unmatched objects removed,
        # overlap/boundary suppression). Point-seeded gear (hair, mask, snorkel, stick...) is never matched by the
        # "person" detector, so those defaults silently hid it. Tracker-only behaviour: never drop a tracked object.
        m = pred.model
        m.hotstart_delay = 0
        m.hotstart_unmatch_thresh = 0
        m.hotstart_dup_thresh = 0
        m.suppress_unmatched_only_within_hotstart = True
        m.min_trk_keep_alive = -10 ** 6
        m.suppress_overlapping_based_on_recent_occlusion_threshold = 0.0
        m.suppress_det_close_to_boundary = False
        m.masklet_confirmation_enable = False
    return pred

def make_chunk_dir(name, frame_ids):
    d = REPO / ".cache" / name
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for k, i in enumerate(frame_ids):
        (d / f"{k:05d}.jpg").symlink_to(JPG / f"{i:05d}.jpg")
    return d
