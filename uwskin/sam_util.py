"""Thin helpers around the repo's SAM 3.1 CPU port (shades.masking)."""
from __future__ import annotations

import inspect
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa
from shades.config import Masking
from shades.masking import _build_predictor


def write_sam_frames(quality: int = 97) -> int:
    """JPEG copies of the decoded frames (SAM's loader wants <index>.jpg)."""
    SAM_FRAMES.mkdir(parents=True, exist_ok=True)
    n = len(list(FRAMES.glob("*.png")))
    for i in range(n):
        dst = SAM_FRAMES / f"{i:05d}.jpg"
        if not dst.exists():
            cv2.imwrite(str(dst), cv2.imread(str(frame_path(i))), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return n


def build_predictor(threads: int = 4, max_objects: int = 12):
    cfg = Masking(parts={}, cpu_threads=threads, max_num_objects=max_objects)
    pred, on_gpu = _build_predictor(cfg, REPO, WORK / "sam_cpu_cache")
    # keep tracked masks on frames the detector never ran on (see diver_masks_bwd.py)
    def _build_sam2_output(inference_state, frame_idx, refined_obj_id_to_mask=None):
        o = dict(inference_state["cached_frame_outputs"].get(frame_idx, {}))
        o.update(refined_obj_id_to_mask or {})
        return o
    pred.model._build_sam2_output = _build_sam2_output
    return pred, on_gpu


def one_frame_session(pred, frame_idx: int):
    d = WORK / "sam_one"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "00000.jpg").symlink_to(SAM_FRAMES / f"{frame_idx:05d}.jpg")
    return pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
