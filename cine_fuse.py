#!/usr/bin/env python3
"""Write the SAM 3.1 keyframe masks as exclusive class masks (masks/dive_cine/fused/).

A keyframe is any frame with detector candidates (cand/<frame>/): body = person minus
shorts minus fins, shorts, fins, plus the stick decoded by SAM 3.1's interactive head
(stick/<frame>.png). Frames between keyframes are interpolated in cine_final.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from cine_util import MROOT, read_mask  # noqa: E402

CLASSES = ["body", "shorts", "stick", "fins"]   # body = person minus shorts/fins


def keyframes() -> list[int]:
    return sorted(int(p.name) for p in (MROOT / "cand").glob("*")
                  if p.name.isdigit() and (p / "body.json").exists())


def detector_target(f: int, cls: str):
    from cine_masks import exclusive_targets
    t, _ = exclusive_targets(f)
    return t.get(cls)


def build(log=print) -> int:
    n = 0
    for f in keyframes():
        t, _ = __import__("cine_masks").exclusive_targets(f)
        for cls in CLASSES:
            m = read_mask(MROOT / "stick" / f"{f:05d}.png") if cls == "stick" else t.get(cls)
            dst = MROOT / "fused" / cls / f"{f:05d}.png"
            if m is None or not m.any():
                dst.unlink(missing_ok=True)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), m.astype(np.uint8) * 255)
        n += 1
    log(f"fused {n} keyframes")
    return n


if __name__ == "__main__":
    build()
