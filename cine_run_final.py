#!/usr/bin/env python3
"""Run cine_final (flow interpolation + edge snap) then temporal smoothing over all frames, in parallel.

    python cine_run_final.py [--workers 4] [--frames 0:433]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import cine_final as CF  # noqa: E402
from cine_util import MROOT  # noqa: E402


def _init():
    cv2.setNumThreads(1)


def _fin(t):
    a = CF.finalize_frame(t)
    for c, m in a.items():
        p = MROOT / "final_raw" / c / f"{t:05d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8))
    return t, {f"{c}:{k}": v for (c, k), v in CF.DISAGREE.items() if k == t}


def _smooth(t):
    CF.smooth([t])
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frames", default="0:433")
    a = ap.parse_args()
    s, e = map(int, a.frames.split(":"))
    dis = {}
    with Pool(a.workers, initializer=_init) as pool:
        for t, d in pool.imap_unordered(_fin, range(s, e), chunksize=4):
            dis.update(d)
            if t % 60 == 0:
                print("finalised", t, flush=True)
        (MROOT / "interp_disagree.json").write_text(json.dumps(dis))
        for t in pool.imap_unordered(_smooth, range(s, e), chunksize=4):
            if t % 60 == 0:
                print("smoothed", t, flush=True)
    print("done")
