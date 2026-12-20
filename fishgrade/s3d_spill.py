#!/usr/bin/env python3
"""Stage 3e: post-recolour spill check on every frame (needs work/look.npz and work/dehaze_ctx.npz).

The recolour is applied in a region around the fish exactly as in the final grade; then
  spill  = warm chroma in a 6 px ring outside the alpha minus the warm chroma of the surrounding water/rock/sand
           (fish recolour bleeding onto the background)
  cold   = share of the (eroded) fish core whose recoloured hue is NOT warm (background grade staining the fish /
           un-recoloured fin or tail piece inside the alpha)
Writes work/spill.json {frame: spill} and work/spill_cold.json {frame: cold}.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from fishgrade import grade, look, qc
from fishgrade import s3b_process as P
from fishgrade.common import *  # noqa

_G = {}


def _init():
    cv2.setNumThreads(1)
    _G["look"] = look.Look.load(WORK / "look.npz")
    c = np.load(WORK / "dehaze_ctx.npz")
    _G["A"], _G["T"] = c["A"], c["T"]
    _G["state"] = json.loads(P.STATE.read_text())


def _one(i):
    st = _G["state"][str(i)]
    x0, y0, x1, y1 = st["roi"]
    x0, y0, x1, y1 = max(0, x0 - 48), max(0, y0 - 48), min(W, x1 + 48), min(H, y1 + 48)
    roi = (x0, y0, x1, y1)
    img = load_frame_f32(i, roi)
    a = cv2.imread(str(P.ALPHA / f"{i:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1].astype(np.float32) / 255.0
    base = grade.base_correct(img, _G["A"][i], _G["T"][i], roi)
    out = _G["look"].apply(base, a, roi)
    sp = qc.spill_score(out, a)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    core = cv2.erode((a > 0.97).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    A_, B_ = lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B_, A_)) % 360
    chroma = np.hypot(A_, B_)
    warm = (hue > 5) & (hue < 95) & (chroma > 20)
    cold = float(1.0 - warm[core].mean()) if core.any() else 0.0
    return i, sp, cold


def main():
    set_threads()
    state = json.loads(P.STATE.read_text())
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        res = list(ex.map(_one, range(N), chunksize=2))
    spill = {i: s for i, s, _ in res}
    cold = {i: c for i, _, c in res}
    (WORK / "spill.json").write_text(json.dumps({str(k): v for k, v in spill.items()}))
    (WORK / "spill_cold.json").write_text(json.dumps({str(k): v for k, v in cold.items()}))
    s = np.array(list(spill.values())); c = np.array(list(cold.values()))
    bad = [i for i in range(N) if spill[i] > qc.SPILL_MAX]
    print(f"[spill] ring warm-chroma excess: median {np.median(s):.2f}, p95 {np.percentile(s, 95):.2f}, max {s.max():.2f} (limit {qc.SPILL_MAX}); "
          f"frames over limit: {bad}")
    print(f"[spill] cold share of fish core: median {np.median(c) * 100:.2f} %, max {c.max() * 100:.2f} % at frame {int(np.argmax(c))}")


if __name__ == "__main__":
    main()
