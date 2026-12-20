#!/usr/bin/env python3
"""Dehaze context for every frame (airlight + 1/8-res transmission, fish inpainted), temporally smoothed.
Output: work/dehaze_ctx.npz  {A: (N,3), T: (N,h8,w8)}"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from fishgrade import grade
from fishgrade.common import *  # noqa

OUT = WORK / "dehaze_ctx.npz"


def _one(i):
    cv2.setNumThreads(1)
    img = load_frame_f32(i)
    a = cv2.imread(str(MASK_DIR / "alpha" / f"{i:04d}.png"), cv2.IMREAD_UNCHANGED)
    A, t = grade.dehaze_context(img, a.astype(np.float32) / 255.0)
    return i, A, t


def smooth_t(x, sigma):
    # temporal gaussian along axis 0 (edge-replicated)
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    xp = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
    out = np.zeros_like(x)
    for j, w in enumerate(k):
        out += w * xp[j:j + len(x)]
    return out


def main():
    A = np.zeros((N, 3), np.float32)
    T = None
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as ex:
        for i, a, t in ex.map(_one, range(N)):
            if T is None:
                T = np.zeros((N,) + t.shape, np.float32)
            A[i], T[i] = a, t
    raw_std = float(T.std(0).mean())
    A_s, T_s = smooth_t(A, 2.0), smooth_t(T, 1.5)
    np.savez(OUT, A=A_s, T=T_s)
    print(f"[ctx] airlight mean {A_s.mean(0).round(3)}, per-frame A wobble std {A.std(0).round(4)} -> {(A_s.std(0)).round(4)}; "
          f"transmission temporal std {raw_std:.4f} -> {float(T_s.std(0).mean()):.4f}")


if __name__ == "__main__":
    main()
