"""Stability of the gear map: gear share of the body and the part of the body whose class flips against the flow-warped previous frame.
   python -m pipeline.qa_gear [k n]"""
import sys, json
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, qa_masks as QA

if __name__ == "__main__":
    k, n = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1); cv2.setNumThreads(1); U = [i for i in PL.used() if (WORK / "gear" / f"{i:04d}.png").exists() and (WORK / "sam" / f"{i:04d}.npz").exists()]; idx = np.array_split(np.arange(1, len(U)), n)[k]; R = []
    g = lambda i: cv2.imread(str(WORK / "gear" / f"{i:04d}.png"), 0).astype(np.float32) / 255
    for p in idx:
        i, j = U[p], U[p - 1]
        if i - j > 4: continue
        a, b = QA.mask(i, "sam"), QA.mask(j, "sam")
        if a is None or b is None: continue
        e, f = QA.ext(a, i), QA.ext(b, j); w = [min(e[0], f[0]) - 30, min(e[1], f[1]) - 30, max(e[2], f[2]) + 30, max(e[3], f[3]) + 30]; sc = min(1.0, 520 / max(w[2] - w[0], w[3] - w[1])); g0, m0 = QA.view(i, a, w, sc); g1, m1 = QA.view(j, b, w, sc); _, G0 = QA.view(i, g(i), w, sc); _, G1 = QA.view(j, g(j), w, sc)
        d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g0, g1, None); X, Y = np.meshgrid(np.arange(g0.shape[1], dtype=np.float32), np.arange(g0.shape[0], dtype=np.float32)); W = lambda m: cv2.remap(m.astype(np.float32), X + d[..., 0], Y + d[..., 1], cv2.INTER_LINEAR) > .5; q = cv2.erode((m0 & W(m1)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; fl = (G0 != W(G1)) & q; fl = cv2.morphologyEx(fl.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        R.append((i, round(float(G0[q].mean()), 3), round(float(fl.sum() / q.sum()), 4)))
    r = np.array(R); json.dump(R, open(WORK / f"qa_gear_{k}.json", "w")); print(f"gear share min/median/max {r[:, 1].min():.2f} {np.median(r[:, 1]):.2f} {r[:, 1].max():.2f} | flipped body share median {np.median(r[:, 2]):.4f} p95 {np.percentile(r[:, 2], 95):.4f} max {r[:, 2].max():.4f} | worst", sorted(R, key=lambda v: -v[2])[:10])
