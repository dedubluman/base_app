"""MatAnyone 2 on the reframed pictures (output grid), seeded every ~1 s from SAM and run half-way to the next key from both sides. python -m dive.matte k n threads [size]"""
import sys, json, time
import numpy as np, cv2, torch
from pipeline.common import *
from pipeline import matany
from . import grade as GR, cam as CM
STEP, WARM = 14, 3
def frame(i, C, w, h): c = C[str(i)]; X, Y = CM.xy(c); x = GR.warp(load16(WORK / "den" / f"{i:04d}.png"), X, Y, c["w"] / CM.OW); x = np.clip(x, 0, 1) ** .6; return cv2.resize((x * 255 + .5).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
def seed(i, C, w, h): X, Y = CM.xy(C[str(i)]); s = GR.at(GR.rd("mask", i).astype(np.float32) / 255, X, Y); return (cv2.resize(s, (w, h), interpolation=cv2.INTER_AREA) > .5).astype(np.uint8) * 255
if __name__ == "__main__":
    k, n, th = map(int, sys.argv[1:4]); w = int(sys.argv[4]) if len(sys.argv) > 4 else 864; h = w * 16 // 9; torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); od = WORK / "mat"; od.mkdir(exist_ok=True)
    C = json.loads((WORK / "cam.json").read_text()); U = CM.used(); K = list(range(STEP // 2, len(U), STEP)); jobs = []
    for q, a in enumerate(K): lo = 0 if q == 0 else (K[q - 1] + a) // 2 + 1; hi = len(U) - 1 if q == len(K) - 1 else (a + K[q + 1]) // 2; jobs += [U[a:hi + 1], U[lo:a + 1][::-1]]
    core = matany.load(-1); t0 = time.time(); d = 0; jobs = jobs[k::n]; tot = sum(len(j) + WARM for j in jobs)
    for J in jobs:
        if len(J) < 2 and (od / f"{J[0]:04d}.png").exists(): continue
        if all((od / f"{i:04d}.png").exists() for i in J): tot -= len(J) + WARM; continue
        matany.run(matany.fresh(core), (frame(i, C, w, h) for i in J), seed(J[0], C, w, h), n_warmup=WARM, on_frame=lambda j, al: cv2.imwrite(str(od / f"{J[j]:04d}.png"), cv2.resize(al, (CM.OW, CM.OH), interpolation=cv2.INTER_CUBIC)))
        d += len(J) + WARM; e = (time.time() - t0) / d; print(k, J[0], "->", J[-1], f"{e:.1f}s/step ETA {e * (tot - d) / 60:.0f} min", flush=True)
    print(k, "done", flush=True)
