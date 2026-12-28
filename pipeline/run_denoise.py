import sys, time
import cv2; cv2.setNumThreads(1)
sys.path.insert(0, '/home/user/base_app')
from pipeline.common import *
from pipeline import denoise as D
DEN16.mkdir(exist_ok=True)
cache = {}
t0 = time.time()
for i in range(N_FRAMES):
    out = DEN16 / f"{i:04d}.png"
    for j in range(i - 2, i + 3):
        if 0 <= j < N_FRAMES and j not in cache:
            cache[j] = load16(SRC16 / f"{j:04d}.png")
    for j in list(cache):
        if j < i - 2:
            del cache[j]
    if out.exists():
        continue
    save16(out, D.denoise_frame(i, cache))
    if i % 10 == 0:
        print(i, f"{time.time()-t0:.0f}s", flush=True)
print("done", flush=True)
