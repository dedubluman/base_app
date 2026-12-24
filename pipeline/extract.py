"""Decode -> BT.709 float RGB -> light temporal motion-compensated denoise (denoise.py) -> 16-bit PNG of the ROI only.
Resumable; run N workers:  python -m pipeline.extract k N"""
import sys, subprocess, time
import numpy as np, cv2
cv2.setNumThreads(1)
from .common import *
from . import denoise as DN, plan as PL
OUT = WORK / "roi"; OUT.mkdir(exist_ok=True)
ANCH = sorted(ANCHORS.values())
YB = FW_ = PL.FW * PL.FH; FB = PL.FW * PL.FH * 3 // 2


def yuv_roi(buf, r):
    """yuv420p tv-range BT.709 (left-sited chroma) -> float32 RGB of the ROI"""
    W, H = PL.FW, PL.FH; x0, y0, x1, y1 = r; a = np.frombuffer(buf, np.uint8)
    Y = a[:W * H].reshape(H, W)[y0:y1, x0:x1].astype(np.float32); U = a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2); V = a[W * H * 5 // 4:].reshape(H // 2, W // 2)
    M = np.array([[.5, 0, x0 / 2], [0, .5, y0 / 2 - .25]], np.float64)
    c = [cv2.warpAffine(p.astype(np.float32), M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for p in (U, V)]
    y = (Y - 16) / 219; u = (c[0] - 128) / 224; v = (c[1] - 128) / 224
    return np.stack([y + 1.5748 * v, y - .1873 * u - .4681 * v, y + 1.8556 * u], -1).astype(np.float32)


def main(k, n):
    todo = [i for i in sorted(set(PL.used()) | set(ANCH)) if not (OUT / f"{i:04d}.png").exists() or (i in ANCH and not (WORK / f"anchor_{i}.png").exists())]
    todo = np.array_split(np.array(todo, int), n)[k].tolist()
    if not todo: print("nothing to do"); return
    s = max(todo[0] - 2, 0); e = min(todo[-1] + 2, PL.NSRC - 1)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{max((s - .5) / PL.FPS, 0):.6f}", "-i", str(REPO / "input/source.mov"), "-an", "-frames:v", str(e - s + 1), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=FB)
    raw = {}; nxt = s; t0 = time.time()
    for c, i in enumerate(todo):
        while nxt <= min(i + 2, e):
            b = p.stdout.read(FB); assert len(b) == FB, (nxt, len(b)); raw[nxt] = b; nxt += 1
        for j in [j for j in raw if j < i - 2]: del raw[j]
        for r, path in [(PL.roi(i), OUT / f"{i:04d}.png")] + ([((0, 0, PL.FW, PL.FH), None)] if i in ANCH else []):
            f = {j: yuv_roi(raw[j], r) for j in range(i - 2, i + 3) if j in raw}
            d = np.clip(DN.spatial(DN.temporal(f[i], [(abs(j - i), f[j]) for j in f if j != i])), 0, 1)
            if path is None: save16(WORK / f"anchor_{i}.png", cv2.resize(d, (1920, 1680), interpolation=cv2.INTER_AREA))
            else: save16(OUT / "tmp_{}.png".format(k), d); (OUT / "tmp_{}.png".format(k)).rename(path)
        if c % 20 == 0: print(f"[ex{k}] {c}/{len(todo)} f{i} {time.time() - t0:.0f}s", flush=True)
    p.kill(); print(f"[ex{k}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
