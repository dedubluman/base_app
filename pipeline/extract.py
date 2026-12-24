"""Decode -> BT.709 float RGB -> denoise at full resolution -> 16-bit PNG of the ROI, plus the 1060x928 proxy of the whole frame.
Single pictures: +-3 distinct neighbours, motion compensated, then the spatial stage. 3-frame means: linear-light mean, then the spatial stage.
Anchors are also stored denoised at the photo size.  Resumable; run N workers:  python -m pipeline.extract k N [--frames a,b]"""
import sys, subprocess, time, argparse
import numpy as np, cv2
cv2.setNumThreads(1)
from .common import *
from . import denoise as DN, plan as PL, tested as TS
OUT = WORK / "roi"; PX = WORK / "px"; FB = PL.FW * PL.FH * 3 // 2; R = 3


def yuv_roi(buf, r):
    """yuv420p tv-range BT.709 (left-sited chroma) -> float32 RGB of the ROI, clipped to 0..1 like any 8-bit decode"""
    W, H = PL.FW, PL.FH; x0, y0, x1, y1 = r; a = np.frombuffer(buf, np.uint8)
    Y = a[:W * H].reshape(H, W)[y0:y1, x0:x1].astype(np.float32); U = a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2); V = a[W * H * 5 // 4:].reshape(H // 2, W // 2)
    M = np.array([[.5, 0, x0 / 2], [0, .5, y0 / 2 - .25]], np.float64)
    c = [cv2.warpAffine(p.astype(np.float32), M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for p in (U, V)]
    y = (Y - 16) / 219; u = (c[0] - 128) / 224; v = (c[1] - 128) / 224
    return np.clip(np.stack([y + 1.5748 * v, y - .1873 * u - .4681 * v, y + 1.8556 * u], -1), 0, 1).astype(np.float32)


def neighbours(i, D, n=R):
    """n nearest distinct frames on each side (a duplicate carries the same noise and adds nothing)"""
    o = []; base = i
    while base in D: base -= 1
    for s in (-1, 1):
        q, c = (base if s < 0 else i) + s, 0
        while 0 <= q < PL.NSRC and c < n:
            if q not in D: c += 1; o.append((c, q))
            q += s
    return o


def mean3(f): return TS.enc(sum(TS.lin(x) for x in f) / len(f)).astype(np.float32)


def picture(raw, i, r, means, D):
    if i in means: return np.clip(DN.spatial(mean3([yuv_roi(raw[j], r) for j in (i - 1, i, i + 1)])), 0, 1)
    c = yuv_roi(raw[i], r); return np.clip(DN.spatial(DN.temporal(c, [(d, yuv_roi(raw[j], r)) for d, j in neighbours(i, D)])), 0, 1)


def need(i, means, D): return [i - 1, i, i + 1] if i in means else [i] + [j for _, j in neighbours(i, D)]


def main(k, n, frames=None):
    OUT.mkdir(exist_ok=True); PX.mkdir(exist_ok=True); means, D = PL.means(), PL.dups(); an = set(ANCHORS.values()); P = np.load(WORK / "proxy.npy", mmap_mode="r")
    todo = [i for i in (frames or PL.used()) if not (OUT / f"{i:04d}.png").exists() or (i in an and not (WORK / f"anchor_{i}.npy").exists())]
    if not frames:                                              # contiguous shares of about equal decoding + denoising cost
        c = np.cumsum([1. if i in means else 2.5 for i in todo]); todo = [i for i, q in zip(todo, c) if k * c[-1] / n < q <= (k + 1) * c[-1] / n]
    else: todo = todo[k::n]
    raw, p, nxt = {}, None, -1; t0 = time.time()
    for c, i in enumerate(todo):
        want = need(i, means, D); a, b = min(want), max(want)
        if p is None or a > nxt + 40:                            # (re)open the decoder; the edit list is honoured, frame n = n / fps
            if p: p.kill()
            raw = {}; nxt = a; p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{max((a - .5) / PL.FPS, 0):.6f}", "-i", str(REPO / "input/source.mov"), "-an", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=FB)
        while nxt <= b:
            q = p.stdout.read(FB); assert len(q) == FB, (nxt, len(q)); raw[nxt] = q; nxt += 1
        for j in [j for j in raw if j < a]: del raw[j]
        full = (0, 0, PL.FW, PL.FH); f = mean3([yuv_roi(raw[j], full) for j in (i - 1, i, i + 1)]) if i in means else yuv_roi(raw[i], full); s = cv2.resize(f, (TS.W, TS.H), interpolation=cv2.INTER_AREA)
        if i not in means: e = np.abs(cv2.resize(f, (960, 840), interpolation=cv2.INTER_AREA) * 255 - P[i]).mean(); assert e < .8, (i, e)        # decoder position check
        np.save(PX / f"{i:04d}.npy", (s * 65535 + .5).astype(np.uint16))
        if i in an: np.save(WORK / f"anchor_{i}.npy", cv2.resize(picture(raw, i, full, means, D), (TS.W, TS.H), interpolation=cv2.INTER_AREA))
        del f; save16(OUT / f"tmp_{k}.png", picture(raw, i, PL.roi(i), means, D)); (OUT / f"tmp_{k}.png").rename(OUT / f"{i:04d}.png")
        if c % 20 == 0: print(f"[ex{k}] {c + 1}/{len(todo)} f{i} {time.time() - t0:.0f}s", flush=True)
    if p: p.kill()
    print(f"[ex{k}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); a = ap.parse_args(); main(a.k, a.n, [int(v) for v in a.frames.split(",")] if a.frames else None)
