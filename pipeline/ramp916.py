"""Output frames from the time map: real graded pictures where they exist, RIFE for the missing timestamps. In the slow sections the detail of a
synthetic frame is matched to its two real neighbours: RIFE softens fine texture, and a sharp - soft - sharp pulse is visible in slow motion.
   python -m pipeline.ramp916 k n [--threads t]   -> work/out/NNNN.png + NNNN_sharp.png"""
import argparse, json, time
import numpy as np, cv2
from .common import *
CROP = WORK / "crop_s"; OUT = WORK / "out"; BANDS = ((0., 1.2), (1.2, 2.8))
g = lambda a, s: a if s == 0 else cv2.GaussianBlur(a, (0, 0), s)


def match_detail(o, a, b, f, r=22., cap=1.7):
    """raise the band energy of the luma of `o`, locally, to the (1-f, f) mean of its real neighbours; returns the frame and the median gains"""
    y, ya, yb = [luma(q).astype(np.float32) for q in (o, a, b)]; d = np.zeros_like(y); G = []
    for s0, s1 in BANDS:
        h = g(y, s0) - g(y, s1); e = lambda q: np.sqrt(np.maximum(g((g(q, s0) - g(q, s1)) ** 2, r), 0)); t = (1 - f) * e(ya) + f * e(yb); k = np.clip(t / np.maximum(e(y), 2e-4), 1, cap); k = 1 + (k - 1) * np.clip((t - 6e-4) / 1e-3, 0, 1); d += (g(k.astype(np.float32), 6.) - 1) * h; G.append(round(float(np.median(k[t > 2e-3])) if (t > 2e-3).any() else 1., 3))
    n = np.ones((3, 3), np.uint8); z = np.minimum(np.maximum(y + d, cv2.erode(y, n) - .01), cv2.dilate(y, n) + .01); return np.clip(o + (z - y)[..., None], 0, 1).astype(np.float32), G


def main(k, n, th, rng=None):
    import torch; from .rife import RIFE
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); OUT.mkdir(exist_ok=True); T = json.loads((WORK / "timemap.json").read_text())["out"]; J = range(*(rng or (0, len(T)))); R = [j for j in J if T[j]["s"][0][2] > 0]; Q = [j for j in J if T[j]["s"][0][2] == 0]; net = None; t0 = time.time(); G = []
    sh = lambda i: cv2.imread(str(CROP / f"{i:04d}_sharp.png"), 0).astype(np.float32); img = lambda i: load16(CROP / f"{i:04d}.png"); mine = np.array_split(np.array(Q, int), n)[k].tolist() + np.array_split(np.array(R, int), n)[k].tolist(); mine = [j for j in mine if not (OUT / f"{j:04d}.png").exists()]      # split first, then skip: two processes must not count each other's files
    for c, j in enumerate(mine):
        a, b, f = T[j]["s"][0]
        if f == 0:                                             # a real picture goes through untouched
            for e in ("", "_sharp"):
                p = OUT / f"{j:04d}{e}.png"; p.unlink(missing_ok=True); p.hardlink_to(CROP / f"{a:04d}{e}.png")
            continue
        net = net or RIFE(); A, B = img(a), img(b); o = net.interp(A, B, f); o, q = match_detail(o, A, B, f); G.append((j, q)); m = (1 - f) * sh(a) + f * sh(b)
        save16(OUT / f"tmp{k}.png", o); cv2.imwrite(str(OUT / f"{j:04d}_sharp.png"), np.clip(m + .5, 0, 255).astype(np.uint8)); (OUT / f"tmp{k}.png").rename(OUT / f"{j:04d}.png")
        if len(G) % 10 == 1: print(f"[ramp{k}] {c + 1}/{len(mine)} {time.time() - t0:.0f}s detail gains {q}", flush=True)
    json.dump(G, open(WORK / f"ramp_gain_{k}.json", "w")); print(f"[ramp{k}] done {time.time() - t0:.0f}s, {len(G)} synthetic", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--range", nargs=2, type=int, help="only output frames j0..j1-1"); a = ap.parse_args(); main(a.k, a.n, a.threads, a.range)
