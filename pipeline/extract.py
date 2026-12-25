"""Decode (8-bit 4:2:0, float from here on) and denoise.
 seabed(): robust mean of up to +-6 source frames registered by reg.py, on the YUV planes; the diver (mask) and drifting particles are rejected.
 diver():  denoise.py as it was (+-2 frames, motion compensated) on the window around him.
   python -m pipeline.extract --anchors        A, B, C as whole frames -> work/anchor_N.png
   python -m pipeline.extract --diver k n      window around him for every used frame -> work/roi/NNNN.png   (resumable)"""
import sys, subprocess, time
import numpy as np, cv2
from .common import *
from . import denoise as DN, plan as PL
from .reg import Reg, dense
OUT = WORK / "roi"; W, H = PL.FW, PL.FH; FB = W * H * 3 // 2; NB = 6


class Reader:
    """sequential decoder with a sliding window of raw YUV frames"""
    def __init__(s, a):
        s.nxt = max(a, 0); s.raw = {}; s.p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(REPO / "input/source.mov"), "-an", "-vf", f"select=gte(n\\,{s.nxt})", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=FB)

    def window(s, a, b):
        while s.nxt <= min(b, PL.NSRC - 1): d = s.p.stdout.read(FB); assert len(d) == FB, (s.nxt, len(d)); s.raw[s.nxt] = np.frombuffer(d, np.uint8); s.nxt += 1
        for j in [j for j in s.raw if j < a]: del s.raw[j]
        return {j: s.raw[j] for j in range(max(a, 0), min(b, PL.NSRC - 1) + 1)}

    def close(s): s.p.kill()


planes = lambda a: (a[:W * H].reshape(H, W), a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2), a[W * H * 5 // 4:].reshape(H // 2, W // 2))


def to_rgb(Y, U, V):
    y, u, v = (Y - 16) / 219, (U - 128) / 224, (V - 128) / 224; return np.stack([y + 1.5748 * v, y - .1873 * u - .4681 * v, y + 1.8556 * u], -1).astype(np.float32)


def yuv_roi(buf, r):
    """tv-range BT.709 4:2:0 (left-sited chroma) -> float32 RGB of a window"""
    x0, y0, x1, y1 = r; Y, U, V = planes(buf); M = np.array([[.5, 0, x0 / 2], [0, .5, y0 / 2 - .25]], np.float64); up = lambda p: cv2.warpAffine(p.astype(np.float32), M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); return to_rgb(Y[y0:y1, x0:x1].astype(np.float32), up(U), up(V))


def pull(raw_j, P, r, same=False):
    """frame j seen on window r of frame i (P = node map i -> j): Y at full, U and V at half resolution, float; and a half-res 'inside the frame' mask + chroma map"""
    x0, y0, x1, y1 = r; w, h = x1 - x0, y1 - y0; w2, h2 = w // 2, h // 2; Y, U, V = planes(raw_j); mc = dense(P, x0 // 2, y0 // 2, w2, h2, 1.0); fl = dict(interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if same: y = Y[y0:y1, x0:x1].astype(np.float32); c = [p[y0 // 2:y1 // 2, x0 // 2:x1 // 2].astype(np.float32) for p in (U, V)]
    else:
        m = dense(P, x0, y0, w, h, .5); X0, Y0, X1, Y1 = max(int(m[..., 0].min()) - 4, 0) // 2 * 2, max(int(m[..., 1].min()) - 4, 0) // 2 * 2, min(int(m[..., 0].max()) + 6, W), min(int(m[..., 1].max()) + 6, H)
        if X1 - X0 < 8 or Y1 - Y0 < 8: return None
        y = cv2.remap(Y[Y0:Y1, X0:X1].astype(np.float32), m[..., 0] - X0, m[..., 1] - Y0, **fl); c = [cv2.remap(p[Y0 // 2:Y1 // 2, X0 // 2:X1 // 2].astype(np.float32), mc[..., 0] - X0 // 2, mc[..., 1] - Y0 // 2, **fl) for p in (U, V)]
    return y, c, (mc[..., 0] > 1) & (mc[..., 0] < W // 2 - 2) & (mc[..., 1] > 1) & (mc[..., 1] < H // 2 - 2), mc


def robust(S, tau, me=None):
    """S = [(Y, (U, V), valid (half-res bool))] -> weighted mean around the per-pixel median (half-res reference), planes float, and the number of valid frames"""
    h, w = S[0][0].shape; h2, w2 = h // 2, w // 2; q = np.stack([cv2.GaussianBlur(cv2.resize(s[0], (w2, h2), interpolation=cv2.INTER_AREA), (0, 0), .8) for s in S]); k = np.stack([s[2] for s in S]); n = k.sum(0); srt = np.sort(np.where(k, q, np.inf), 0); a = np.take_along_axis(srt, np.maximum((n - 1) // 2, 0)[None], 0)[0]; b = np.take_along_axis(srt, np.minimum(n // 2, len(S) - 1)[None], 0)[0]; ref = .5 * (a + b); far = np.isfinite(ref) & (b - a > 2 * tau)
    if far.any(): f0 = np.isfinite(ref).astype(np.float32); m0 = cv2.GaussianBlur(np.where(f0 > 0, ref, 0).astype(np.float32), (0, 0), 12) / np.maximum(cv2.GaussianBlur(f0, (0, 0), 12), 1e-3); ref = np.where(far, np.where(np.abs(a - m0) < np.abs(b - m0), a, b), ref)      # two groups of samples (sand / a shoe the masks missed): never the empty middle, but the one that fits the surroundings
    if me is not None: ref = np.where((n >= 3) & np.isfinite(ref), ref, q[me])
    ref = np.where(np.isfinite(ref), ref, 0).astype(np.float32); acc = np.zeros((h, w), np.float32); ws = np.full((h, w), 1e-6, np.float32); c = [np.zeros((h2, w2), np.float32) for _ in (0, 1)]; w2s = np.full((h2, w2), 1e-6, np.float32)
    for m, (y, uv, ok) in enumerate(S):
        e2 = (cv2.GaussianBlur(q[m] - ref, (0, 0), 1.0) / tau) ** 2; g = ((np.exp(-e2) + 1e-4 / (1 + e2 * e2)) * ok + (1e-4 if m == me else 0)).astype(np.float32); G = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR); acc += G * y; ws += G; w2s += g
        for t, p in zip(c, uv): t += g * p
    return acc / ws, c[0] / w2s, c[1] / w2s, n


def up_rgb(Y, U, V):
    h, w = Y.shape; M = np.array([[.5, 0, 0], [0, .5, -.25]], np.float64); up = lambda p: cv2.warpAffine(p, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); return to_rgb(Y, up(U), up(V))


def seabed(i, raw, r, R, absent=None, tau=.85):
    """robust mean of the registered neighbours in window r (even aligned) -> planes and count.  absent(j) -> half-res bool frame mask, True where he is NOT (None: ignore him)"""
    S = []; me = None
    for j in sorted(raw):
        o = pull(raw[j], R.grid(i, j), r, j == i)
        if o is None: continue
        y, c, ok, mc = o
        if absent is not None and j != i: ok = ok & (cv2.remap(absent(j).astype(np.float32), mc[..., 0], mc[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > .999)
        me = len(S) if j == i else me; S.append((y, c, ok))
    return robust(S, tau, me)


def diver(i, raw, r):
    f = {j: yuv_roi(raw[j], r) for j in raw if abs(j - i) <= 2}; return np.clip(DN.spatial(DN.temporal(f[i], [(abs(j - i), f[j]) for j in f if j != i])), 0, 1)


def anchors():
    R = Reg()
    for k, i in ANCHORS.items():
        D = Reader(i - NB); raw = D.window(i - NB, i + NB); D.close(); Yb, Ub, Vb, n = seabed(i, raw, (0, 0, W, H), R); s = up_rgb(Yb, Ub, Vb); d = diver(i, raw, PL.roi(i)); r = PL.roi(i); b = PL.box_at(i); X, Y = np.meshgrid(np.arange(r[0], r[2]), np.arange(r[1], r[3])); m = ((X > b[0] - 110) & (X < b[2] + 110) & (Y > b[1] - 110) & (Y < b[3] + 110)).astype(np.float32); m = cv2.GaussianBlur(m, (0, 0), 12)[..., None]
        s[r[1]:r[3], r[0]:r[2]] = m * d + (1 - m) * s[r[1]:r[3], r[0]:r[2]]; save16(WORK / f"anchor_{i}.png", np.clip(s, 0, 1)); print("anchor", k, i, "effective frames median %.1f" % np.median(n), "RGB percentiles", (np.percentile(s[::8, ::8].reshape(-1, 3), [1, 50, 99], axis=0) * 255).round(1).tolist(), flush=True)


RAW = lambda: np.memmap(WORK / "raw.yuv", np.uint8, "r").reshape(-1, FB)


def main(k, n):
    OUT.mkdir(exist_ok=True); U = PL.used(); todo = [i for i in np.array_split(np.array(U), n)[k].tolist() if not (OUT / f"{i:04d}.png").exists()]
    if not todo: print("nothing to do"); return
    D = Reader(todo[0] - 2); t0 = time.time()
    for c, i in enumerate(todo):
        save16(OUT / f"tmp_{k}.png", diver(i, D.window(i - 2, i + 2), PL.roi(i))); (OUT / f"tmp_{k}.png").rename(OUT / f"{i:04d}.png")
        if c % 20 == 0: print(f"[ex{k}] {c}/{len(todo)} f{i} {time.time() - t0:.0f}s", flush=True)
    D.close(); print(f"[ex{k}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--anchors": cv2.setNumThreads(4); anchors()
    if sys.argv[1] == "--diver": cv2.setNumThreads(1); main(int(sys.argv[2]), int(sys.argv[3]))
