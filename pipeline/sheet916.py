"""Contact sheets.  --masks f0,..: close-ups on the fixed stretch with the 1 px outline of the final alpha.  --look f0,..: A, B, C beside the same crop of their photos, then the other frames and close-ups.
--final n: n frames of the finished mp4.      python -m pipeline.sheet916 --look 80,144,.. out.jpg"""
import argparse, json, subprocess
import numpy as np, cv2
from .common import *
from . import plan as PL, bglook as BG
from .sam_frames import stretch
from .check916 import cam
OW, OH = 1080, 1920; MP4 = REPO / "output" / "GX012676_graded_9x16.mp4"
u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); fit = lambda a, h: cv2.resize(a, (int(round(a.shape[1] * h / a.shape[0])), h), interpolation=cv2.INTER_AREA if a.shape[0] > h else cv2.INTER_CUBIC)
def tag(a, s): a = a.copy(); cv2.putText(a, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3); cv2.putText(a, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1); return a


def rows(T, n, w=None):
    """tiles of equal size, n per row"""
    while len(T) % n: T.append(np.zeros_like(T[0]))
    return np.vstack([np.hstack(T[k:k + n]) for k in range(0, len(T), n)])


def box_out(i):
    """his box in output px"""
    a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0); r = PL.roi(i); ys, xs = np.nonzero(a > 127); inv = np.linalg.inv(np.vstack([cam(i), [0, 0, 1]])); p = np.array([[xs.min() + r[0], ys.min() + r[1], 1], [xs.max() + r[0], ys.max() + r[1], 1]]) @ inv.T; return p[0, 0], p[0, 1], p[1, 0], p[1, 1]


def ref_crop(k):
    _, y = BG.register(k); M = cam(ANCHORS[k]); K = PL.FW / BG.W; S = np.array([[1 / K, 0, .5 / K - .5], [0, 1 / K, .5 / K - .5], [0, 0, 1]]); return np.clip(cv2.warpAffine(y, (S @ np.vstack([M, [0, 0, 1]]))[:2], (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP), 0, 1)


def close(img, i, side):
    x0, y0, x1, y1 = box_out(i); h = max(x1 - x0, y1 - y0) / 2 * 1.12 + 10; cx, cy = np.clip((x0 + x1) / 2, h, OW - h), min((y0 + y1) / 2, OH - h); return cv2.resize(u8(img)[int(cy - h):int(cy + h), int(cx - h):int(cx + h)], (side, side), interpolation=cv2.INTER_CUBIC)


def masks(fr, out, side=560, n=5):
    T = []
    for i in fr:
        al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0); im = stretch(load16(WORK / "roi" / f"{i:04d}.png")); ys, xs = np.nonzero(al > 127); h = int(max(np.ptp(ys), np.ptp(xs)) / 2 * 1.1 + 20); cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2; pad = lambda a: cv2.copyMakeBorder(a, h, h, h, h, cv2.BORDER_CONSTANT, value=0); q = np.s_[cy:cy + 2 * h, cx:cx + 2 * h]; t = cv2.resize(pad(im)[q], (side, side), interpolation=cv2.INTER_AREA); m = (cv2.resize(pad(al)[q], (side, side), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, (255, 0, 0), 1); T.append(tag(t, f"t{i / PL.FPS:.1f} f{i}"))
    s = rows(T, n); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, s.shape)


def look(fr, out, d):
    g = lambda i: load16(WORK / d / f"{i:04d}.png"); top = []; H = 760
    for k in (1, 2, 3): i = ANCHORS[k]; top += [tag(fit(u8(ref_crop(k)), H), f"PHOTO {'ABC'[k - 1]}"), tag(fit(u8(g(i)), H), f"OURS f{i}")]
    top = np.hstack(top); W = top.shape[1]; c = []
    for k in (1, 2, 3): i = ANCHORS[k]; c += [tag(close(ref_crop(k), i, W // 6), "photo"), tag(close(g(i), i, W // 6), "ours")]
    mid = np.hstack(c); T = [tag(fit(u8(g(i)), 620), f"t{i / PL.FPS:.1f}") for i in fr]; C = [tag(close(g(i), i, 340), f"t{i / PL.FPS:.1f}") for i in fr]; low = np.hstack(T); cl = np.hstack(C); W = max(W, low.shape[1], cl.shape[1]); pad = lambda a: np.pad(a, ((0, 4), (0, W - a.shape[1]), (0, 0))); s = np.vstack([pad(v) for v in (top, mid, low, cl)]); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, s.shape)


def final(n, out):
    N = len(json.loads((WORK / "timemap.json").read_text())["out"]); fr = np.linspace(0, N - 1, n).round().astype(int); T = []
    for j in fr: b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(j - .25, 0) / 30:.4f}", "-i", str(MP4), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout; T.append(tag(fit(np.frombuffer(b, np.uint8).reshape(OH, OW, 3), 760), f"{j / 30:.1f}s"))
    s = rows(T, 6); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, s.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--masks"); ap.add_argument("--look"); ap.add_argument("--final", type=int); ap.add_argument("--dir", default="crop"); ap.add_argument("out"); a = ap.parse_args(); I = lambda s: [int(v) for v in s.split(",")]
    if a.masks: masks(I(a.masks), a.out)
    if a.look: look(I(a.look), a.out, a.dir)
    if a.final: final(a.final, a.out)
