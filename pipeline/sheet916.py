"""Contact sheets.  --look f0,f1,..: both anchors beside the same crop of their references, the other frames, and graded diver close-ups.
--final n: n evenly spaced frames of the finished mp4.      python -m pipeline.sheet916 --look 0,360,480,600,767,929 out.jpg"""
import argparse, json, subprocess
import numpy as np, cv2
from .common import *
from . import plan as PL, look as LK
from .check916 import cam
OW, OH = 1080, 1920
u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); fit = lambda a, h: cv2.resize(a, (int(round(a.shape[1] * h / a.shape[0])), h), interpolation=cv2.INTER_AREA if a.shape[0] > h else cv2.INTER_CUBIC)
def tag(a, s): a = a.copy(); cv2.putText(a, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3); cv2.putText(a, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1); return a


def ref_crop(rk):
    """the graded photo seen through the output camera of its anchor frame"""
    _, y, _, _, _ = LK.anchor_pair(rk); M = cam(ANCHORS[rk]); K = PL.FW / LK.RW; S = np.array([[1 / K, 0, .5 / K - .5], [0, 1 / K, .5 / K - .5], [0, 0, 1]]); return np.clip(cv2.warpAffine(y, (S @ np.vstack([M, [0, 0, 1]]))[:2], (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP), 0, 1)


def closeup(img, i, side=380):
    """diver close-up of an output frame, from the alpha's box"""
    a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0); r = PL.roi(i)
    if a is None or (a > 127).sum() < 1500: return None
    M = cam(i); M[0, 2] -= r[0]; M[1, 2] -= r[1]; al = cv2.warpAffine(a, M, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP); ys, xs = np.nonzero(al > 127); cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2; h = min(int(max(ys.max() - ys.min(), xs.max() - xs.min()) * .56 + 20), 520); y0, x0 = int(np.clip(cy - h, 0, OH - 2 * h)), int(np.clip(cx - h, 0, max(OW - 2 * h, 0))); return cv2.resize(u8(img)[y0:y0 + 2 * h, x0:x0 + 2 * h], (side, side), interpolation=cv2.INTER_AREA)


def look(frames, out, d, closeups=None):
    g = lambda i: load16(WORK / d / f"{i:04d}.png"); top = []
    for rk in (2, 1): top += [tag(fit(u8(ref_crop(rk)), 600), f"REFERENCE {rk}"), tag(fit(u8(g(ANCHORS[rk])), 600), f"ours f{ANCHORS[rk]}")]
    top = np.hstack(top); mid = np.hstack([tag(fit(u8(g(i)), 400), f"f{i} t{i / PL.FPS:.1f}") for i in frames]); cl = [c for c in (closeup(g(i), i, 340) for i in (closeups or [ANCHORS[2], ANCHORS[1]] + list(frames))) if c is not None][:4]; low = np.hstack(cl); W = max(top.shape[1], mid.shape[1], low.shape[1]); pad = lambda a: np.pad(a, ((0, 4), (0, W - a.shape[1]), (0, 0))); s = np.vstack([pad(top), pad(mid), pad(low)]); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, s.shape)


def final(n, out):
    mp4 = REPO / "output" / "GX012724_graded_9x16.mp4"; N = len(json.loads((WORK / "timemap.json").read_text())["out"]); fr = np.linspace(.02 * N, .985 * N, n).astype(int); T = []
    for j in fr: b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{(j + .25) / 30:.4f}", "-i", str(mp4), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout; T.append(tag(fit(np.frombuffer(b, np.uint8).reshape(OH, OW, 3), 560), f"{j / 30:.1f}s"))
    s = np.vstack([np.hstack(T[k:k + 6]) for k in range(0, n, 6)]); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, s.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--look"); ap.add_argument("--final", type=int); ap.add_argument("--dir", default="crop"); ap.add_argument("--close"); ap.add_argument("out"); a = ap.parse_args()
    if a.look: look([int(v) for v in a.look.split(",")], a.out, a.dir, [int(v) for v in a.close.split(",")] if a.close else None)
    if a.final: final(a.final, a.out)
