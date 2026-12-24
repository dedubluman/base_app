"""Per used frame: one Lanczos warp of the denoised ROI to 1080x1920 (float), then the whole grade at output size -> 16-bit PNG (work/crop).
   python -m pipeline.render916 k n [--frames a,b] [--out crop]"""
import argparse, json, time
import numpy as np, cv2
from .common import *
from . import plan as PL, look as LK, diver as DV
OW, OH = 1080, 1920; EDGE = True
UV = np.stack(np.meshgrid(np.arange(OW, dtype=np.float32), np.arange(OH, dtype=np.float32)), -1)


def warp(a, M, r, inter=cv2.INTER_LANCZOS4, border=cv2.BORDER_REFLECT_101):
    k = float(np.hypot(M[0, 0], M[1, 0])); M2 = M.copy(); M2[0, 2] -= r[0]; M2[1, 2] -= r[1]
    if k > 1.02: a = cv2.GaussianBlur(a, (0, 0), .42 * np.sqrt(k * k - 1))
    return cv2.warpAffine(a, M2, (OW, OH), flags=inter | cv2.WARP_INVERSE_MAP, borderMode=border)


def edge_class(ge, al):
    """mixed edge pixels take the skin / gear class of the solid body just inside (water brightens them and would turn a black fin's rim into 'skin')"""
    w = cv2.erode((al > .96).astype(np.float32), np.ones((3, 3), np.uint8)); o = ge.copy(); left = w < .5
    for sg in (2.0, 5.0, 12.0):
        n, d = cv2.GaussianBlur(ge * w, (0, 0), sg), cv2.GaussianBlur(w, (0, 0), sg); q = left & (d > .04); o[q] = n[q] / d[q]; left &= ~q
    return o


class Renderer:
    def __init__(s): s.S = LK.Look(); s.D = DV.Diver(); s.cam = {int(k): np.array(v) for k, v in json.loads((WORK / "cam.json").read_text()).items()}

    def inputs(s, i):
        M = s.cam[i]; r = PL.roi(i); x = np.clip(warp(load16(WORK / "roi" / f"{i:04d}.png"), M, r), 0, 1); a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0); g = cv2.imread(str(WORK / "gear" / f"{i:04d}.png"), 0)
        al, ge = [np.zeros((OH, OW), np.float32) if m is None else np.clip(warp(m.astype(np.float32) / 255, M, r, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT), 0, 1) for m in (a, g)]
        if al.any(): b = 6; al[-b:] = al[-b - 1]                      # he is cut by the frame edge: no soft alpha falloff on the last rows
        P = UV @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32); return x, al, ge, P[..., 0], P[..., 1], float(np.hypot(M[0, 0], M[1, 0]))

    def grade(s, i, parts=False):
        x, al, ge, X, Y, k = s.inputs(i); out, up = s.S.base(x, X, Y, i); tex = s.S.texture(x, X, Y, i, k, al)
        if al.max() > .02:
            ys, xs = np.nonzero(al > .004); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; q = (slice(y0, y1), slice(x0, x1)); ge = ge.copy(); ge[q] = edge_class(ge[q], al[q]) if EDGE else ge[q]; a = al[q][..., None]; out[q] = out[q] * (1 - a) + s.D.grade(x[q], ge[q], i) * a
        s.pre = out; o = s.S.finish(out, np.maximum(tex, al), up, k); return (o, al, ge, tex, up) if parts else o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--out", default="crop"); a = ap.parse_args(); cv2.setNumThreads(1); import torch; torch.set_num_threads(1)
    R = Renderer(); od = WORK / a.out; od.mkdir(exist_ok=True); fr = [int(v) for v in a.frames.split(",")] if a.frames else PL.used()[a.k::a.n]; t0 = time.time()
    for c, i in enumerate(fr):
        p = od / f"{i:04d}.png"
        if p.exists() and not a.frames: continue
        o, al, ge, tex, up = R.grade(i, True); save16(od / f"tmp{a.k}.png", o); w = np.maximum(tex, al) * (1 - up); e = np.clip(4 * al * (1 - al), 0, 1); e = cv2.GaussianBlur(cv2.dilate(e, np.ones((5, 5), np.uint8)), (0, 0), 1.5)
        cv2.imwrite(str(od / f"{i:04d}_sharp.png"), cv2.resize((np.clip(w * (1 - np.clip(1.4 * e, 0, 1)), 0, 1) * 255).astype(np.uint8), (540, 960), interpolation=cv2.INTER_AREA)); (od / f"tmp{a.k}.png").rename(p)
        if c % 25 == 0: print(f"[r{a.k}] {c}/{len(fr)} {time.time() - t0:.0f}s", flush=True)
    print(f"[r{a.k}] done {time.time() - t0:.0f}s", flush=True)
