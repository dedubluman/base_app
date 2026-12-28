"""Per-frame mask QA: IoU with the flow-warped mask of the nearest used frames, area jumps, loose islands, extents (a missing arm / fin
shortens one side), for the SAM consensus (--sam) or the final alphas (--alpha).  -> work/qa_masks.json     python -m pipeline.qa_masks --sam|--alpha [--of n]"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK
SLOW = [(4.2, 9.3), (14.1, 16.3), (25.7, 31.3)]                       # slow and 1x sections: tighter limits


def mask(i, src):
    if src == "alpha": a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0); return None if a is None or (a > 127).sum() < 300 else (a > 127).astype(np.float32)
    if not (WORK / "sam" / f"{i:04d}.npz").exists(): return None
    m = MK.sam_mask(i); return None if m is None else (m > .5).astype(np.float32)


def view(i, m, win, sc):
    """gray crop (percentile normalised) and mask on a common source-px window"""
    r = PL.roi(i); M = np.array([[1 / sc, 0, win[0] - r[0]], [0, 1 / sc, win[1] - r[1]]], float); wh = (int((win[2] - win[0]) * sc), int((win[3] - win[1]) * sc)); g = luma(load16(WORK / "roi" / f"{i:04d}.png")).astype(np.float32); g = cv2.warpAffine(cv2.GaussianBlur(g, (0, 0), .5 / sc), M, wh, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    a, b = np.percentile(g, [1, 99]); return (np.clip((g - a) / max(b - a, .02), 0, 1) * 255).astype(np.uint8), cv2.warpAffine(m, M, wh, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > .5


def ext(m, i): r = PL.roi(i); ys, xs = np.nonzero(m > .5); return [int(xs.min() + r[0]), int(ys.min() + r[1]), int(xs.max() + 1 + r[0]), int(ys.max() + 1 + r[1])]


def one(a):
    i, nb, src = a; cv2.setNumThreads(1); m = mask(i, src)
    if m is None: return i, None
    e = ext(m, i); n, lab, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8)); A = float(m.sum()); isl = float(st[1:, 4].sum() - st[1:, 4].max()) / A; o = dict(area=A, box=e, islands=isl, iou={})
    for j in nb:
        q = mask(j, src)
        if q is None: continue
        f = ext(q, j); w = [min(e[0], f[0]) - 40, min(e[1], f[1]) - 40, max(e[2], f[2]) + 40, max(e[3], f[3]) + 40]; sc = min(1.0, 520 / max(w[2] - w[0], w[3] - w[1])); g0, m0 = view(i, m, w, sc); g1, m1 = view(j, q, w, sc); d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g0, g1, None); X, Y = np.meshgrid(np.arange(m0.shape[1], dtype=np.float32), np.arange(m0.shape[0], dtype=np.float32)); mw = cv2.remap(m1.astype(np.float32), X + d[..., 0], Y + d[..., 1], cv2.INTER_LINEAR) > .5; o["iou"][j] = round(float((m0 & mw).sum() / max((m0 | mw).sum(), 1)), 3)
    return i, o


def main(src, procs):
    U = PL.used(); have = [i for i in U if (WORK / ("sam" if src == "sam" else "alpha") / (f"{i:04d}.npz" if src == "sam" else f"{i:04d}.png")).exists()]; jobs = [(i, [j for j in (have[k - 1] if k else None, have[k + 1] if k + 1 < len(have) else None) if j is not None and abs(j - i) <= 6], src) for k, i in enumerate(have)]
    with Pool(procs) as P: R = dict(P.imap_unordered(one, jobs, chunksize=4))
    fr = sorted(i for i in R if R[i]); area = np.array([R[i]["area"] for i in fr]); bx = np.array([R[i]["box"] for i in fr], float); flags = {}
    for k, i in enumerate(fr):
        t = i / PL.FPS; slow = any(a <= t <= b for a, b in SLOW); nb = [j for j in range(max(0, k - 5), min(len(fr), k + 6)) if j != k and abs(fr[j] - i) <= 14]; why = []; q = max(R[i]["iou"].values(), default=1.0); R[i]["best"] = q
        if q < (.88 if slow else .80): why.append(f"iou {q:.2f}")
        if len(nb) >= 3 and not 16 < t < 25.8:
            c = np.polyfit([fr[j] - i for j in nb], np.log(area[nb]), 1)[1]; r = float(np.exp(np.log(area[k]) - c)); size = np.median(np.maximum(bx[nb, 2] - bx[nb, 0], bx[nb, 3] - bx[nb, 1]))
            if not (1 / (1.18 if slow else 1.3) < r < (1.18 if slow else 1.3)): why.append(f"area x{r:.2f}")
            for s, nm in enumerate("LTRB"):
                p = np.polyfit([fr[j] - i for j in nb], bx[nb, s], 1); d = (bx[k, s] - p[1]) * (1 if s < 2 else -1) / size; res = np.median(np.abs(bx[nb, s] - np.polyval(p, [fr[j] - i for j in nb]))) / size
                if d > max(.09 if slow else .14, 4 * res): why.append(f"{nm} short {d:.2f}")
                if d < -max(.09 if slow else .14, 4 * res): why.append(f"{nm} long {-d:.2f}")
        if 17.0 < t < 24.9 and R[i]["box"][3] < PL.FH - 15: why.append(f"not at the bottom edge (y1 {R[i]['box'][3]})")      # he enters and leaves only through it
        if R[i]["islands"] > .015: why.append(f"islands {R[i]['islands']:.3f}")
        if why: flags[i] = why
    json.dump(dict(rows={str(i): R[i] for i in R}, flags={str(i): f for i, f in flags.items()}), open(WORK / f"qa_{src}.json", "w")); b = np.array([R[i]["best"] for i in fr]); s = np.array([any(a <= i / PL.FPS <= c for a, c in SLOW) for i in fr])
    print(f"{src}: {len(have)} frames, diver in {len(fr)}; flow IoU slow median {np.median(b[s]) if s.any() else 0:.3f} p5 {np.percentile(b[s], 5) if s.any() else 0:.3f} | fast median {np.median(b[~s]) if (~s).any() else 0:.3f} p5 {np.percentile(b[~s], 5) if (~s).any() else 0:.3f} | flagged {len(flags)}"); [print("  ", i, f"t{i / PL.FPS:.2f}", ", ".join(f)) for i, f in list(flags.items())[:60]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sam", action="store_true"); ap.add_argument("--alpha", action="store_true"); ap.add_argument("--of", type=int, default=1); a = ap.parse_args(); main("alpha" if a.alpha else "sam", a.of)
