"""MatAnyone 2 soft edges in two segments (mat_crops / mat_run / mat_keys / mat_finalize adapted to a list of used frames).
Keyframes = best SAM masks, about every 2 s on the sand; between two keyframes a < b: forward from a, backward from b, blended by distance.
Final alpha = matte limited by that frame's own SAM mask dilated by a few px; between the segments SAM + guided-filter edge.
   python -m pipeline.matte --plan | --run k n | --final k n"""
import argparse, json, sys, time
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, median_filter
from .common import *
from . import plan as PL, masks as MK
from . import sam_flat as FL
SEG = [(0, 14.2, 1.5)]; SIZE = 768; WARM = 6; HOLD = 3.0; OUT = WORK / "matte"; F = PL.FPS; FR = None


def quality(i):
    """agreement of the three SAM answers x detector score, minus penalties for a cut or thin mask"""
    z = MK.load(i)
    if "det" not in z: return 0.0
    a = [z[k] > 127 for k in ("det", "ref", "un") if k in z]; I = np.logical_and.reduce(a).sum(); U = np.logical_or.reduce(a).sum(); return float(I / max(U, 1) * float(z["score"]))


def bbox(m): ys, xs = np.nonzero(m > .5); return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def plan():
    used = PL.used(); out = []
    for a, b, step in SEG:
        fr = [i for i in used if a * F <= i <= b * F and MK.sam_mask(i) is not None]; Q = {i: quality(i) for i in fr}; n = int(np.ceil((fr[-1] - fr[0]) / (step * F))); keys = []
        for k in range(n + 1):
            c = fr[0] + (fr[-1] - fr[0]) * k / n; lo, hi = (c - .3 * step * F, c + .3 * step * F); cand = [i for i in fr if lo <= i <= hi] or fr
            keys.append(max(cand, key=lambda i: Q[i] - .1 * abs(i - c) / (step * F)))
        keys = sorted(set([fr[0]] * (Q[fr[0]] > .8) + keys + [fr[-1]] * (Q[fr[-1]] > .8))); keys = [k for j, k in enumerate(keys) if j == 0 or k - keys[j - 1] > 8]; bx = []
        for i in fr: r = PL.roi(i); q = bbox(MK.sam_mask(i)); bx.append([q[0] + r[0], q[1] + r[1], q[2] + r[0], q[3] + r[1]])
        bx = np.array(bx, float); sm = lambda v: gaussian_filter1d(median_filter(v, 5, mode="nearest"), 2, mode="nearest"); raw = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]); cx, cy = sm((bx[:, 0] + bx[:, 2]) / 2), sm((bx[:, 1] + bx[:, 3]) / 2); side = np.maximum(1.4 * sm(raw), 1.2 * raw)
        crops = {str(i): [int(cx[j] - side[j] / 2), int(cy[j] - side[j] / 2), int(side[j])] for j, i in enumerate(fr)}; out.append(dict(frames=fr, keys=keys, crops=crops, q={str(i): round(Q[i], 3) for i in fr}))
        print("segment", a, b, "frames", len(fr), "keys", [(k, round(Q[k], 2)) for k in keys], "crop side", int(side.min()), int(side.max()), "| quality < .85:", [i for i in fr if Q[i] < .85])
    (WORK / "matte_plan.json").write_text(json.dumps(out))


def cut(a, r, c, fill=None):
    """crop c = (x0, y0, side) of an ROI array (may exceed the ROI: edge-replicated / zero)"""
    x, y, s = c[0] - r[0], c[1] - r[1], c[2]; M = np.array([[s / SIZE, 0, x + .5 * s / SIZE - .5], [0, s / SIZE, y + .5 * s / SIZE - .5]], float); a = cv2.GaussianBlur(a, (0, 0), .45 * s / SIZE) if s > 1.1 * SIZE else a
    return cv2.warpAffine(a, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE if fill is None else cv2.BORDER_CONSTANT, borderValue=0)


def run(k, n):
    import torch; torch.set_num_threads(4 // n); cv2.setNumThreads(1); torch.set_flush_denormal(True)
    from . import matany
    segs = json.loads((WORK / "matte_plan.json").read_text()); jobs = []
    for g, S in enumerate(segs):
        for a, b in zip(S["keys"][:-1], S["keys"][1:]):
            fr = [i for i in S["frames"] if a <= i <= b]; jobs += [(g, fr, "fwd"), (g, fr[::-1], "bwd")]
        if S["frames"][0] < S["keys"][0]: jobs.append((g, [i for i in S["frames"] if i <= S["keys"][0]][::-1], "bwd"))
        if S["frames"][-1] > S["keys"][-1]: jobs.append((g, [i for i in S["frames"] if i >= S["keys"][-1]], "fwd"))
    jobs.sort(key=lambda j: -len(j[1])); jobs = jobs[k::n]; OUT.mkdir(exist_ok=True); core = matany.load(-1); t0 = time.time(); tot = sum(len(j[1]) + WARM for j in jobs); done = 0
    for g, fr, d in jobs:
        tag = lambda i: OUT / f"{i:04d}_{d}_{fr[0]:04d}.png"
        if all(tag(i).exists() for i in fr): done += len(fr) + WARM; continue
        C = segs[g]["crops"]; ims = {}
        def frames():
            for i in fr: v = cut(FL.view(i).astype(np.float32), PL.roi(i), C[str(i)]); yield np.clip(v + .5, 0, 255).astype(np.uint8)      # seabed flattened, as SAM saw it
        seed = (cut(MK.sam_mask(fr[0]), PL.roi(fr[0]), C[str(fr[0])], 0) > .5).astype(np.uint8) * 255
        matany.run(core, frames(), seed, n_warmup=WARM, on_frame=lambda j, al: cv2.imwrite(str(tag(fr[j])), al)); done += len(fr) + WARM
        print(f"[mat{k}] {d} {fr[0]}->{fr[-1]} ({len(fr)}) {(time.time() - t0) / done:.1f}s/step ETA {(time.time() - t0) / done * (tot - done) / 60:.0f} min", flush=True)
    print(f"[mat{k}] done {time.time() - t0:.0f}s", flush=True)


def finalize(i, S=None):
    """full-res alpha in ROI coordinates (float 0..1) and the frame's SAM mask"""
    sam = MK.sam_mask(i); r = PL.roi(i)
    if sam is None: return np.zeros((r[3] - r[1], r[2] - r[0]), np.float32), None
    g = luma(load16(WORK / "roi" / f"{i:04d}.png")).astype(np.float32); al = None
    if S is not None and str(i) in S["crops"]:
        fw, bw = sorted(OUT.glob(f"{i:04d}_fwd_*.png")), sorted(OUT.glob(f"{i:04d}_bwd_*.png")); acc = []
        for f in fw + bw: acc.append((abs(int(f.stem.split("_")[2]) - i), cv2.imread(str(f), 0).astype(np.float32) / 255))
        if acc:
            if any(d == 0 for d, _ in acc): acc = [q for q in acc if q[0] == 0]
            w = np.array([1 / (d + 1.0) for d, _ in acc]); m = sum(a * x for a, (_, x) in zip(w / w.sum(), acc)); c = S["crops"][str(i)]; s = c[2]; M = np.array([[SIZE / s, 0, (r[0] - c[0] + .5) * SIZE / s - .5], [0, SIZE / s, (r[1] - c[1] + .5) * SIZE / s - .5]], float)
            al = np.clip(cv2.warpAffine(m, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0), 0, 1)
    bh = np.ptp(np.nonzero(sam > .5)[0]); cell = max(1.0, bh * 1.3 / 288); cap = cv2.GaussianBlur(cv2.dilate((sam > .5).astype(np.uint8), MK.ELL(int(round(3 + cell * .5)))).astype(np.float32), (0, 0), 1.0 + .3 * cell)
    if al is None: al = np.clip(guided_filter(g, cv2.GaussianBlur((sam > .5).astype(np.float32), (0, 0), .6 * cell + .5), 4, 2e-4), 0, 1); al = np.clip((al - .5) * 1.25 + .5, 0, 1)
    b = sam > .5; lost = cv2.morphologyEx((b & (al < .5)).astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(2))                       # solid SAM pieces the matte lost: SAM shape with a guided edge
    if lost.any(): sg = np.clip((np.clip(guided_filter(g, cv2.GaussianBlur(b.astype(np.float32), (0, 0), .6 * cell + .5), 4, 2e-4), 0, 1) - .5) * 1.25 + .5, 0, 1); zn = cv2.GaussianBlur(cv2.dilate(lost, MK.ELL(5)).astype(np.float32), (0, 0), 1.5); al = al * (1 - zn) + np.maximum(al, sg) * zn
    rr = 3; band = cv2.dilate(((al > .02) & (al < .98)).astype(np.uint8), MK.ELL(5)) > 0; al = np.where(band, np.clip(guided_filter(g, al, rr, 1e-4), 0, 1), al); al = np.minimum(al, cap)
    d = cv2.distanceTransform(b.astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)      # the matte only shapes the edge: +-HOLD px around this frame's own SAM contour, never more
    return np.clip(np.minimum(np.maximum(al, np.clip((d - HOLD) / 1.5 + .5, 0, 1)), np.clip((d + HOLD) / 1.5 + .5, 0, 1)), 0, 1).astype(np.float32), sam


def final(k, n):
    cv2.setNumThreads(1); segs = json.loads((WORK / "matte_plan.json").read_text()) if (WORK / "matte_plan.json").exists() else []; (WORK / "matte_al").mkdir(exist_ok=True); rows = {}
    for i in (FR or PL.used())[k::n]:
        if not (WORK / "sam" / f"{i:04d}.npz").exists(): continue
        S = next((s for s in segs if str(i) in s["crops"]), None); al, sam = finalize(i, S); cv2.imwrite(str(WORK / "matte_al" / f"{i:04d}.png"), (al * 255 + .5).astype(np.uint8))
        if sam is not None: a, b = al > .5, sam > .5; rows[i] = dict(iou=float((a & b).sum() / max((a | b).sum(), 1)), area=int(a.sum()), sam=int(b.sum()), seg=S is not None)
    (WORK / f"alpha_qa_{k}.json").write_text(json.dumps(rows)); print("final", k, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", action="store_true"); ap.add_argument("--run", nargs=2, type=int); ap.add_argument("--final", nargs=2, type=int); ap.add_argument("--frames"); a = ap.parse_args(); FR = [int(v) for v in a.frames.split(",")] if a.frames else None
    if a.plan: plan()
    if a.run: run(*a.run)
    if a.final: final(*a.final)
