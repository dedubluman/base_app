"""MatAnyone 2 soft edges in one segment, t 0-20.2, on the used pictures. Keys = the best SAM masks about every 1 s of source time plus t 0.7,
16.4, 17.4 and 19.5; from every key the matte runs forward and backward past the middle to the next key, the two passes cross over there.
The network sees his body and the grip (the stick below the ring is an analytic tube, masks.py). alpha916.py limits the matte to the picture's
own SAM mask.   python -m pipeline.matte --plan | --run k n [--threads t] | --self a,b,c (test pictures, each one its own key)"""
import argparse, json, time
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from .common import *
from . import plan as PL, masks as MK, tested as TS
SEG = (0, 20.2, 1.0); EXTRA = [.7, 16.4, 17.4, 19.5]; AREA = 640_000; WARM = 4; LAP = 3; OUT = WORK / "matte"; F = PL.FPS


def quality(i):
    """agreement of the three SAM answers x detector score"""
    z = MK.load(i)
    if "det" not in z: return 0.0
    a = [z[k] > 127 for k in ("det", "ref", "un")]; I = np.logical_and.reduce(a).sum(); U = np.logical_or.reduce(a).sum(); return float(I / max(U, 1) * float(z["score"]))


def body_box(i, z=None):
    """box of his body in source px (own SAM mask without the stick below the grip ring), ring y"""
    z = z or MK.load(i)
    if "det" not in z: return None, None
    cb = z["cb"].astype(float); m = MK.clean((MK.combine(z) > .5).astype(np.float32)) > .5; f = WORK / "stick" / f"{i:04d}.json"; s = json.loads(f.read_text()) if f.exists() else MK.stick_fit(i, z); sx, sy = (cb[2] - cb[0]) / 288, (cb[3] - cb[1]) / 288
    if s:
        y = cb[1] + (np.arange(288) + .5)[:, None] * sy; x = cb[0] + (np.arange(288) + .5)[None] * sx; m &= ~((y > s["ring"] - 10) & (x > MK.edge_x(s, "left", y) - 45) & (x < MK.edge_x(s, "right", y) + 45)); n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = np.isin(lab, [k for k in range(1, n) if st[k, 4] > .01 * max(m.sum(), 1)])
    if not m.any(): return None, None
    ys, xs = np.nonzero(m); return [cb[0] + xs.min() * sx, cb[1] + ys.min() * sy, cb[0] + (xs.max() + 1) * sx, cb[1] + (ys.max() + 1) * sy], (s or {}).get("ring")


def cam_box(i, b):
    """x-range the crop has to keep: "elbow to watch". In the close-up (from t 17.3) the snorkel sticks out at the top and is not counted"""
    if i / F < 17.3: return b
    z = MK.load(i); cb = z["cb"].astype(float); P = MK.parts288(z); m = np.median(np.stack([z[k] for k in ("det", "ref", "un")]).astype(np.float32), 0) > 127; m |= np.maximum(P["skin"][0], P["bracelet"][0]) > .5; m &= np.maximum(P["snorkel"][0], P["snorkel mask"][0]) < .3; m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)); f = WORK / "stick" / f"{i:04d}.json"; ring = json.loads(f.read_text())["ring"] if f.exists() else 1900.
    m[cb[1] + (np.arange(288) + .5) * (cb[3] - cb[1]) / 288 > ring - 10] = 0; m = MK.clean(m.astype(np.float32)) > .5; xs = np.flatnonzero(m.sum(0) > 2); sx = (cb[2] - cb[0]) / 288; return [cb[0] + xs[0] * sx, b[1], cb[0] + (xs[-1] + 1) * sx, b[3]] if len(xs) else b


def region(b, ring):
    """what the network must see: body + grip, from the top edge of the source"""
    w = b[2] - b[0]; m = .07 * w + 30; return [max(b[0] - m, 0), 0., min(b[2] + m, PL.FW), min(max(b[3] + 90, (ring or b[3]) + 230), PL.FH)]


def net_size(R):
    """network input (h, w), multiples of 16, ~AREA px, aspect of the regions"""
    q = np.median([(r[3] - r[1]) / (r[2] - r[0]) for r in R]); q = float(np.clip(q, .8, 1.5)); w = int(round(np.sqrt(AREA / q) / 16)) * 16; return int(round(w * q / 16)) * 16, w


def fit_crop(r, hw):
    """region -> (x0, y0, source px per network px) with the aspect of the network"""
    s = max((r[3] - r[1]) / hw[0], (r[2] - r[0]) / hw[1]); return [(r[0] + r[2]) / 2 - s * hw[1] / 2, r[1], s]


def plan(seg=None):
    """seg = (a, b): only a stretch of the clip (early test); the boxes for the camera are written for the full segment only"""
    lo_, hi_ = seg or SEG[:2]; U = [i for i in PL.used() if lo_ * F <= i <= hi_ * F]; B = {}; ring = {}
    for i in U:
        b, g = body_box(i)
        if b is not None: B[i], ring[i] = b, g
    fr = sorted(B); Q = {i: quality(i) for i in fr}; seg or json.dump({str(i): cam_box(i, B[i]) for i in fr}, open(WORK / "boxes.json", "w")); R = np.array([region(B[i], ring[i]) for i in fr]); sm = R.copy()
    for a, b in ((0, .7), (.7, 16.3), (16.3, 17.45), (17.45, 19.4), (19.4, 20.4)):                           # smooth inside a stretch, never cutting him
        j = np.flatnonzero((np.array(fr) / F >= a) & (np.array(fr) / F < b))
        if len(j) > 3: sm[j, 0] = np.minimum(gaussian_filter1d(-maximum_filter1d(-R[j, 0], 5), 2, mode="nearest"), R[j, 0]); sm[j, 2] = np.maximum(gaussian_filter1d(maximum_filter1d(R[j, 2], 5), 2, mode="nearest"), R[j, 2]); sm[j, 3] = np.maximum(gaussian_filter1d(maximum_filter1d(R[j, 3], 5), 2, mode="nearest"), R[j, 3])
    want = sorted([k * SEG[2] for k in range(int(SEG[1] / SEG[2]) + 1)] + EXTRA + [SEG[1]] + list(seg or [])); want = [w for w in want if lo_ <= w <= hi_]; want = [w for w in want if w in EXTRA or min(abs(w - e) for e in EXTRA) > .35]; keys = []
    for w in want:
        lim = .12 if w in EXTRA else .3; c = [i for i in fr if abs(i / F - w) <= lim] or [min(fr, key=lambda i: abs(i / F - w))]; keys.append(max(c, key=lambda i: Q[i] - .15 * abs(i / F - w) / lim))
    keys = sorted(set(keys)); jobs = []
    for a, b in zip(keys[:-1], keys[1:]):
        s = [i for i in fr if a <= i <= b]; h = len(s) // 2; hw = net_size([sm[fr.index(i)] for i in s]); lap = min(LAP, max(len(s) - h - 1, 0), h)
        jobs.append(dict(size=hw, frames=s[:h + lap + 1])); jobs.append(dict(size=hw, frames=s[::-1][:len(s) - h + lap]))
    if fr[0] < keys[0]: s = [i for i in fr if i <= keys[0]][::-1]; jobs.append(dict(size=net_size([sm[fr.index(i)] for i in s]), frames=s))
    if fr[-1] > keys[-1]: s = [i for i in fr if i >= keys[-1]]; jobs.append(dict(size=net_size([sm[fr.index(i)] for i in s]), frames=s))
    json.dump(dict(frames=fr, keys=keys, regions={str(i): sm[j].tolist() for j, i in enumerate(fr)}, jobs=jobs, q={str(i): round(Q[i], 3) for i in fr}), open(WORK / "matte_plan.json", "w"))
    n = sum(len(j["frames"]) + WARM + 1 for j in jobs); cov = set(i for j in jobs for i in j["frames"]); print(f"{len(fr)} pictures, {len(keys)} keys, {len(jobs)} runs, {n} steps; not covered {sorted(set(fr) - cov)} | keys (t, quality)", [(round(k / F, 2), round(Q[k], 2)) for k in keys], "| quality < .8:", [(i, round(Q[i], 2)) for i in fr if Q[i] < .8][:40])


def net_image(i, crop, hw, lh):
    r = PL.roi(i); c = load16(WORK / "roi" / f"{i:04d}.png"); x, y, s = crop[0] - r[0], crop[1] - r[1], crop[2]; M = np.array([[s, 0, x + .5 * s - .5], [0, s, y + .5 * s - .5]], float); c = cv2.GaussianBlur(c, (0, 0), .42 * np.sqrt(max(s * s - 1, .01)))
    c = cv2.warpAffine(c, M, (hw[1], hw[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); lo, hi = lh; return np.clip((np.clip((c - lo) / (hi - lo), 0, 1) ** .8) * 255 + .5, 0, 255).astype(np.uint8)


def net_seed(i, crop, hw):
    """own SAM mask (diver + stick) on the network grid"""
    r = PL.roi(i); m = MK.sam_mask(i); x, y, s = crop[0] - r[0], crop[1] - r[1], crop[2]; M = np.array([[s, 0, x + .5 * s - .5], [0, s, y + .5 * s - .5]], float); return (cv2.warpAffine(cv2.GaussianBlur(m, (0, 0), .4 * s), M, (hw[1], hw[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > .5).astype(np.uint8) * 255


def levels(fr):
    """black and white point per picture, smoothed along the run"""
    st = np.array([np.concatenate([np.percentile((np.load(WORK / "px" / f"{i:04d}.npy")[::8, ::8] / 65535.).reshape(-1, 3), q, axis=0) for q in (1, 99.5)]) for i in fr]); st = gaussian_filter1d(st, 4, axis=0, mode="nearest") if len(fr) > 1 else st; return {i: (.7 * s[:3], np.maximum(s[3:], .7 * s[:3] + .15)) for i, s in zip(fr, st)}


def run(k, n, th, own=None):
    import torch; torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True)
    from . import matany
    OUT.mkdir(exist_ok=True); jobs = []
    if own:
        for i in own: b, g = body_box(i); R = region(b, g); jobs.append((i, "self", net_size([R]), [i], {i: R}))
    else:
        P = json.loads((WORK / "matte_plan.json").read_text()); jobs = [(j["frames"][0], "fwd" if j["frames"][-1] >= j["frames"][0] else "bwd", tuple(j["size"]), j["frames"], {i: P["regions"][str(i)] for i in j["frames"]}) for j in P["jobs"]]; jobs.sort(key=lambda j: -len(j[3])); jobs = jobs[k::n]
    core = matany.load(-1); t0 = time.time(); tot = sum(len(j[3]) + WARM + 1 for j in jobs); done = did = 0
    for key, d, hw, fr, R in jobs:
        tag = lambda i: OUT / f"{i:04d}_{d}_{key:04d}.npz"
        if all(tag(i).exists() for i in fr): done += len(fr) + WARM + 1; continue
        C = {i: fit_crop(R[i], hw) for i in fr}; LH = levels(fr); t1 = time.time()
        matany.run(matany.fresh(core), (net_image(i, C[i], hw, LH[i]) for i in fr), net_seed(fr[0], C[fr[0]], hw), n_warmup=WARM, on_frame=lambda j, al: np.savez_compressed(tag(fr[j]), a=al, crop=np.array(C[fr[j]]))); done += len(fr) + WARM + 1; did += len(fr) + WARM + 1
        print(f"[mat{k}] {d} {fr[0]}->{fr[-1]} ({len(fr)}) {hw} {(time.time() - t0) / did:.1f}s/step ETA {(time.time() - t0) / did * (tot - done) / 60:.0f} min", flush=True)
    print(f"[mat{k}] done {time.time() - t0:.0f}s", flush=True)


_jobs = {}


def matte(i):
    """[(weight, matte 0..1, crop)] of a picture. Where the forward and the backward run overlap they cross over linearly; [] if there is none"""
    if not _jobs and (WORK / "matte_plan.json").exists(): _jobs.update({("fwd" if j["frames"][-1] >= j["frames"][0] else "bwd", j["frames"][0]): j["frames"] for j in json.loads((WORK / "matte_plan.json").read_text())["jobs"]})
    fs = sorted(OUT.glob(f"{i:04d}_*.npz")); fb = [f for f in fs if "_self_" not in f.name] or fs; o = []
    for f in fb:
        _, d, key = f.stem.split("_"); fr = _jobs.get((d, int(key)))
        if d != "self" and (fr is None or i not in fr): continue                                         # left over from an older plan
        z = np.load(f); o.append((1. if d == "self" else float(len(fr) - fr.index(i)), z["a"].astype(np.float32) / 255, z["crop"]))
    w = sum(q[0] for q in o); return [(q[0] / w, q[1], q[2]) for q in o]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", action="store_true"); ap.add_argument("--seg", nargs=2, type=float); ap.add_argument("--run", nargs=2, type=int); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--self"); a = ap.parse_args()
    if a.plan: plan(a.seg)
    if a.run: run(*a.run, a.threads)
    if a.self: run(0, 1, a.threads, [int(v) for v in a.self.split(",")])
