"""Doubtful places of the flattened-view masks -> clicks -> SAM decides again on the same frame.
  --find : (a) pieces that come or go between neighbouring frames, (b) even ground enclosed by the mask, (c) clear differences to the plate outside it.  Only a proposal where to click and with which sign.
  --run k n : SAM's refinement with these clicks; accepted if the clicked place follows and the rest of the mask stays.                        python -m pipeline.flatclick --dir sam_new ..."""
import argparse, json, time
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK, edge as ED, sam_flat as FL
rd = lambda d, i: cv2.imread(str(WORK / d / f"{i:04d}.png"), 0).astype(np.float32) / 255
hd = lambda d, i: (rd(d, i) > .5).astype(np.float32)
g = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s); D_ = "sam_new"; MG = .10; opn = lambda q, r: cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(r)); comp = lambda q: cv2.connectedComponentsWithStats(q.astype(np.uint8))


def diff(i):
    """smoothed difference to the plate (Lab length), where it looks like skin or gear, and where the plate is known"""
    from .bglook import lab
    P, k = ED.plate_rgb(i); D = lab(load16(WORK / "roi" / f"{i:04d}.png")) - lab(P); D = np.dstack([g(D[..., c], 2.5) for c in range(3)]); return np.sqrt((D * D).sum(-1)), ((D[..., 2] > .8) & (np.sqrt((D[..., 1:] ** 2).sum(-1)) > 1.8)) | (D[..., 0] < -6), k


def deep(q, r): d = cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5); k = np.unravel_index(int(d.argmax()), d.shape); return [int(k[1] + r[0]), int(k[0] + r[1]), round(float(d[k]), 1)]


def find(c):
    cv2.setNumThreads(1); U = PL.used(); i = U[c]; m = hd(D_, i); b = m > .5; e, ch, k = diff(i); r = PL.roi(i); out = []; di = cv2.distanceTransform(b.astype(np.uint8), cv2.DIST_L2, 5); do = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    n, lb, st, _ = comp(opn(b & k & (e < .9) & (di > 2), 5))                                                             # even ground inside him
    for t in range(1, n):
        if st[t, 4] >= 350: out.append([-1, *deep(lb == t, r), int(st[t, 4]), "ground inside"])
    n, lb, st, _ = comp(opn(~b & k & ch & (e > 2.2) & (do > 5) & (do < 120), 4))                                   # him outside the mask (warmer than the sand or as dark as his gear: neither his soft shadow nor the blue glow of the shorts)
    for t in range(1, n):
        if st[t, 4] >= 200 and do[lb == t].max() > 13: out.append([1, *deep(lb == t, r), int(st[t, 4]), "him outside"])
    for w in (-1, 1):
        if not 0 <= c + w < len(U) or abs(U[c + w] - i) > 2: continue
        j = U[c + w]; X, Y, _ = ED.drift(i, j, di > 4, np.s_[0:b.shape[0], 0:b.shape[1]]); a = cv2.remap(hd(D_, j), X, Y, cv2.INTER_LINEAR)
        for s, q in ((-1, m - a), (1, a - m)):                                                                              # has it, neighbour not -> maybe too much; the other way round -> maybe lost
            n, lb, st, _ = comp(opn(q > .5, 4))
            for t in range(1, n):
                z = lb == t
                if st[t, 4] < 300 or (z & k).sum() < .5 * st[t, 4]: continue
                v = float(np.median(e[z & k])); 
                if (s < 0 and v < 1.4) or (s > 0 and v > 2.0 and ch[z].mean() > .5): out.append([s, *deep(z, r), int(st[t, 4]), f"differs from f{j}, {v:.1f}"])
    o = []
    for p in sorted(out, key=lambda p: -p[4]):
        if all(np.hypot(p[1] - q[1], p[2] - q[2]) > 22 for q in o): o.append(p)
    return i, o[:6]


def run(k, n, th, F):
    import torch; from . import sam_frames as SF
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); S = SF.Sam(); t0 = time.time(); C = json.loads((WORK / "flatclick.json").read_text()); C = {i: v for i, v in C.items() if not F or int(i) in F}
    for c, i in enumerate(sorted(C, key=int)[k::n]):
        L = C[i]; i = int(i); r = PL.roi(i); cur = rd(D_, i); b0 = cur > .5; ys, xs = np.nonzero(b0); b = np.array([xs.min() + r[0] - 15, ys.min() + r[1] - 15, xs.max() + r[0] + 15, ys.max() + r[1] + 15], float)
        for s, x, y, *_ in L:
            if s > 0: b = np.array([min(b[0], x - 40), min(b[1], y - 40), max(b[2], x + 40), max(b[3], y + 40)])
        v = FL.view(i); cb = SF.crop_box(b, i, MG); W, H = cb[2] - cb[0], cb[3] - cb[1]; S.image(v[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]); N = lambda x, y: (float((x - cb[0]) / W), float((y - cb[1]) / H)); nb = (*N(b[0], b[1]), *N(b[2], b[3]))
        p = cv2.resize(cur[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]], (288, 288), interpolation=cv2.INTER_AREA); lg = np.log(np.clip(p, 1e-3, 1 - 1e-3) / np.clip(1 - p, 1e-3, 1)); core = SF.core_points(p, 4); done = [""] * len(L); P, Q = [N(q[1], q[2]) for q in L if q[0] > 0], [N(q[1], q[2]) for q in L if q[0] < 0]
        T = [("mask", (lg, core + P, Q)), ("points", (None, core + P, Q, nb))] + [(f"one{t}", (lg, core + ([N(q[1], q[2])] if q[0] > 0 else []), [N(q[1], q[2])] if q[0] < 0 else [])) for t, q in enumerate(L) if len(L) > 1]
        for nm, a in T:
            if all(done): break
            z = MK.to_roi(SF.sig(S.refine(*a)[0]) * 255, cb, i)
            for t, (s, x, y, rad, A, *_) in enumerate(L):
                if done[t] or (nm.startswith("one") and nm != f"one{t}"): continue
                core_ = np.zeros(b0.shape, np.uint8); cv2.circle(core_, (int(x - r[0]), int(y - r[1])), int(max(.7 * rad, 3)), 1, -1); hit = float((z[core_ > 0] > .5).mean())
                if (hit < .75) if s > 0 else (hit > .25): continue
                n_, lb, st, _ = comp(((z > .5) & (cur <= .5)) if s > 0 else ((z <= .5) & (cur > .5))); t_ = np.unique(lb[core_ > 0]); t_ = t_[t_ > 0]; ch = np.isin(lb, t_)
                if not len(t_) or ch.sum() > 3 * A + 1500: continue
                far = cv2.dilate(ch.astype(np.uint8), MK.ELL(6)) == 0; same = ((z > .5) & (cur > .5) & far).sum() / max((((z > .5) | (cur > .5)) & far).sum(), 1)
                if same < .93: continue
                zone = cv2.dilate(ch.astype(np.uint8), MK.ELL(3)) > 0; cur = np.where(zone, np.maximum(cur, z) if s > 0 else np.minimum(cur, z), cur); done[t] = f"{nm} {int(ch.sum())}px"
        cv2.imwrite(str(WORK / D_ / f"{i:04d}.png"), (np.clip(cur, 0, 1) * 255 + .5).astype(np.uint8)); print(f"[clk{k}] {c + 1}/{len(sorted(C)[k::n])} f{i}", [(q[0], q[1], q[2], q[4], q[5], d or "-") for q, d in zip(L, done)], f"{(time.time() - t0) / (c + 1):.0f}s/frame", flush=True)
    print(f"[clk{k}] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="sam_new"); ap.add_argument("--margin", type=float, default=.10); ap.add_argument("--find", action="store_true"); ap.add_argument("--of", type=int, default=4); ap.add_argument("--run", nargs=2, type=int); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--frames"); a = ap.parse_args(); D_ = a.dir; MG = a.margin
    if a.find:
        U = PL.used(); have = [c for c in range(len(U)) if all((WORK / D_ / f"{U[k]:04d}.png").exists() for k in (max(c - 1, 0), c, min(c + 1, len(U) - 1)))]
        with Pool(a.of) as P: R = {i: o for i, o in P.map(find, have, chunksize=4) if o}
        (WORK / "flatclick.json").write_text(json.dumps(R)); v = [q for o in R.values() for q in o]; print(f"{len(have)} frames looked at, {len(R)} with clicks:", {t: sum(q[5].split()[0] == t and q[0] == s for q in v) for t in ("ground", "him", "differs") for s in (1,)}, "| too much", sum(q[0] < 0 for q in v), "lost", sum(q[0] > 0 for q in v))
    if a.run: run(*a.run, a.threads, {int(v) for v in a.frames.split(",")} if a.frames else None)
