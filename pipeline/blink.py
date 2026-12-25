"""Single-frame blinks of the final alpha in the slow and 1x sections: solid blobs present in one frame but in neither flow-warped neighbour
("extra"), or present in both neighbours but not in the frame ("missing").   python -m pipeline.blink --of n [--min px]"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK, qa_masks as Q


def warp_to(i, j):
    """alpha of frame j on the ROI grid of frame i (camera shift by ROI offset, the rest by optical flow)"""
    g = [luma(load16(WORK / "roi" / f"{k:04d}.png")).astype(np.float32) for k in (i, j)]; ri, rj = PL.roi(i), PL.roi(j); H, W = g[0].shape; M = np.array([[1, 0, ri[0] - rj[0]], [0, 1, ri[1] - rj[1]]], float); wr = lambda a: cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    b = wr(g[1]); m = wr(cv2.imread(str(WORK / "alpha" / f"{j:04d}.png"), 0).astype(np.float32) / 255); lo, hi = np.percentile(g[0], [1, 99]); u = [(np.clip((cv2.GaussianBlur(v, (0, 0), 1.0) - lo) / max(hi - lo, .02), 0, 1) * 255).astype(np.uint8) for v in (g[0], b)]
    s = min(1.0, 900 / max(H, W)); u = [cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for v in u]; f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(*u, None); f = cv2.resize(f, (W, H)) / s; X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); return cv2.remap(m, X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def one(a):
    i, p, n, mn = a; cv2.setNumThreads(1); al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255
    if (al > .5).sum() < 3000: return i, []
    A, B = warp_to(i, p), warp_to(i, n); O = []; r = PL.roi(i)
    for nm, q in (("extra", (al > .6) & (np.maximum(A, B) < .4)), ("missing", (al < .4) & (np.minimum(A, B) > .6))):
        q = cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(4)); c, lab, st, ce = cv2.connectedComponentsWithStats(q); O += [(nm, int(st[k, 4]), int(ce[k, 0] + r[0]), int(ce[k, 1] + r[1])) for k in range(1, c) if st[k, 4] >= mn]
    return i, O


ALP = lambda i: WORK / "alpha" / f"{i:04d}.png"
save = lambda i, a: cv2.imwrite(str(ALP(i)), (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))


def fins(rng):
    """shoe pieces that the frame's own SAM shoe mask contains, its alpha lacks and a neighbour's (warped) alpha confirms; forward, then backward"""
    cv2.setNumThreads(1); U = [i for i in PL.used() if rng[0] <= i <= rng[1]]; done = {}
    for order in (range(1, len(U)), range(len(U) - 2, -1, -1)):
        for k in order:
            i, j = U[k], U[k - 1] if order.step > 0 else U[k + 1]; al = cv2.imread(str(ALP(i)), 0).astype(np.float32) / 255; m, sc = MK.parts(i)["shoe"]
            if m is None or np.max(sc, initial=0) < .45: continue
            q = cv2.morphologyEx(((m > .5) & (al < .5)).astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(3)); c, lab, st, _ = cv2.connectedComponentsWithStats(q); big = [t for t in range(1, c) if st[t, 4] >= 120]
            if not big: continue
            w = warp_to(i, j); keep = np.isin(lab, [t for t in big if (w[lab == t] > .5).mean() > .5])
            if not keep.any(): continue
            g = luma(load16(WORK / "roi" / f"{i:04d}.png")).astype(np.float32); f = np.clip(guided_filter(g, cv2.GaussianBlur(cv2.dilate(keep.astype(np.uint8), MK.ELL(2)).astype(np.float32), (0, 0), 1.0), 3, 2e-4), 0, 1); save(i, np.maximum(al, f)); done[i] = done.get(i, 0) + int(keep.sum())
    return done


def clicks(todo, th):
    """todo {frame: [[+1 | -1, x, y, area], ...]} in source px: SAM on the frame itself with a click on the lost / wrong piece; only the piece changes"""
    import torch; from . import sam_frames as SF, matte as MT; torch.set_num_threads(th); torch.set_flush_denormal(True); S = SF.Sam(); segs = json.loads((WORK / "matte_plan.json").read_text()); line = json.loads((WORK / "line.json").read_text()); R = {}
    for i, L in todo.items():
        i = int(i); r = PL.roi(i); cur = MK.sam_mask(i).astype(np.float32); al = cv2.imread(str(ALP(i)), 0).astype(np.float32) / 255; ys, xs = np.nonzero(cur > .5); b = np.array([xs.min() + r[0], ys.min() + r[1], xs.max() + r[0], ys.max() + r[1]], float); open_ = [tuple(p) for p in L]; roi = load16(WORK / "roi" / f"{i:04d}.png")
        for mg in (.30, .15, .50):
            if not open_: break
            cb = SF.crop_box(b, i, mg); im = SF.stretch(roi[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]); S.image(im); n = lambda x, y: (float((x - cb[0]) / (cb[2] - cb[0])), float((y - cb[1]) / (cb[3] - cb[1]))); nb = [float(np.clip(v, 0, 1)) for v in (*n(b[0], b[1]), *n(b[2], b[3]))]; lg, _, _, _ = S.person(nb)
            if lg is None: continue
            pr = SF.sig(lg); neg = SF.neg_points(im, pr, cb, i); P, N = [n(x, y) for s, x, y, _ in open_ if s > 0], [n(x, y) for s, x, y, _ in open_ if s < 0]
            for nm, a in (("mask+click", (lg, SF.core_points(pr) + P, neg + N)), ("clicks", (None, SF.core_points(pr, 4) + P, neg + N, nb))):
                m = MK.to_roi(SF.sig(S.refine(*a)[0]) * 255, cb, i); far = np.ones_like(m, bool); left = []
                for s, x, y, A in open_: cv2.circle(z := np.zeros(m.shape, np.uint8), (int(x - r[0]), int(y - r[1])), int(1.6 * np.sqrt(A / np.pi) + 6), 1, -1); far &= z == 0
                same = ((m > .5) & (cur > .5) & far).sum() / max((((m > .5) | (cur > .5)) & far).sum(), 1)
                for s, x, y, A in open_:
                    q = (int(x - r[0]), int(y - r[1])); core, zone = (cv2.circle(np.zeros(m.shape, np.uint8), q, int(v), 1, -1) > 0 for v in (.8 * np.sqrt(A / np.pi), 1.6 * np.sqrt(A / np.pi) + 6)); hit = float((m[core] > .5).mean()); ok = same > .85 and (hit > .7 if s > 0 else hit < .3); R.setdefault(i, []).append((s, x, y, nm, mg, round(hit, 2), round(float(same), 3), ok))
                    if ok: cur = np.where(zone, np.maximum(cur, m) if s > 0 else np.minimum(cur, m), cur)
                    else: left.append((s, x, y, A))
                open_ = left
                if not open_: break
        (WORK / "sam_fix").mkdir(exist_ok=True); cv2.imwrite(str(WORK / "sam_fix" / f"{i:04d}.png"), (np.clip(cur, 0, 1) * 255 + .5).astype(np.uint8)); new = MT.finalize(i, next((s for s in segs if str(i) in s["crops"]), None))[0]
        for s, x, y, A in L:
            zone = cv2.GaussianBlur(cv2.circle(np.zeros(cur.shape, np.uint8), (int(x - r[0]), int(y - r[1])), int(1.6 * np.sqrt(A / np.pi) + 6), 1, -1).astype(np.float32), (0, 0), 2); core = cv2.circle(np.zeros(cur.shape, np.uint8), (int(x - r[0]), int(y - r[1])), int(.8 * np.sqrt(A / np.pi)), 1, -1) > 0; v = new
            if s > 0 and (new[core] > .5).mean() < .6: g = luma(roi).astype(np.float32); v = np.clip(guided_filter(g, cv2.GaussianBlur((cur > .5).astype(np.float32), (0, 0), 1.0), 3, 2e-4), 0, 1)                # the matte lost it too: SAM piece with a guided edge
            al = al * (1 - zone) + (np.maximum(al, v) if s > 0 else np.minimum(al, v)) * zone; R[i].append(("alpha over the piece", round(float((al[core] > .5).mean()), 2)))
        save(i, al)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--of", type=int, default=4); ap.add_argument("--min", type=int, default=160); ap.add_argument("--fins", help="a-b,c-d frame runs"); ap.add_argument("--clicks", help="json file"); ap.add_argument("--frames", help="only these"); ap.add_argument("--all", action="store_true", help="fast sections too (pieces >= 2.5 x --min)"); a = ap.parse_args(); rng = [tuple(int(v) for v in x.split("-")) for x in a.fins.split(",")] if a.fins else []
    if a.fins:
        with Pool(min(a.of, len(rng))) as P: [print("fins", r, d) for r, d in zip(rng, P.map(fins, rng))]
    if a.clicks: [print("click", i, v) for i, v in clicks(json.loads(open(a.clicks).read()), a.of).items()]
    if a.fins or a.clicks: raise SystemExit
    slow = lambda i: any(x <= i / PL.FPS <= y for x, y in Q.SLOW); U = PL.used(); J = [(i, U[k - 1], U[k + 1], a.min if slow(i) else int(2.5 * a.min)) for k, i in enumerate(U) if 0 < k < len(U) - 1 and (a.all or slow(i)) and (not a.frames or i in {int(v) for v in a.frames.split(",")})]
    with Pool(a.of) as P: R = dict(P.imap_unordered(one, J, chunksize=4))
    R = {i: R[i] for i in sorted(R) if R[i]}; (WORK / "blink.json").write_text(json.dumps(R)); print(f"{len(J)} frames, {len(R)} with a blink >= {a.min} source px"); [print("  ", i, f"t{i / PL.FPS:.2f}", o) for i, o in R.items()]
