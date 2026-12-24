"""Re-prompt the frames that failed the mask QA, up to 3 rounds; every candidate is a fresh SAM pass on that frame itself (never a copied mask).
Neighbours only tell WHERE to click: positive points where the flow-warped neighbours expect the diver and this frame lost him, negative points where
this frame has a blob nobody else sees.  A candidate is kept only if it agrees better with the neighbours.  -> work/sam_fix/NNNN.png
   python -m pipeline.sam_fix k n [--threads t] [--frames a,b]"""
import argparse, json, time
import numpy as np, cv2, torch
from .common import *
from . import plan as PL, masks as MK, sam_frames as SF, qa_masks as QA
ROUNDS = [dict(margin=.30, graded=True), dict(margin=.50, graded=True), dict(margin=.15, graded=False)]


def warped(i, js):
    """neighbour masks warped into frame i (ROI coordinates), mean of the available ones"""
    out = []; r = PL.roi(i)
    for j in js:
        q = QA.mask(j, "sam")
        if q is None: continue
        e = QA.ext(q, j); w = [e[0] - 120, e[1] - 120, e[2] + 120, e[3] + 120]; sc = min(1.0, 640 / max(w[2] - w[0], w[3] - w[1])); g0, _ = QA.view(i, np.zeros((r[3] - r[1], r[2] - r[0]), np.float32), w, sc); g1, m1 = QA.view(j, q, w, sc)
        d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g0, g1, None); X, Y = np.meshgrid(np.arange(g0.shape[1], dtype=np.float32), np.arange(g0.shape[0], dtype=np.float32)); mw = cv2.remap(m1.astype(np.float32), X + d[..., 0], Y + d[..., 1], cv2.INTER_LINEAR)
        M = np.array([[sc, 0, (r[0] - w[0]) * sc], [0, sc, (r[1] - w[1]) * sc]], float); out.append(cv2.warpAffine(mw, M, (r[2] - r[0], r[3] - r[1]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
    return np.mean(out, 0) if out else None


iou = lambda a, b: float(((a > .5) & (b > .5)).sum() / max(((a > .5) | (b > .5)).sum(), 1))


def blobs(m, cb, r, n=3, rad=3):
    """centres of the largest solid blobs, normalised to the crop"""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(rad)); d = cv2.distanceTransform(m, cv2.DIST_L2, 5); P = []
    for _ in range(n):
        q = np.unravel_index(int(d.argmax()), d.shape)
        if d[q] < rad: break
        x, y = (q[1] + r[0] - cb[0]) / (cb[2] - cb[0]), (q[0] + r[1] - cb[1]) / (cb[3] - cb[1]); cv2.circle(d, (int(q[1]), int(q[0])), int(3 * d[q] + 6), 0, -1)
        if 0 < x < 1 and 0 < y < 1: P.append((float(x), float(y)))
    return P


def main(k, n, th, frames):
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); (WORK / "sam_fix").mkdir(exist_ok=True); U = PL.used(); q = json.loads((WORK / "qa_sam.json").read_text()); todo = (frames or [int(i) for i in q["flags"]])[k::n]; bad = {int(i) for i in q["flags"]}
    line = json.loads((WORK / "line.json").read_text()); S = SF.Sam() if todo else None; log = {}; t0 = time.time()
    for c, i in enumerate(todo):
        p = U.index(i); js = [j for j in U[max(0, p - 4):p + 5] if j != i and abs(j - i) <= 8]; good = sorted([j for j in js if j not in bad], key=lambda j: abs(j - i))[:2] or sorted(js, key=lambda j: abs(j - i))[:2]; W = warped(i, good); r = PL.roi(i); cur = MK.sam_mask(i)
        if W is None or (W > .5).sum() < 300: continue
        cur = np.zeros_like(W) if cur is None else cur; best, s0 = cur, iou(cur, W); s1 = s0; ys, xs = np.nonzero(W > .5); b = np.array([xs.min() + r[0], ys.min() + r[1], xs.max() + r[0], ys.max() + r[1]], float); tag = "kept"
        for rd, v in enumerate(ROUNDS):
            if s1 > .92: break
            roi = load16(WORK / "roi" / f"{i:04d}.png"); cb = SF.crop_box(b, i, v["margin"]); S.image(SF.view(roi[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]], cb, i, v["graded"]))
            nb = [float(np.clip(z, 0, 1)) for z in ((b[0] - cb[0]) / (cb[2] - cb[0]), (b[1] - cb[1]) / (cb[3] - cb[1]), (b[2] - cb[0]) / (cb[2] - cb[0]), (b[3] - cb[1]) / (cb[3] - cb[1]))]; lg, sc, _, kind = S.person(nb)
            if lg is None: continue
            pr = SF.sig(lg); neg = SF.neg_points(np.zeros((8, 8, 3), np.uint8) + 128, pr, cb, i, float(line.get(str(i), 0)) * PL.FH); full = MK.to_roi(pr * 255, cb, i); lost, extra = (W > .6) & (full < .5), (full > .5) & (cv2.dilate((W > .1).astype(np.uint8), MK.ELL(9)) == 0); lr, io, _ = S.refine(lg, SF.core_points(pr) + blobs(lost, cb, r), neg + blobs(extra, cb, r)); a = [pr, SF.sig(lr)]; lu, iu, _ = S.refine(None, SF.core_points(pr, 4) + blobs(lost, cb, r), neg + blobs(extra, cb, r), nb); a.append(SF.sig(lu))
            for nm, m in (("consensus", np.median(np.stack(a), 0)), ("refined", a[1]), ("points", a[2])):
                m = MK.clean(MK.to_roi(m * 255, cb, i)); s = iou(m, W)
                if s > s1 + .01: best, s1, tag = m, s, f"round {rd + 1} {nm}"
        if tag != "kept": cv2.imwrite(str(WORK / "sam_fix" / f"{i:04d}.png"), (np.clip(best, 0, 1) * 255 + .5).astype(np.uint8))
        log[i] = (round(s0, 3), round(s1, 3), tag); print(f"[fix{k}] {c + 1}/{len(todo)} f{i} {s0:.3f} -> {s1:.3f} {tag} ({(time.time() - t0) / (c + 1):.0f}s/frame)", flush=True)
    (WORK / f"sam_fix_{k}.json").write_text(json.dumps(log)); print(f"[fix{k}] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--frames"); a = ap.parse_args(); main(a.k, a.n, a.threads, [int(x) for x in a.frames.split(",")] if a.frames else None)
