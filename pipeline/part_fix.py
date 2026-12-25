"""Re-prompt body parts that SAM's text prompt missed for a frame although the frames around it have them (slow and 1x sections):
the interactive decoder gets a box + points on THAT frame; neighbours only say where to click.  -> work/sam_fix/NNNN_parts.npz
   python -m pipeline.part_fix --list | k n [--threads t]"""
import argparse, json, time
import numpy as np, cv2, torch
from .common import *
from . import plan as PL, masks as MK, qa_masks as QA, gear as GR
from .sam_fix import blobs
PART = ["shorts", "fin", "hair"]; SEC = [(4.2, 9.4), (13.8, 16.5), (24.9, 31.3)]; FIX = WORK / "sam_fix"


def table():
    """per frame and part: (score, share of the diver area)"""
    p = WORK / "part_table.json"; T = {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}
    for i in PL.used():
        if i in T or not any(a <= i / PL.FPS <= b for a, b in SEC) or not (WORK / "sam" / f"{i:04d}.npz").exists(): continue
        z = MK.load(i)
        if "det" not in z: continue
        c = MK.combine(z) > 127; A = max(c.sum(), 1); T[i] = {n: (float(np.max(z[f"s{MK.PARTS.index(n)}"], initial=0)), float(((z[f"p{MK.PARTS.index(n)}"] > 127) & c).sum() / A)) for n in PART}
    p.write_text(json.dumps(T)); return T


def gaps(T):
    U = sorted(T); J = {}
    for i in U:
        for n in PART:
            nb = [j for j in U if j != i and abs(j - i) <= 6]; ok = lambda j: T[j][n][0] >= GR.MINS[n] and T[j][n][1] > .015; good = [j for j in nb if ok(j)]
            if len(good) < max(2, .5 * len(nb)): continue
            m = np.median([T[j][n][1] for j in good])
            if m > .02 and (not ok(i) or T[i][n][1] < .62 * m): J.setdefault(i, []).append((n, sorted(good, key=lambda j: abs(j - i))[:2]))
    return J


def warp_part(i, j, n):
    """part mask of frame j moved into frame i by optical flow (only used to place the clicks)"""
    z = MK.load(j); pm = MK.parts(j, z)[n][0]; q = MK.sam_mask(j, z); e = QA.ext(q, j); r = PL.roi(i); w = [e[0] - 120, e[1] - 120, e[2] + 120, e[3] + 120]; sc = min(1.0, 640 / max(w[2] - w[0], w[3] - w[1])); g0, _ = QA.view(i, np.zeros((r[3] - r[1], r[2] - r[0]), np.float32), w, sc); g1, m1 = QA.view(j, pm, w, sc)
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g0, g1, None); X, Y = np.meshgrid(np.arange(g0.shape[1], dtype=np.float32), np.arange(g0.shape[0], dtype=np.float32)); mw = cv2.remap(m1.astype(np.float32), X + d[..., 0], Y + d[..., 1], cv2.INTER_LINEAR); M = np.array([[sc, 0, (r[0] - w[0]) * sc], [0, sc, (r[1] - w[1]) * sc]], float); return cv2.warpAffine(mw, M, (r[2] - r[0], r[3] - r[1]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def main(k, n, th):
    from . import sam_frames as SF
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); FIX.mkdir(exist_ok=True); J = gaps(table()); todo = sorted(J)[k::n]; S = SF.Sam() if todo else None; t0 = time.time(); done = 0
    for i in todo:
        out = FIX / f"{i:04d}_parts.npz"
        if out.exists(): continue
        z = MK.load(i); cb = z["cb"]; r = PL.roi(i); S.image(SF.view(load16(WORK / "roi" / f"{i:04d}.png")[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]], cb, i, i < SF.GRADED * PL.FPS)); sm = MK.sam_mask(i, z); O = {}; s = ""
        for name, js in J[i]:
            W = np.mean([warp_part(i, j, name) for j in js], 0) * (sm > .5); m = (W > .45).astype(np.uint8); c, lab, st, _ = cv2.connectedComponentsWithStats(m); acc = np.zeros((288, 288), np.float32); others = cv2.erode(((sm > .7) & (cv2.dilate(m, MK.ELL(12)) == 0)).astype(np.uint8), MK.ELL(3)); neg = blobs(others, cb, r, 3, 4)
            for q in range(1, c):
                if st[q, 4] < .12 * m.sum() or st[q, 4] < 60: continue
                B = (lab == q).astype(np.uint8); x, y, w, h = st[q, :4]; nb = [float(np.clip(v, 0, 1)) for v in ((x + r[0] - cb[0]) / (cb[2] - cb[0]), (y + r[1] - cb[1]) / (cb[3] - cb[1]), (x + w + r[0] - cb[0]) / (cb[2] - cb[0]), (y + h + r[1] - cb[1]) / (cb[3] - cb[1]))]; lg, io, _ = S.refine(None, blobs(B, cb, r, 2, 1), neg, nb); acc = np.maximum(acc, SF.sig(lg))
            full = MK.to_roi(acc * 255, cb, i) > .5; u = float((full & (m > 0)).sum() / max((full | (m > 0)).sum(), 1)); s += f" {name} IoU {u:.2f}"
            if u > .5: kk = MK.PARTS.index(name); O[f"p{kk}"] = np.maximum((acc * 255 + .5).astype(np.uint8), z[f"p{kk}"] if len(z[f"s{kk}"]) and np.max(z[f"s{kk}"]) >= GR.MINS[name] else 0); O[f"s{kk}"] = np.array([.6], np.float32)
        np.savez_compressed(out, **O); done += 1; print(f"[part{k}] {done}/{len(todo)} f{i}{s} {(time.time() - t0) / done:.0f}s/frame", flush=True)
    print(f"[part{k}] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int, nargs="?", default=0); ap.add_argument("n", type=int, nargs="?", default=1); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--list", action="store_true"); a = ap.parse_args()
    if a.list: J = gaps(table()); print(len(J), "frames with a missing part:", {i: [n for n, _ in v] for i, v in J.items()})
    else: main(a.k, a.n, a.threads)
