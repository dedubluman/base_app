"""Close-up answers (closeup.py) -> masks of the same frame.  Per close-up the first answer that follows the clicks and agrees with the rest of the mask is taken, in the central 85 % of the square only (feathered).
A change of more than 60 px that was not clicked is refused if it takes away something that clearly differs from the clean plate or adds bare ground.
   python -m pipeline.closemerge --src sam_fix_prev --dst sam_c [--frames ..]"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK, flatclick as FC
ORDER = ["f_m", "s_m", "f_p", "s_p"]; SKIP = {"TIP", "M11"}      # M11: the white rim at the fingertip is a white stone on the seabed that showed because the mask was too SMALL there: no negative click


def one(a):
    i, L, src, dst = a; cv2.setNumThreads(1); cur = FC.rd(src, i); r = PL.roi(i); e, ch, k = FC.diff(i); log = []
    prot = np.zeros(cur.shape, np.uint8)                              # what a click has settled is not touched by the next, overlapping close-up
    for t, q in enumerate(L):
        if q["id"] in SKIP: continue
        f = WORK / "samc" / f"{i:04d}_{t}.npz"
        if not f.exists(): log.append((q["id"], "no answer")); continue
        z = np.load(f); cb = z["cb"]; w = int(cb[2] - cb[0]); u = np.s_[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]; c = cur[u].copy(); E, C, K = e[u], ch[u], k[u]; yy, xx = np.mgrid[0:w, 0:w]; di = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, w - 1 - yy)) / w; sides = np.array([cb[0] > r[0], cb[1] > r[1], cb[2] < r[2], cb[3] < r[3]])
        win = np.clip((di - .075) / .04, 0, 1).astype(np.float32); core = win > .5; pts = [(s, int(x - cb[0]), int(y - cb[1])) for s, x, y in q["clicks"] if 0 <= x - cb[0] < w and 0 <= y - cb[1] < w]; best = None
        for nm in ORDER:
            if nm not in z.files: continue
            n = cv2.resize(cv2.GaussianBlur(z[nm].astype(np.float32) / 255, (0, 0), .6), (w, w), interpolation=cv2.INTER_CUBIC).clip(0, 1); near = np.zeros((w, w), np.uint8); hit = 0
            for s, x, y in pts: cv2.circle(near, (x, y), 40, 1, -1); hit += (n[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].mean() > .5) == (s > 0)
            far = core & (near == 0); same = ((n > .5) & (c > .5) & far).sum() / max((((n > .5) | (c > .5)) & far).sum(), 1); all_ = ((n > .5) & (c > .5) & core).sum() / max((((n > .5) | (c > .5)) & core).sum(), 1); v = hit / max(len(pts), 1) + same + .3 * all_
            if same < .86 or all_ < .6: continue
            if best is None or v > best[0] + .12: best = (v, nm, n, hit, same)
        if best is None: log.append((q["id"], "refused")); continue
        _, nm, n, hit, same = best; o = c * (1 - win) + n * win; no = 0
        for s, d in ((1, (o > .5) & (c <= .5)), (-1, (o <= .5) & (c > .5))):
            d = FC.opn(d, 2); N, lb, st, _ = FC.comp(d)
            for j in range(1, N):
                y0, x0 = st[j, 1], st[j, 0]; b = np.s_[y0:y0 + st[j, 3], x0:x0 + st[j, 2]]; g = lb[b] == j
                if st[j, 4] < 60 or any(sg == s and abs(x - x0 - st[j, 2] / 2) < st[j, 2] / 2 + 12 and abs(y - y0 - st[j, 3] / 2) < st[j, 3] / 2 + 12 for sg, x, y in pts): continue
                kn = K[b] & g
                if kn.sum() < .5 * st[j, 4]: continue
                m = float(np.median(E[b][kn])); bad = (m < .9 and st[j, 4] > 150) if s > 0 else (m > 3.0 and C[b][kn].mean() > .5) or m > 3.5
                if bad: g2 = cv2.dilate((lb == j).astype(np.uint8), MK.ELL(3)) > 0; o = np.where(g2, c, o); no += 1
        d = FC.opn((o <= .5) & (c > .5) & K & (E > 5.0), 1); N, lb, st, _ = FC.comp(d)                     # part of a larger removal (finger beside its ring), but nothing like the seabed
        for j in range(1, N):
            if st[j, 4] >= 60 and not any(sg < 0 and (lb[max(y - 6, 0):y + 7, max(x - 6, 0):x + 7] == j).any() for sg, x, y in pts): g2 = cv2.dilate((lb == j).astype(np.uint8), MK.ELL(1)) > 0; o = np.where(g2, np.maximum(c, o), o); no += 1
        o = np.where(prot[u] > 0, c, o); [cv2.circle(prot, (int(cb[0] - r[0] + x), int(cb[1] - r[1] + y)), 45, 1, -1) for sg, x, y in pts]; cur[u] = o; log.append((q["id"], nm, f"hit {hit}/{len(pts)} same {same:.2f} undone {no} area {int((o > .5).sum()) - int((c > .5).sum()):+d}"))
    if 367 <= i <= 381:                                             # hem of the shorts against the arm (t 12.2-12.7): slits narrower than ~16 px between cloth and arm are cloth, not water
        z = cv2.copyMakeBorder((cur > .5).astype(np.uint8), 12, 12, 12, 12, cv2.BORDER_REPLICATE); z = cv2.morphologyEx(z, cv2.MORPH_CLOSE, MK.ELL(8))[12:-12, 12:-12]
        for q in L:
            if "M20" in q["id"]: w = np.zeros(cur.shape, np.uint8); cv2.circle(w, (int(q["c"][0] - r[0]), int(q["c"][1] - r[1])), 75, 1, -1); add = (z > 0) & (cur <= .5) & (w > 0); cur = np.where(add, .9, cur).astype(np.float32); log.append(("M20 slits", int(add.sum())))
    b = (cur > .5).astype(np.uint8); N, lb, st, _ = cv2.connectedComponentsWithStats(b); big = 1 + int(st[1:, 4].argmax()); near = cv2.dilate((lb == big).astype(np.uint8), MK.ELL(14)) > 0
    for j in range(1, N):
        if j != big and st[j, 4] < 1500 and (k & (lb == j)).sum() > .6 * st[j, 4] and np.median(e[(lb == j) & k]) < 1.6: cur = np.where(cv2.dilate((lb == j).astype(np.uint8), MK.ELL(3)) > 0, np.minimum(cur, .2), cur); continue      # a loose piece that looks like the clean plate (the stone)
        if j != big and st[j, 4] < 400 and not (st[j, 4] > 120 and near[lb == j].any()): cur = np.where(cv2.dilate((lb == j).astype(np.uint8), MK.ELL(3)) > 0, np.minimum(cur, .2), cur)      # crumbs
    cv2.imwrite(str(WORK / dst / f"{i:04d}.png"), (np.clip(cur, 0, 1) * 255 + .5).astype(np.uint8)); return i, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="sam_fix_prev"); ap.add_argument("--dst", default="sam_c"); ap.add_argument("--frames"); ap.add_argument("--of", type=int, default=4); a = ap.parse_args(); (WORK / a.dst).mkdir(exist_ok=True); C = {int(k): v for k, v in json.loads((WORK / "closeups.json").read_text()).items()}; F = {int(v) for v in a.frames.split(",")} if a.frames else set(C)
    with Pool(a.of) as P:
        for i, L in P.imap(one, [(i, C[i], a.src, a.dst) for i in sorted(F)]): print(i, *[" ".join(map(str, q)) for q in L], sep=" | ")
