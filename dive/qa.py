"""QA of every mask on its own picture. python -m dive.qa n [frames] -> work/qa.json, suspects on stdout"""
import sys, json
import numpy as np, cv2
from multiprocessing import Pool
from pipeline.common import *
from pipeline import tested as TS
from colourmask import colour_mask
from . import sam_np as SM, masks as MK
FPS = 15.; ELL = MK.ELL
def used(): return json.loads((WORK / "used.json").read_text())
def tube_ok(T): return T is not None


def half(i): return cv2.imread(str(WORK / "mask" / f"{i:04d}.png"), 0)


def one(i):
    cv2.setNumThreads(1); U = used(); k = U.index(i); m = half(i); b = m > 127; t = i / FPS; L = cv2.resize(TS.lab(MK.halfpic(i)), (960, 840), interpolation=cv2.INTER_AREA); s = cv2.resize(b.astype(np.uint8) * 255, (960, 840), interpolation=cv2.INTER_AREA) > 127; f = []
    n = MK.comps(b)[0] - 1
    if n > 1: f.append(("blobs", n))
    c = colour_mask(L) > 0; touch = cv2.dilate(s.astype(np.uint8), ELL(3)) > 0; d = cv2.morphologyEx((c & ~cv2.dilate(s.astype(np.uint8), ELL(2)).astype(bool)).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); q, lb, st, ce = MK.comps(d)
    for j in range(1, q):
        if st[j, 4] < 200 or not touch[lb == j].any(): continue
        if t < 7 and ce[j][1] > 620 and (ce[j][0] < 420 or ce[j][0] > 560): continue                # seabed corners
        f.append(("missed", int(st[j, 4]), int(ce[j][0] * 4), int(ce[j][1] * 4)))
    Pw, E = SM.water(L, cv2.dilate(s.astype(np.uint8), ELL(3)) > 0, 5); inn = cv2.erode(s.astype(np.uint8), ELL(1)) > 0; w = cv2.morphologyEx((inn & (E < 4.5)).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); q, lb, st, ce = MK.comps(w)
    for j in range(1, q):
        if st[j, 4] >= 60: f.append(("spill?", int(st[j, 4]), int(ce[j][0] * 4), int(ce[j][1] * 4)))
    g = cv2.createCLAHE(3).apply((np.clip(L[..., 0] / 100, 0, 1) ** .7 * 255).astype(np.uint8)); a = int(b.sum()); r = dict(area=a, holes=0); io = []
    n, lb, st, _ = MK.comps(~b); r["holes"] = [int(st[j, 4]) for j in range(1, n) if st[j, 0] > 0 and st[j, 1] > 0 and st[j, 0] + st[j, 2] < b.shape[1] and st[j, 1] + st[j, 3] < b.shape[0]]
    for o in (k - 1, k + 1):
        if not 0 <= o < len(U): continue
        jn = U[o]; Lo = cv2.resize(TS.lab(MK.halfpic(jn)), (960, 840), interpolation=cv2.INTER_AREA); go = cv2.createCLAHE(3).apply((np.clip(Lo[..., 0] / 100, 0, 1) ** .7 * 255).astype(np.uint8)); mo = half(jn)
        if mo is None: continue
        fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g, go, None); Y, X = np.mgrid[0:840, 0:960].astype(np.float32); w = cv2.remap(cv2.resize(mo, (960, 840), interpolation=cv2.INTER_AREA), X + fl[..., 0], Y + fl[..., 1], cv2.INTER_LINEAR) > 127
        dd = cv2.morphologyEx((w ^ s).astype(np.uint8), cv2.MORPH_OPEN, ELL(3)); q, lb2, st2, ce2 = MK.comps(dd); big = [(int(st2[j, 4]), int(ce2[j][0] * 4), int(ce2[j][1] * 4), "+" if w[lb2 == j].mean() > .5 else "-") for j in range(1, q) if st2[j, 4] > 250]
        io.append((round(float((w & s).sum() / max((w | s).sum(), 1)), 3), round(a / max((mo > 127).sum(), 1), 3), big))
    r["nb"] = io
    if len(io) == 2:
        if io[0][0] < .94 and io[1][0] < .94: f.append(("iou", io[0][0], io[1][0]))
        for x in io[0][2]:                                                                          # the same place differs from BOTH neighbours in the same direction: a single-picture error
            if any(x[3] == y[3] and np.hypot(x[1] - y[1], x[2] - y[2]) < 160 for y in io[1][2]): f.append(("blink " + ("lost" if x[3] == "+" else "extra"), *x[:3]))
    z = np.load(WORK / "sam" / f"{i}.npz"); r["parts"] = {n: int((z[f"p{k_}"] > 127).sum()) for k_, n in enumerate(SM.PARTS)}
    for n_ in ("snorkel", "black pole", "hand", "hair", "white shorts"):
        if r["parts"][n_] < 60: f.append(("no " + n_,))
    if max(r["parts"]["flipper"], r["parts"]["swim fin"]) < 60: f.append(("no fin",))
    cl = cv2.imread(str(WORK / "cls" / f"{i:04d}.png"))[..., ::-1]; r["cls"] = [int(((cl[..., j] > 127) & b).sum()) for j in range(3)]
    return i, f, r


if __name__ == "__main__":
    F = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else used()
    with Pool(int(sys.argv[1])) as P: R = P.map(one, F, chunksize=2)
    json.dump({str(i): dict(f=f, **r) for i, f, r in R}, open(WORK / "qa.json", "w")); n = 0
    A = np.array([r["cls"] for _, _, r in R], float)
    for k, (i, f, r) in enumerate(R):
        if 0 < k < len(R) - 1 and len(sys.argv) <= 2:
            for j, nm in enumerate(("skin", "shorts", "gear")):
                m = (A[k - 1, j] + A[k + 1, j]) / 2
                if abs(A[k, j] - m) > max(.12 * m, 900) and (A[k, j] - A[k - 1, j]) * (A[k, j] - A[k + 1, j]) > 0: f.append((f"class {nm}", int(A[k, j]), int(m)))
        if f: n += 1; print(i, f"t{i / FPS:.2f}", f)
    print(n, "suspects of", len(R))
