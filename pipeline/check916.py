"""Acceptance measurements on finished 1080x1920 frames (graded pictures or the decoded mp4) against the three graded photos, on the photos' own
pixel grid (the photos are registered onto the source proxies, work/pair_k.npz): background dE00, local contrast of L* in two bands on water,
reef and diver, skin medians in the patches of the brief.      python -m pipeline.check916 [dir] [refs]"""
import sys
import numpy as np, cv2
from .common import *
from . import plan as PL, tested as TS, alpha916 as AL
K = PL.FW / TS.W; OW, OH = AL.OW, AL.OH; NAME = {1: "A", 2: "B", 3: "C"}; LIMIT = {1: 3.0, 2: 1.8, 3: 3.5}
SKIN = {1: {"raised forearm": ((320, 240, 430, 290), (13, 4, 8)), "fist": ((520, 165, 580, 215), (25, 3, 8)), "chest": ((480, 250, 560, 300), (20, 2, 8))},
        2: {"raised forearm": ((230, 205, 330, 270), (9, 5, 5)), "forearm at the wrist": ((380, 165, 450, 205), (27, 1, 7)), "belly": ((400, 360, 500, 420), (17, 2, 8)), "hand on the stick": ((560, 380, 625, 440), (30, 3, 3))}}; TOL = {1: 5.0, 2: 4.5}
GX, GY = np.meshgrid((np.arange(TS.W, dtype=np.float32) + .5) * K - .5, (np.arange(TS.H, dtype=np.float32) + .5) * PL.FH / TS.H - .5)


def on_ref_grid(img, M, inter=cv2.INTER_CUBIC):
    """output frame -> 1060x928 grid of the photo, and which photo pixels the crop shows"""
    s = K / AL.sc(M); b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), .42 * np.sqrt(max(s * s - 1, .01))); v = np.linalg.inv(np.vstack([M, [0, 0, 1]])); u, w = v[0, 0] * GX + v[0, 1] * GY + v[0, 2], v[1, 0] * GX + v[1, 1] * GY + v[1, 2]
    return cv2.remap(b, u.astype(np.float32), w.astype(np.float32), inter, borderMode=cv2.BORDER_REPLICATE), (u > 3 * s) & (u < OW - 3 * s) & (w > 3 * s) & (w < OH - 3 * s)


def band(L, a, b): return TS.blur(L, a) - TS.blur(L, b)


def measure(img, rk, verbose=True):
    i = ANCHORS[rk]; M = AL.cam(i); p = np.load(WORK / f"pair_{rk}.npz"); y = p["y"]; o, ins = on_ref_grid(img, M); o = np.clip(o, 0, 1); e = 3; ins &= p["valid"]; ins[:e] = ins[-e:] = False; ins[:, :e] = ins[:, -e:] = False; al = np.zeros((TS.H, TS.W), np.float32); f = AL.OUT / f"{i:04d}.png"
    if f.exists(): al = on_ref_grid(cv2.imread(str(f), 0).astype(np.float32) / 255, M, cv2.INTER_LINEAR)[0]
    E = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2); him = cv2.dilate((al > .05).astype(np.uint8), E(4)) > 0; bg = ins & ~him; de = deltaE2000(o, y); lo, lr, ls = TS.lab(o), TS.lab(y), TS.lab(p["x"]); R = dict(dE=float(de[bg].mean()), p95=float(np.percentile(de[bg], 95)))
    Q = np.load(WORK / "fit_masks.npz"); sb = Q["seabed"] if rk == 3 else np.zeros_like(bg); far = ins & ~(cv2.dilate((al > .05).astype(np.uint8), E(14)) > 0); reg = {"water": far & ~(cv2.dilate(sb.astype(np.uint8), E(12)) > 0)}
    if rk == 3: reg["reef"] = far & (cv2.erode(sb.astype(np.uint8), E(12)) > 0)
    else: reg["diver"] = ins & (cv2.erode((al > .95).astype(np.uint8), E(3)) > 0)
    R["contrast"] = {n: [round(float(band(lo[..., 0], a, b)[m].std() / band(lr[..., 0], a, b)[m].std()), 2) for a, b in ((1.5, 4), (4, 12))] + [round(float(band(ls[..., 0], 1.5, 4)[m].std() / band(lr[..., 0], 1.5, 4)[m].std()), 2)] for n, m in reg.items()}; R["reg_dE"] = {n: round(float(de[m].mean()), 2) for n, m in reg.items()}
    R["skin"] = {}
    for n, ((x0, y0, x1, y1), tgt) in SKIN.get(rk, {}).items():
        q = (slice(y0, y1), slice(x0, x1)); m = ins[q]
        if m.mean() < .5: R["skin"][n] = "outside the crop"; continue
        v = np.median(lo[q][m], 0); r = np.median(lr[q][m], 0); R["skin"][n] = dict(ours=v.round(1).tolist(), target=tgt, photo=r.round(1).tolist(), off=round(float(np.abs(v - tgt).max()), 1), dist=round(float(np.linalg.norm(v - tgt)), 1), ok=bool(np.abs(v - tgt).max() <= TOL[rk]))
    if verbose:
        print(f"{NAME[rk]} (picture {i}): background dE00 {R['dE']:.2f} (limit {LIMIT[rk]}) p95 {R['p95']:.1f} {'PASS' if R['dE'] <= LIMIT[rk] else 'FAIL'} | by area {R['reg_dE']}"); print("   local contrast ours/photo, bands 1.5-4 and 4-12 (ungraded/photo):", {n: f"{v[0]} {v[1]} ({v[2]}) {'ok' if all(.75 <= x <= 1.25 for x in v[:2]) else 'OUT'}" for n, v in R["contrast"].items()}); [print("   skin", n, v) for n, v in R["skin"].items()]
    return R


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "crop"
    for rk in ([int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else (1, 2, 3)): measure(load16(WORK / d / f"{ANCHORS[rk]:04d}.png"), rk)
