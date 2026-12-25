"""The whip down to the rock (t 19.8-20.3): what SAM's text prompts lose in motion blur, asked again with points. Every answer comes from the picture itself.
  him     : picture 1204. The person pass took a sunlit strip of rock for him and lost the stick. Hand and stick are asked apart; the tube is the dark band
            alone: followed through every source frame it keeps the width of the tube of the pictures before while it slides out of the picture.
  seabed  : 1188, 1196, 1204, 1212. The camera looks straight down and the floor words stay silent, so the rock was graded as water for four frames.
            "ocean floor" (where it answers) united with the ground by points; points on him are excluded.
   python -m pipeline.whip916 [--out dir]   (after sam_fix; then bedt for 1172-1228, alpha916 1204 with all passes, render916, steady916)"""
import argparse, json
import numpy as np, cv2, torch
from pathlib import Path
from .common import *
from . import plan as PL, masks as MK, sam_frames as SF, alpha916 as AL
NEAR, WIDE = (1560, 1760, 3160, 3360), (1200, 1400, 3160, 3360); HAND = [(1960, 2350), (2015, 2207), (2060, 2100), (2290, 2290)]; TUBE = [(2170, 2560), (2230, 2790), (2300, 3010), (2370, 3230)]; LIT = [(2560, 2900), (2690, 3090), (2700, 3230)]
REEF = [(1960, 2850), (2000, 3150), (2960, 2900), (3060, 3120), (2700, 2500), (2560, 2150), (1750, 2300)]; FLOOR = (1188, 1196, 1204, 1212); u8 = lambda p: (p * 255 + .5).astype(np.uint8)


def crop(S, i, cb):
    r = PL.roi(i); S.image(SF.view(load16(WORK / "roi" / f"{i:04d}.png")[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]])); return lambda P: [((x - cb[0]) / (cb[2] - cb[0]), (y - cb[1]) / (cb[3] - cb[1])) for x, y in P]


def ask(S, pos, neg):
    """points only, then once more on its own answer"""
    l, iou, obj = S.refine(None, pos, neg); l, iou, obj = S.refine(l, pos, neg); return u8(SF.sig(l)), iou


def him(S, i=1204):
    A = {}
    for name, cb in (("near", NEAR), ("wide", WIDE)):
        n = crop(S, i, cb)
        for key, pos, neg in (("hand", HAND, TUBE + REEF), ("hand2", HAND[:2] + HAND[3:], TUBE[1:] + LIT + REEF), ("tube", TUBE, HAND + REEF)): A[name + key] = ask(S, n(pos), n(neg))[0]
    k = (WIDE[2] - WIDE[0]) / (NEAR[2] - NEAR[0]); s = 288 / (NEAR[2] - NEAR[0]); M = np.array([[k, 0, (WIDE[0] - NEAR[0]) * s], [0, k, (WIDE[1] - NEAR[1]) * s]]); A = {q: cv2.warpAffine(v, M, (288, 288), flags=cv2.INTER_LINEAR) if q.startswith("wide") else v for q, v in A.items()}
    def hold(m, P):                                            # only the pieces that hold one of the points
        b = (m > 127).astype(np.uint8); lab = cv2.connectedComponents(b)[1]; k = {int(lab[int((y - NEAR[1]) * s), int((x - NEAR[0]) * s)]) for x, y in P} - {0}; return np.where(np.isin(lab, list(k)) | (b == 0), m, 0).astype(np.uint8)
    P = HAND[:2] + HAND[3:]; H = [A[q] for q in ("nearhand2", "widehand", "widehand2")]; o = dict(cb=np.array(NEAR, np.int32), score=np.float32(.97), **{q: hold(m, P) for q, m in zip(("det", "ref", "un"), H)})
    for k in range(len(SF.PARTS)): o[f"p{k}"] = np.zeros((288, 288), np.uint8); o[f"s{k}"] = np.zeros(0, np.float32)
    k = SF.PARTS.index("skin"); o[f"p{k}"] = hold(np.median(np.stack(H), 0).astype(np.uint8), P); o[f"p{MK.STK}"] = hold(np.maximum(A["neartube"], A["widetube"]), [TUBE[1]]); o[f"s{k}"] = o[f"s{MK.STK}"] = np.array([.6], np.float32); return o


def floor(S, i):
    r = PL.roi(i); M = AL.cam(i); e = AL.sc(M) * AL.OW; cb = (int(max(M[0, 2] - 150, r[0])), 0, int(min(M[0, 2] + e + 150, r[2])), PL.FH); n = crop(S, i, cb); p, m = S._ground(S.text_bed, len(SF.BED)); k = SF.BED.index("ocean floor"); j = int(p[k].argmax()); sc = float(p[k, j]); word = u8(m[k, j].sigmoid().numpy())
    X, Y = np.meshgrid((np.arange(288) + .5) * (cb[2] - cb[0]) / 288 + cb[0], (np.arange(288) + .5) * (cb[3] - cb[1]) / 288 + cb[1]); a = cv2.remap(cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0), ((X - M[0, 2]) / M[0, 0]).astype(np.float32), ((Y - M[1, 2]) / M[1, 1]).astype(np.float32), cv2.INTER_LINEAR) > 127
    at = lambda u, v: a[min(int((v - cb[1]) * 288 / (cb[3] - cb[1])), 287), min(int((u - cb[0]) * 288 / (cb[2] - cb[0])), 287)]; pos = [q for q in ((M[0, 2] + f * e, M[1, 2] + M[1, 1] * AL.OH * g) for g in (.12, .35, .6, .85) for f in (.15, .5, .85)) if not at(*q)]; ys, xs = np.nonzero(cv2.erode(a.astype(np.uint8), np.ones((5, 5)))); neg = [(X[ys[q], xs[q]], Y[ys[q], xs[q]]) for q in np.linspace(0, len(ys) - 1, 6).astype(int)] if len(ys) > 50 else []
    pt, iou = ask(S, n(pos), n(neg)); o = dict(cb=np.array(cb, np.int32), p5=np.maximum(word if sc >= .3 else 0 * word, pt), **{f"p{q}": np.zeros((288, 288), np.uint8) for q in range(5)}, **{f"s{q}": np.zeros(0, np.float32) for q in range(4)}, s4=np.array([sc], np.float32)); print(f"[whip] {i} ocean floor {sc:.2f}, by points iou {iou:.2f}, ground {(o['p5'] > 127)[~a].mean():.2f} of the open view", flush=True); return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args(); torch.set_num_threads(4); cv2.setNumThreads(2); torch.set_flush_denormal(True); S = SF.Sam(); put = lambda p, o: (p.parent.mkdir(parents=True, exist_ok=True), np.savez_compressed(p, **o)); D = Path(a.out) if a.out else WORK
    put((D / "sam_fix" if a.out else MK.FIX) / "1204_parts.npz", him(S)); s = MK.stick_fit(1204, dict(np.load((D / "sam_fix" if a.out else MK.FIX) / "1204_parts.npz"))); s["raw"] = dict(s); (D / "stick").mkdir(exist_ok=True); (D / "stick" / "1204.json").write_text(json.dumps(s)); print("[whip] tube edges at y 3000:", [round(float(MK.edge_x(s, e, 3000.)), 1) for e in ("left", "right")])
    for i in FLOOR: put(D / "bed" / f"{i:04d}.npz", floor(S, i))
