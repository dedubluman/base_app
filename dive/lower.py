"""Shorts and fins asked again by text on a close-up of his lower body (own pixels). python -m dive.lower f1,f2,.. -> x-parts in work/sam/N.npz"""
import sys, json
import numpy as np, torch, cv2
from . import sam as A
from pipeline.common import *
TX = {"white shorts": ["white shorts", "shorts", "swim trunks"], "flipper": ["flipper", "swim fin", "black fin", "diving fin"]}
if __name__ == "__main__":
    torch.set_num_threads(4); torch.set_flush_denormal(True); S = A.Sam(); W_ = sum(TX.values(), []); T = json.loads((WORK / "tube.json").read_text())
    with torch.inference_mode(): te = S.m.backbone.forward_text(W_, device="cpu")
    for i in map(int, sys.argv[1].split(",")):
        m = cv2.imread(str(WORK / "mask" / f"{i:04d}.png"), 0) > 127; g = T[str(i)]; Y, X = np.mgrid[0:1680, 0:1920]; m &= ~((Y > g[4]) & (X > g[0] + g[1] * Y - 10) & (X < g[2] + g[3] * Y + 10)); m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0; y1 = np.flatnonzero(m.any(1)).max(); q = m[y1 - 330:y1 + 1]; xs = np.flatnonzero(q.sum(0) > 3)
        s = 960; x = int(np.clip(np.median(np.nonzero(q)[1]) * 2 - s / 2, 0, 3840 - s)); y = int(np.clip(y1 * 2 + 90 - s, 0, 3360 - s)); im = A.src(i)[y:y + s, x:x + s]; S.image(A.view(im)); R = S.parts(te, W_); f = WORK / "sam" / f"{i}.npz"; o = {k: v for k, v in np.load(f).items() if not (k[0] == "x" and k[1].isdigit())}; n = 0; log = {}
        for part, words in TX.items():
            b = max(words, key=lambda w: max(R[w][1], default=0)); sc = max(R[b][1], default=0); log[part] = (b, sc, int((R[b][0] > .5).sum()))
            if sc > .3: o.update({f"x{n}_cb": np.array([x, y, x + s, y + s], np.int32), f"x{n}_m": A.u8(R[b][0]), f"x{n}_part": part}); n += 1
        o["nx"] = n; np.savez_compressed(f, **o); print(i, log, flush=True)
