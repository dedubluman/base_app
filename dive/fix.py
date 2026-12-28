"""Re-prompt suspects on their own pixels. work/fix.json: {frame: [{"c": [x, y], "side": 560, "pos": [[x, y]..], "neg": [..], "part": null | "flipper" | "white shorts" ..}]} (source px)
part null: his outline in this close-up again, with clicks; part set: that object alone, from clicks (class map). Adds x0_, x1_ .. to work/sam/N.npz"""
import sys, json
import numpy as np, torch, cv2
from . import sam as A
from pipeline.common import *
if __name__ == "__main__":
    torch.set_num_threads(4); torch.set_flush_denormal(True); J = json.loads((WORK / "fix.json").read_text()); S = A.Sam()
    for i, L in J.items():
        f = WORK / "sam" / f"{i}.npz"; o = {k: v for k, v in np.load(f).items() if not (k[0] == "x" and k[1].isdigit())}; im = load16(WORK / "still.png") if i == "still" else A.src(int(i)); H, W = im.shape[:2]; m = cv2.imread(str(WORK / "mask" / (f"{i}.png" if i == "still" else f"{int(i):04d}.png")), 0).astype(np.float32) / 255; o["nx"] = len(L)
        for k, q in enumerate(L):
            s = q.get("side", 560); x, y = int(np.clip(q["c"][0] - s / 2, 0, W - s)), int(np.clip(q["c"][1] - s / 2, 0, H - s)); S.image(A.view(im[y:y + s, x:x + s]), text=False); N = lambda P: [((a - x) / s, (b - y) / s) for a, b in P if x < a < x + s and y < b < y + s]; P, Q = N(q["pos"]), N(q["neg"])
            if q.get("part"): z, a, _ = S.refine(None, P, Q); z, a, _ = S.refine(z, P, Q)
            else: p = cv2.resize(m[y // 2:(y + s) // 2, x // 2:(x + s) // 2], (288, 288), interpolation=cv2.INTER_AREA); z, a, _ = S.refine(A.logit(p), A.core_points(p, 3) + P, Q); z, a, _ = S.refine(z, A.core_points(p, 3) + P, Q)
            pr = A.sig(z); ok = [float(pr[int(b * 288), int(c * 288)]) for c, b in P], [float(pr[int(b * 288), int(c * 288)]) for c, b in Q]; o.update({f"x{k}_cb": np.array([x, y, x + s, y + s], np.int32), f"x{k}_m": A.u8(pr), f"x{k}_part": q.get("part") or ""}); print(i, k, q.get("part"), "score", round(a, 2), "area", int((pr > .5).sum()), "at clicks", np.round(ok[0], 2).tolist(), np.round(ok[1], 2).tolist(), flush=True)
        np.savez_compressed(f, **o)
