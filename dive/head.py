"""Pictures whose "snorkel" or "snorkel mask" answer is the whole head (area far above the running median): asked again, the answer of plausible size is kept"""
import json
import numpy as np, torch
from . import sam as A
from pipeline.common import *
if __name__ == "__main__":
    U = json.loads((WORK / "used.json").read_text()); I = {n: A.PARTS.index(n) for n in ("snorkel mask", "snorkel")}; Z = {i: np.load(WORK / "sam" / f"{i}.npz") for i in U}; cell = {i: float(np.prod(Z[i]["cb"][2:] - Z[i]["cb"][:2])) / 288 ** 2 for i in U}; ar = {n: np.array([(Z[i][f"p{k}"] > 127).sum() * cell[i] for i in U]) for n, k in I.items()}
    med = {n: np.array([np.median(a[max(j - 9, 0):j + 10]) for j in range(len(a))]) for n, a in ar.items()}; med["snorkel"] = np.array([np.percentile(ar["snorkel"][max(j - 9, 0):j + 10], 35) for j in range(len(U))])
    bad = [j for j in range(len(U)) if ar["snorkel"][j] > 1.7 * med["snorkel"][j] or ar["snorkel mask"][j] > 1.35 * med["snorkel mask"][j] or ar["snorkel"][j] < .15 * med["snorkel"][j]]; print(len(bad), [U[j] for j in bad], flush=True)
    torch.set_num_threads(4); torch.set_flush_denormal(True); S = A.Sam(); W_ = {"snorkel mask": ["goggles", "snorkel mask", "diving mask"], "snorkel": ["snorkel", "snorkel tube", "pipe", "hose"]}; al = sum(W_.values(), [])
    with torch.inference_mode(): te = S.m.backbone.forward_text(al, device="cpu")
    for j in bad:
        i = U[j]; o = dict(Z[i]); cb = o["cb"]; S.image(A.view(A.src(i)[cb[1]:cb[3], cb[0]:cb[2]])); p, m = S._ground(te, len(al)); log = {}
        for n, words in W_.items():
            C = [(float(p[al.index(w), q]) - .6 * abs(np.log((float((m[al.index(w), q] > 0).sum()) * cell[i] + 1) / med[n][j])), float((m[al.index(w), q] > 0).sum()) * cell[i], w, m[al.index(w), q]) for w in words for q in torch.nonzero(p[al.index(w)] > .15).ravel().tolist()]; C = [c for c in C if .45 * med[n][j] < c[1] < 1.35 * med[n][j]]
            if C: c = max(C, key=lambda c: c[0]); o[f"p{I[n]}"] = A.u8(c[3].sigmoid().numpy()); o[f"s{I[n]}"] = np.array([.9], np.float32); log[n] = (c[2], round(c[1] / med[n][j], 2))
            elif n == "snorkel" and ar[n][j] > 1.7 * med[n][j]: o[f"p{I[n]}"] = np.zeros((288, 288), np.uint8); o[f"s{I[n]}"] = np.zeros(0, np.float32); log[n] = "dropped"
            else: log[n] = "kept"
        np.savez_compressed(WORK / "sam" / f"{i}.npz", **o); print(i, log, flush=True)
    (WORK / "headfix.json").write_text(json.dumps([U[j] for j in bad]))
