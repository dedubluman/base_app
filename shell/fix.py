"""re-prompt only the frames that failed the QA: fresh SAM passes on their own pixels at other close-up scales; good neighbours only tell where to click and which candidate is plausible.
python -m shell.fix round [threads]   -> work/sam_fix/IIII.npz"""
import sys
from shell.sam import *
from shell.masks import LG
from shell.qa import iou, Q
SC_ = {1: (1.3, 1.6), 2: (1.15, 1.45), 3: (1.9, 1.3)}
def warp_nb(i, js):
    """mean of the neighbours' small shell / bowl masks, flow-warped onto frame i (1/4 size, stored window of i)"""
    A = np.load(WORK / f"zone/{i:04d}.npz"); h, w = A["g"].shape; gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); dis = cv2.DISOpticalFlow_create(1); R = []
    for j in js: B = np.load(WORK / f"zone/{j:04d}.npz"); f = dis.calc(A["g"], B["g"], None); R.append([cv2.remap(B[k].astype(np.float32) / 255, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR) for k in "Sb"])
    return np.mean(R, 0)
def tosmall(z, win):
    X0, Y0, ww, hh = [int(v) for v in win]; m = np.zeros((CH, CW), np.float32); m[Y0:Y0 + hh, X0:X0 + ww] = (cv2.resize(z, (ww, hh), interpolation=cv2.INTER_CUBIC) > 0); return cv2.resize(m, (CW // Q, CH // Q), interpolation=cv2.INTER_AREA) > .5
if __name__ == "__main__":
    rd = int(sys.argv[1]); torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4); cv2.setNumThreads(1); torch.set_flush_denormal(True); (WORK / "sam_fix").mkdir(exist_ok=True); bad = {int(k): v for k, v in json.loads((WORK / "bad.json").read_text()).items()}; qa = json.loads((WORK / "qa.json").read_text()); U = [int(k) for k in qa]; lg = WORK / f"round{rd}.json"; seen = json.loads(lg.read_text()) if lg.exists() else {}; S = Sam()
    for i in bad:
        if str(i) in seen: continue
        js = sorted([j for j in U if j != i and abs(j - i) <= 8 and j not in bad], key=lambda j: abs(j - i))[:3] or sorted([j for j in U if j != i], key=lambda j: abs(j - i))[:3]; Ws, Wb = warp_nb(i, js); p = WORK / f"sam_fix/{i:04d}.npz"; cur = dict(np.load(p if p.exists() else WORK / f"sam/{i:04d}.npz")); ox, oy = origin(i)
        sc = lambda o: (iou(tosmall(.5 * (LG(o["shell"]) + LG(o["shell2"])), o["win"]), Ws > .5), iou(tosmall(LG(o["bowl"]), o["win"]), Wb > .5)); s0 = best = sc(cur); bo = None; big = lambda m, n: [((x * 288 + .5) / 288 * CW, (y * 288 + .5) / 288 * CH) for x, y in deep(cv2.resize(m.astype(np.uint8), (288, 288), interpolation=cv2.INTER_NEAREST) > 0, n, .8)]
        pos = [(x + ox, y + oy) for x, y in big(Ws > .7, 3)]; far = (Ws < .02) & (cv2.dilate((Ws > .3).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0); neg = [(x + ox, y + oy) for x, y in big(far, 3)]
        for scale in SC_[rd]:
            o = picture(S, i, scale, dict(pos=pos, neg=neg)); X0, Y0, ww, hh = o["win"]; N = lambda P: [((x - X0) / ww, (y - Y0) / hh) for x, y in P if X0 < x < X0 + ww and Y0 < y < Y0 + hh]; bp = N(big(Wb > .7, 2)); bn = N(big((Ws > .7) & (Wb < .1), 3)); C = [o["bowl"]]
            for P in (bp[:1], bp):
                if P:
                    for nn in ([], bn): mm, _i, _ = S.refine(None, P, nn, multi=True); C += [q8(v) for v in mm]
            # shell candidates: box + clicks where the good neighbours expect it
            ys, xs = np.nonzero(Ws > .5); bx = [(xs.min() * Q - X0) / ww, (ys.min() * Q - Y0) / hh, ((xs.max() + 1) * Q - X0) / ww, ((ys.max() + 1) * Q - Y0) / hh]; bx = [float(np.clip(v, 0, 1)) for v in bx]; pn = N([(x, y) for x, y in big(Ws > .8, 5)]); ng = N(big(far, 4)); SH_ = [(o["shell"], o["shell2"])]
            for P, G_, B_ in ((pn, ng, bx), (pn, ng, None), (pn[:2], [], bx)):
                if P or B_:
                    mm, _i, _ = S.refine(None, P, G_, B_, multi=True)
                    for v in mm: v2, _i, _ = S.refine(v, P, G_, B_); SH_ += [(q8(v2), q8(v2))]
            k = int(np.argmax([sc({**o, "shell": a, "shell2": c})[0] - (.01 if n else 0) for n, (a, c) in enumerate(SH_)])); o["shell"], o["shell2"] = SH_[k]
            b = [sc({**o, "bowl": c}) for c in C]; k = int(np.argmax([v[1] for v in b])); o["bowl"] = C[k]
            if sum(b[k]) > sum(best) + .004: best, bo = b[k], o
        if bo is not None: np.savez_compressed(p, **bo)
        print(i, bad[i], "from", js, np.round(s0, 3), "->", np.round(best, 3), flush=True)
        seen[str(i)] = bo is not None; lg.write_text(json.dumps(seen))
    print("round", rd, "improved", sum(seen.values()), "of", len(seen))
