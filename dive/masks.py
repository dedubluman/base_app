"""SAM answers of a picture -> his mask (half source size, 1920x1680) and the three classes; every value comes from this picture alone.
python -m dive.masks n [frames]   -> work/mask/NNNN.png (0-255 soft), work/cls/NNNN.png (R skin, G shorts, B gear)"""
import sys, json
import numpy as np, cv2
from multiprocessing import Pool
from pipeline.common import *
from pipeline import tested as TS
from . import sam_np as SM
W, H = 1920, 1680; ELL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
NP, NC = SM.PARTS, SM.CLOSE


def put(p, cb, soft=.6):
    """288x288 answer of a crop (source px box) -> full half-size picture"""
    p = cv2.GaussianBlur(p.astype(np.float32) / 255, (0, 0), soft); x0, y0, x1, y1 = [v / 2 for v in cb]; sx, sy = 288 / (x1 - x0), 288 / (y1 - y0)
    M = np.array([[1 / sx, 0, x0 + .5 / sx - .5], [0, 1 / sy, y0 + .5 / sy - .5]]); return cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0).clip(0, 1)


def window(cb):
    x0, y0, x1, y1 = [v / 2 for v in cb]; w = x1 - x0; X = np.minimum(np.arange(W) + .5 - x0, x1 - np.arange(W) - .5) / w; Y = np.minimum(np.arange(H) + .5 - y0, y1 - np.arange(H) - .5) / w
    if x0 <= 1: X[:int(w / 2)] = .5
    if y0 <= 1: Y[:int(w / 2)] = .5
    if y1 >= H - 1: Y[int(H - w / 2):] = .5
    if x1 >= W - 1: X[int(W - w / 2):] = .5
    return np.clip((np.minimum(X[None], Y[:, None]) - .06) / .06, 0, 1).astype(np.float32)


def comps(m): return cv2.connectedComponentsWithStats(m.astype(np.uint8))


def halfpic(i): 
    im = load16(WORK / "still.png") if i == "still" else SM.src(i); return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def dist(lab, m, s=4):
    """Lab distance of every pixel to the local water, plus that water"""
    P, _ = SM.water(cv2.resize(lab, (W // s, H // s), interpolation=cv2.INTER_AREA), cv2.resize(m.astype(np.uint8), (W // s, H // s), interpolation=cv2.INTER_AREA) > 0, 5); P = cv2.resize(P, (W, H), interpolation=cv2.INTER_LINEAR); return np.linalg.norm(lab - P, axis=2), P


def tube(lab, st, y0=1130):
    """two straight edges of the stick below the ring, measured on this picture: rough lines from SAM's stick, then the half-way crossing between stick and water on every row"""
    ys = np.arange(y0, H, 4); L, R = [], []
    for y in ys:
        x = np.flatnonzero(st[y] > .5)
        if len(x) > 12: L.append((y, x[0])); R.append((y, x[-1]))
    if len(L) < 40: return None
    def line(P, w0=None):
        P = np.array(P, float); w = np.ones(len(P)) if w0 is None else w0.copy()
        for _ in range(25): A = np.stack([np.ones(len(P)), P[:, 0]], 1); c = np.linalg.lstsq(A * w[:, None] ** .5, P[:, 1] * w ** .5, rcond=None)[0]; r = P[:, 1] - A @ c; s = max(np.median(np.abs(r)) * 1.5, .5); w = (1 / (1 + (r / s) ** 2) ** 2) * (1 if w0 is None else w0)
        return c, float(np.median(np.abs(r)))
    out = []; lb = cv2.GaussianBlur(lab, (0, 0), 1.2)
    for side, P in ((-1, L), (1, R)):
        c, res = line(P); wid = None
        for rad in (26, 12):
            Q, ww = [], []; off = np.arange(-rad - 14, rad + 15)
            for y in ys:
                x = c[0] + c[1] * y
                if not 45 < x < W - 45: continue
                xs = np.round(x + side * off).astype(int); v = lb[y, xs]; inn, o = np.median(v[:12], 0), np.median(v[-12:], 0); d = o - inn; n = (d * d).sum()       # off grows to the outside
                if n < 9: continue
                a = ((v - inn) @ d) / n; k = np.flatnonzero((a[:-1] < .5) & (a[1:] >= .5))
                if len(k): k = k[-1]; Q.append((y, xs[k] + side * (.5 - a[k]) / max(a[k + 1] - a[k], 1e-3))); ww.append(n / (n + 60))
            if len(Q) > 40: c, res = line(Q, np.array(ww))
        out.append((c, res))
    return out


def tube_map(T, y0):
    X, Y = np.arange(W, dtype=np.float32)[None], np.arange(H, dtype=np.float32)[:, None]; (a, _), (b, _2) = T; s = .8 + 2.2 * np.clip((Y - 1150) / 530, 0, 1)             # edge gets softer towards the lens
    m = np.clip(.5 + (X - (a[0] + a[1] * Y)) / (2 * s), 0, 1) * np.clip(.5 + ((b[0] + b[1] * Y) - X) / (2 * s), 0, 1); return (m * (Y >= y0)).astype(np.float32)


def grow(m, lab, P, E, T, info):
    """black grip ring, watch and strap: very dark pixels of this picture that are wedged into the mask; dark ripples only touch it with a tip and stay out"""
    L = lab[..., 0]; add = 0; Y, X = np.mgrid[0:H, 0:W]; ring = np.zeros((H, W), bool)
    if T is not None: (a, _), (b, _2) = T; w = (b[0] + b[1] * Y) - (a[0] + a[1] * Y); ring = (np.abs(X - (a[0] + a[1] * Y + b[0] + b[1] * Y) / 2) < 1.35 * np.maximum(w, 75)) & (Y > 690) & (Y < 1140)
    free = cv2.dilate((m > .3).astype(np.uint8), ELL(20)) == 0; med = np.array([np.median(L[y][free[y]]) if free[y].sum() > 100 else np.nan for y in range(0, H, 8)]); med = np.interp(np.arange(H), np.arange(0, H, 8)[~np.isnan(med)], med[~np.isnan(med)])[:, None]
    hand = np.zeros((H, W), bool)
    if T is not None: c = (a[0] + a[1] * Y + b[0] + b[1] * Y) / 2; hand = (np.abs(X - c) < 300) & (Y > 560) & (Y < 1000)
    E, P = dist(lab, cv2.dilate(((m > .4) | ring | (hand & (L < .6 * med))).astype(np.uint8), ELL(6)))                     # ring and watch themselves must not count as water
    for r_ in range(4):
        b_ = m > .5; near = cv2.dilate(b_.astype(np.uint8), ELL(3)) > 0; ch = False
        for kind, dark in (("ring", ring & (E > 9) & ((L < .7 * P[..., 0]) | (L > 1.15 * P[..., 0]))), ("black", hand & (L < .45 * P[..., 0]) & (E > 8)), ("dark", (L < .62 * P[..., 0]) & (E > 9))):
            c_ = cv2.morphologyEx((dark & ~b_).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); n, lb, st, _ = comps(c_)
            for k in range(1, n):
                x, y, w_, h_, a_ = st[k]
                if a_ < 40 or a_ > (30000 if kind != "dark" else 12000): continue
                y0, x0 = max(y - 4, 0), max(x - 4, 0); s_ = np.s_[y0:y + h_ + 4, x0:x + w_ + 4]; q = (lb[s_] == k); rim = (cv2.dilate(q.astype(np.uint8), ELL(1)) > 0) & ~q; f = (near[s_] & rim).sum() / max(rim.sum(), 1)
                if f > dict(ring=.12, black=.15, dark=.45)[kind]: v = m[s_]; v[cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_CLOSE, ELL(1)) > 0] = 1; add += int(a_); ch = True
        if not ch: break
    info["grown"] = add; z = cv2.morphologyEx((m > .5).astype(np.uint8), cv2.MORPH_CLOSE, ELL(3)) > 0; return np.where(z & ring & (E > 7), np.maximum(m, 1), m)      # hairline cracks between ring, fist and tube


def merge(i, z=None):
    z = dict(np.load(WORK / "sam" / f"{i}.npz")) if z is None else z; lab = TS.lab(halfpic(i)); cb = z["cb"]; info = {}
    st0 = put(z[f"p{NP.index('black pole')}"], cb); coarse = np.maximum(put(z["ref"], cb), 0); un = put(z["un"], cb); prior = np.where(np.abs(coarse - un) < .5, coarse, .5 * (coarse + un))
    E, P = dist(lab, cv2.dilate(((prior > .4) | (st0 > .4)).astype(np.uint8), ELL(8)))
    num, den = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32); info["win"] = []
    parts = {n: [put(z[f"p{NP.index(n)}"], cb) * (max(z[f"s{NP.index(n)}"], default=0) >= SM.JOIN[n]), np.full((H, W), .05, np.float32)] for n in NP}; parts = {n: [a * w, w] for n, (a, w) in parts.items()}
    for k in range(int(z["n"])):
        wb = z[f"w{k}_cb"]; w = window(wb); core = w > .5; C = []; per = put(z[f"w{k}_p0"], wb) if max(z[f"w{k}_s0"], default=0) > .4 else None
        gear = np.zeros((H, W), np.float32)
        for q, n in enumerate(NC):
            if f"w{k}_s{q}" not in z: continue
            if q and max(z[f"w{k}_s{q}"], default=0) >= .4: v = put(z[f"w{k}_p{q}"], wb); gear = np.maximum(gear, v); (parts[n][0].__iadd__(v * w), parts[n][1].__iadd__(w)) if n in parts else None
            elif q and n in parts: parts[n][1] += w * .5
        for nm in ("m2", "m"):
            if f"w{k}_{nm}" in z: C.append((nm, put(z[f"w{k}_{nm}"], wb)))
        if per is not None: C.append(("txt", np.maximum(per, gear)))
        best = None; pr = prior > .5; band = cv2.morphologyEx(pr.astype(np.uint8), cv2.MORPH_GRADIENT, ELL(9)) > 0
        for nm, v in C:
            b = v > .5; iou = (b & pr & core).sum() / max(((b | pr) & core).sum(), 1); diff = (b != pr) & core
            ev = np.where(b, E > 7, E < 7)[diff].mean() if diff.sum() > 30 else 1.; s = iou + .5 * ev + (.05 if nm == "m2" else 0)      # it must agree with the rest of the mask, and be right where it does not
            if best is None or s > best[0]: best = (s, nm, v, round(float(iou), 2), round(float(ev), 2))
        if best is not None and best[3] > .6: num += best[2] * w; den += w; info["win"].append(best[1:2] + best[3:])
        else: info["win"].append(("none", best and best[3]))
    m = np.where(den > .05, num / np.maximum(den, 1e-3), prior); f = np.clip(den, 0, 1); m = m * f + prior * (1 - f); parts = {n: a / np.maximum(w, 1e-3) for n, (a, w) in parts.items()}
    for k in range(int(z.get("nx", 0))):                                      # re-prompted places (fix.py)
        w = window(z[f"x{k}_cb"]); v = put(z[f"x{k}_m"], z[f"x{k}_cb"]); n = str(z[f"x{k}_part"])
        if n:
            for o in parts: parts[o] = parts[o] * (1 - w * v) if o != n else np.maximum(parts[o], v * w)
            if n not in ("skin",): m = np.maximum(m, v * w)
        else: m = m * (1 - w) + v * w
    st = np.maximum(st0, parts["black pole"]); T = tube(lab, st)
    if T is not None:
        body = (m > .5); ys = np.arange(860, 1200); A, B = T[0][0], T[1][0]; info["tube"] = [round(T[0][1], 2), round(T[1][1], 2)]
        full = tube_map(T, 0); t = np.clip((E - 5) / 5, 0, 1); inside = full > .5; top = 1130; rows = [(inside[y] & ~(st[y] > .5)).sum() / max(inside[y].sum(), 1) for y in ys]
        for y in range(1130, 900, -1):                                       # climb the tube as long as SAM sees stick there
            if (st[y][inside[y]] > .5).mean() < .9: break
            top = y
        info["top"] = top; info["T"] = [float(v) for v in (*T[0][0], *T[1][0], top)]; tm = tube_map(T, top); near = (cv2.dilate((tm > .02).astype(np.uint8), ELL(14)) > 0) & (tm < .5) & (np.arange(H)[:, None] > top + 25)
        rest = cv2.morphologyEx((body & ~(tm > .5)).astype(np.uint8), cv2.MORPH_OPEN, ELL(6)); rest = cv2.dilate(rest, ELL(2)) > 0; m = np.where(near & ~rest, 0, m); m = np.maximum(m, tm)
    else: info["tube"] = None
    sure = np.maximum.reduce([parts[n] for n in NP if n not in ("skin", "hand", "black pole")]); near = cv2.dilate((m > .5).astype(np.uint8), ELL(5)) > 0; n, lb, stt, _ = comps((sure > .5) & (E > 5))      # watch, strap, fins, snorkel that the person mask left out
    for k in range(1, n):
        q = lb == k
        if stt[k, 4] > 40 and (near & q).any(): m = np.where(q, np.maximum(m, sure), m)
    m = grow(m, lab, P, E, T, info)
    b = m > .5; n, lb, stt, _ = comps(b); big = 1 + int(stt[1:, 4].argmax()); keep = lb == big
    for k in range(1, n):
        if k != big and stt[k, 4] > 500 and (cv2.dilate(keep.astype(np.uint8), ELL(12)) > 0)[lb == k].any(): keep |= lb == k
    m = m * (cv2.dilate(keep.astype(np.uint8), ELL(3)) > 0); n, lb, stt, _ = comps(m <= .5)                                    # holes: water keeps its hole, lens and noise are filled
    lens = cv2.morphologyEx((parts["snorkel mask"] > .5).astype(np.uint8), cv2.MORPH_CLOSE, ELL(16)) > 0; info["holes"] = 0
    for k in range(1, n):
        x, y, w_, h_, a = stt[k]
        if x == 0 or y == 0 or x + w_ == W or y + h_ == H: continue
        q = lb == k
        if a < 60 or lens[q].mean() > .4 or np.median(E[q]) > 9: m = np.where(cv2.dilate(q.astype(np.uint8), ELL(2)) > 0, 1, m)
        else: info["holes"] += 1
    return m.astype(np.float32), parts, dict(E=E, P=P, lab=lab, st=st, prior=prior, T=T), info


def classes(m, parts, x):
    """argmax of the part answers of this picture; what no part claims goes to the nearest claimed class. 2 px soft change-over"""
    g = np.maximum.reduce([parts[n] for n in ("hair", "snorkel mask", "snorkel", "watch", "strap", "flipper", "swim fin")]); lens = cv2.morphologyEx((parts["snorkel mask"] > .5).astype(np.uint8), cv2.MORPH_CLOSE, ELL(16)).astype(np.float32); g = np.maximum(g, lens)
    s = parts["white shorts"]; st = x["st"].copy()
    if x["T"] is not None: st = np.maximum(st, tube_map(x["T"], 1100))
    k = parts["skin"]; L = cv2.medianBlur(x["lab"][..., 0].astype(np.float32), 5)
    if x["T"] is not None:                                                    # around the fist brightness decides: watch and strap are near black, hand and forearm are not
        (a, _), (b, _2) = x["T"]; Y, X = np.mgrid[0:H, 0:W]; hand = (np.abs(X - (a[0] + a[1] * Y + b[0] + b[1] * Y) / 2) < 300) & (Y > 560) & (Y < 1000); f = cv2.dilate((m > .3).astype(np.uint8), ELL(20)) == 0; ref = np.median(L[560:1000][f[560:1000]])
        blk = cv2.morphologyEx((hand & (m > .5) & (L < .28 * ref)).astype(np.uint8), cv2.MORPH_OPEN, ELL(2)); blk = cv2.morphologyEx(blk, cv2.MORPH_CLOSE, ELL(6)); n, lb, stt, _ = comps(blk); keep = np.isin(lb, [q for q in range(1, n) if stt[q, 4] > 300]); w = np.maximum(parts["watch"], parts["strap"]); other = np.maximum.reduce([parts[q] for q in ("hair", "snorkel mask", "snorkel", "flipper", "swim fin")])
        lit = hand & (L > .6 * ref) & ((parts["hand"] > .5) | (k > .5)) & (st < .5) & (other < .5); g = np.where(lit, 0, g); g = np.where(keep, 1, g); k = np.where(keep, 0, k); s = np.where(keep, 0, s)
    g = np.maximum(g, st); V = np.stack([k, s * 1.02, g * 1.05], -1); V = np.stack([guided_filter(x["lab"][..., 0] / 100, V[..., c].astype(np.float32), 5, 4e-4) for c in range(3)], -1); c = V.argmax(-1); sure = (V.max(-1) > .5) & (m > .5)
    if sure.any(): _, idx = TS.edt(~sure, return_indices=True); c = c[idx[0], idx[1]]
    o = np.stack([(c == j).astype(np.uint8) for j in range(3)], -1)
    for j in range(3):                                                        # crumbs of one class inside another
        n, lb, stt, _ = comps(o[..., j] & (m > .5))
        for q in range(1, n):
            if stt[q, 4] < 120: r = lb == q; ring = (cv2.dilate(r.astype(np.uint8), ELL(3)) > 0) & ~r & (m > .5); o[r] = 0; o[r, int(o[ring].sum(0).argmax()) if ring.any() else j] = 1
    o = cv2.GaussianBlur(o.astype(np.float32), (0, 0), .9); return o / np.maximum(o.sum(-1, keepdims=True), 1e-3)


def crumbs(m):
    n, l, s, _ = comps(m > .5); bad = [k for k in range(1, n) if s[k, 4] < 250]
    if not bad: return m
    r = cv2.dilate(np.isin(l, bad).astype(np.uint8), ELL(3)) > 0; keep = cv2.dilate(((l > 0) & ~np.isin(l, bad)).astype(np.uint8), ELL(1)) > 0; return np.where(r & ~keep, 0, m)


def one(i):
    cv2.setNumThreads(1); m, p, x, info = merge(i); m = crumbs(m); c = classes(m, p, x); n = i if i == "still" else f"{i:04d}"
    cv2.imwrite(str(WORK / "mask" / f"{n}.png"), (m * 255 + .5).astype(np.uint8)); cv2.imwrite(str(WORK / "cls" / f"{n}.png"), (c[..., ::-1] * 255 + .5).astype(np.uint8)); return i, info


if __name__ == "__main__":
    [(WORK / d).mkdir(exist_ok=True) for d in ("mask", "cls")]; F = [v if v == "still" else int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else json.loads((WORK / "used.json").read_text())
    with Pool(int(sys.argv[1])) as P:
        f = WORK / "tube.json"; J = json.loads(f.read_text()) if f.exists() else {}
        for i, info in P.imap(one, F): t = info.pop("T", None); J.update({str(i): t} if t else {}); print(i, info, flush=True)
        f.write_text(json.dumps(J))
