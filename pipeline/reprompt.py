"""Finds body pieces a frame's mask lost and asks SAM again ON THAT FRAME with clicks (blink.py --clicks, sam_fix.py and chunks.py in one, driven by the clean plate; up to 3 rounds).
Where to click: areas outside the mask, within 400 px, that differ from the clean plate (> 3 L* brighter, > 4 L* darker, > 3.5 in colour) AND have a sharp edge that the plate has not
(limbs: edge strength p90 >= 1.3; glow of the white shorts (bluish) and soft shadows stay below .7; soft pieces that are brighter AND yellower than the plate right beside him are hazy skin); solid pieces of the frame's own part masks; compact dark blobs (shoes) where the plate is unknown.
Negative clicks: solid patches inside the mask that equal the plate and that none of the frame's part masks calls his (gaps between arm and body).  Only SAM's answer changes the mask, never the plate.  -> work/sam_fix/NNNN.png
   python -m pipeline.reprompt --scan n [--frames ..]      list -> work/reprompt.json
   python -m pipeline.reprompt --run k n [--threads t]     re-prompt the listed frames"""
import argparse, json, time
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK, edge as ED
from .bglook import lab
g = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s); FIX = WORK / "sam_fix"; NEED = {"shoe": .4, "skin": .45, "shorts": .6, "hair": .6, "snorkel": .5, "snorkel mask": .6, "wristwatch": .5}


def grad(c): c = g(c, 1.0); return np.hypot(cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)) / 8


def maps(i):
    I = lab(g(load16(WORK / "roi" / f"{i:04d}.png"), .8)); P, known = ED.plate_rgb(i); p = lab(g(P, .8)); return I, p, cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def hint(i):
    """where the nearest frames with an unbroken body have him, moved here by optical flow: only used to choose WHERE to click, never as a mask"""
    U = PL.used(); k = U.index(i); acc = []; r = PL.roi(i); H, W = r[3] - r[1], r[2] - r[0]
    from . import qa_masks as Q
    for dr in (-1, 1):
        for st_ in range(1, 7):
            if not 0 <= k + dr * st_ < len(U): break
            j = U[k + dr * st_]; m = MK.sam_mask(j)
            if m is None: continue
            _, _, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8)); a = st[1:, 4]
            if a.max() < .985 * a.sum(): continue
            rj = PL.roi(j); sc = .5; w = [max(r[0], rj[0]), max(r[1], rj[1]), min(r[2], rj[2]), min(r[3], rj[3])]; g0, _ = Q.view(i, m, w, sc) if m.shape == (H, W) else Q.view(i, np.zeros((H, W), np.float32), w, sc); g1, m1 = Q.view(j, m, w, sc); d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g0, g1, None); X, Y = np.meshgrid(np.arange(g0.shape[1], dtype=np.float32), np.arange(g0.shape[0], dtype=np.float32)); q = cv2.remap(m1.astype(np.float32), X + d[..., 0], Y + d[..., 1], cv2.INTER_LINEAR)
            o = np.zeros((H, W), np.float32); q = cv2.resize(q, (w[2] - w[0], w[3] - w[1])); o[w[1] - r[1]:w[3] - r[1], w[0] - r[0]:w[2] - r[0]] = q; acc.append((1.0 / st_, o)); break
    return sum(a * o for a, o in acc) / sum(a for a, _ in acc) if acc else np.zeros((H, W), np.float32)


HINT = {}


def links(i, al, z, amin=250, q=3):
    """a shoe or hand that hangs in the water: the shin / forearm between has the colour of the seabed.  Cheapest path from the piece to the body through SAM's own weak answers for this frame (+ hint) -> clicks along it"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import dijkstra
    b = (al > .5).astype(np.uint8); n, lb, st, _ = cv2.connectedComponentsWithStats(b); out = []
    if n <= 2: return out
    big = 1 + int(st[1:, 4].argmax()); r = PL.roi(i); isl = [k for k in range(1, n) if k != big and st[k, 4] >= amin]
    if not isl: return out
    if i not in HINT: HINT.clear(); HINT[i] = hint(i)
    sk = MK.parts(i, z)["skin"][0]; p = np.maximum.reduce([MK.to_roi(z[k], z["cb"], i) for k in ("det", "ref", "un") if k in z] + ([.9 * sk] if sk is not None else [])); ys, xs = np.nonzero(b); y0, y1, x0, x1 = max(ys.min() - 30, 0), ys.max() + 30, max(xs.min() - 30, 0), xs.max() + 30; s = np.s_[y0:y1:q, x0:x1:q]; c = 1 / (.05 + cv2.GaussianBlur(p, (0, 0), 1.5)[s] + .5 * HINT[i][s]); L = lb[s]; c = np.where(L > 0, .05, c); h, w = c.shape; id_ = np.arange(h * w).reshape(h, w); E = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)): a_ = np.s_[0:h - dy, max(-dx, 0):w - max(dx, 0)]; b_ = np.s_[dy:h, max(dx, 0):w - max(-dx, 0)]; E.append((id_[a_].ravel(), id_[b_].ravel(), (.5 * (c[a_] + c[b_]) * np.hypot(dy, dx)).ravel()))
    I_, J_, V_ = [np.concatenate(v) for v in zip(*E)]; G = coo_matrix((V_, (I_, J_)), shape=(h * w, h * w)).tocsr(); src = np.flatnonzero(L.ravel() == big); D_, pre = dijkstra(G, directed=False, indices=src[::7], min_only=True, return_predecessors=True)[:2]
    for k in isl:
        v = np.flatnonzero(L.ravel() == k)
        if not len(v): continue
        t = v[D_[v].argmin()]; P = []
        while t >= 0: P.append(t); t = pre[t]
        P = np.array(P); fr = L.ravel()[P] == 0; e = np.flatnonzero(np.diff(np.concatenate([[0], fr.astype(int), [0]])))
        for a_, b_ in zip(e[::2], e[1::2]):
            seg = P[a_:b_]; yy, xx = seg // w * q + y0, seg % w * q + x0; ln = float(np.hypot(np.diff(yy), np.diff(xx)).sum()) + q; m = int(np.clip(np.ceil(ln / 34), 1, 5))
            for j in range(m): u = int((j + .5) / m * len(seg)); cy, cx = int(yy[u]), int(xx[u]); out.append(dict(kind="link", area=int(max(ln / m, 12) * 30), x=int(cx + r[0]), y=int(cy + r[1]), rad=5.0, box=[int(xx.min() + r[0] - 18), int(yy.min() + r[1] - 18), int(xx.max() + r[0] + 18), int(yy.max() + r[1] + 18)], d=[0, 0, 0], edge=[0, 0, 0], gap=round(ln), official=0, plant=False, free=False, limb=True, len=round(ln), piece=int(st[k, 4])))
    return out


def find(i, al, M=None):
    """-> positive pieces [dict(kind, area, x, y (source px, a point inside), box, limb, official, ...)], negative patches; al = mask or alpha (float, ROI)"""
    I, p, kn = M or maps(i); r = PL.roi(i); D = I - p; dist = cv2.distanceTransform((al <= .5).astype(np.uint8), cv2.DIST_L2, 5); near = (dist > 4) & (dist < 400); gi, gp = sum(grad(I[..., c]) for c in range(3)), sum(grad(p[..., c]) for c in range(3)); op = lambda q, k=3: cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(k)); off = np.zeros(al.shape, np.uint8); H, W = al.shape
    for q in ((D[..., 0] > 3) & near & kn, (D[..., 0] < -6) & near & kn):
        c, lb, st, _ = cv2.connectedComponentsWithStats(op(q))
        for k in range(1, c): off[lb == k] = st[k, 4] >= 150
    ch = np.hypot(D[..., 1], D[..., 2]) > 3.5; hit = op((D[..., 0] > 3) & near & kn) | op((D[..., 0] < -4) & near & kn) | op(ch & near & kn); Lb = g(I[..., 0], 1.2); med = np.median(Lb[near & (dist < 200)]) if (near & (dist < 200)).any() else 42; dk = op((Lb < min(36.0, med - 5)) & near & ~kn & (dist < 260), 5); z = MK.load(i); part = np.zeros_like(hit); mine = np.zeros(al.shape, np.float32)
    for n, (m, sc) in MK.parts(i, z).items():
        if m is not None and len(np.atleast_1d(sc)) and np.max(sc) >= .3: mine = np.maximum(mine, m)
        if m is not None and len(np.atleast_1d(sc)) and np.max(sc) >= NEED[n]: part |= op((m > .5) & (al < .5) & (dist < 160), 3)
    raw = MK.to_roi(MK.combine(z), z["cb"], i) if "det" in z else np.zeros_like(mine); gone = op((raw > .5) & (al < .5) & (dist > 4) & (dist < 200), 3) & (hit == 0)      # what SAM answered for this frame but the clean-up dropped because it hangs loose (a hand whose forearm has the colour of the sand)
    out = []; pl = PL.plant_at(i)
    for kind, q in (("plate", hit), ("dark", dk), ("part", part & (hit == 0)), ("sam", gone)):
        c, lb, st, _ = cv2.connectedComponentsWithStats(q)
        for k in range(1, c):
            if st[k, 4] < 150: continue
            x, y, w, h, A = st[k]; s = np.s_[max(y - 8, 0):y + h + 8, max(x - 8, 0):x + w + 8]; m = (lb[s] == k).astype(np.uint8); ring = (cv2.dilate(m, MK.ELL(4)) > 0) & (cv2.erode(m, MK.ELL(2)) == 0) & (dist[s] > 7); e = np.percentile(gi[s][ring], [50, 90]) if ring.sum() > 20 else (0, 0); eb = np.percentile(gp[s][ring & kn[s]], 90) if (ring & kn[s]).sum() > 20 else 0; dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; v = np.unravel_index(int(dt.argmax()), dt.shape); d = np.median(D[s][m > 0], 0) if kind != "dark" else np.array([np.median(Lb[s][m > 0]) - med, 0, 0])
            sharp = (e[1] >= 1.3 and e[1] > 2 * eb) or (e[0] >= .6 and e[0] > 2 * eb) or (d[0] > 2.5 and d[2] > .8 and e[0] >= .3 and dist[s][m > 0].min() < 9); cx, cy = s[1].start + v[1] + r[0], s[0].start + v[0] + r[1]; plant = np.hypot(cx - pl[0], cy - pl[1]) < 130 and d[0] < 0; gap = float(dist[s][m > 0].min()); sp, pp = float(raw[s][m > 0].mean()), float(mine[s][m > 0].mean()); free = gap > 25 and A < 1200 and d[0] > 0 and max(w, h) < 45 and sp < .15 and pp < .3      # free = drifting particle
            out.append(dict(kind=kind, area=int(A), x=int(cx), y=int(cy), rad=round(float(dt.max()), 1), box=[int(x + r[0]), int(y + r[1]), int(x + w + r[0]), int(y + h + r[1])], d=[round(float(t), 1) for t in d], edge=[round(float(t), 2) for t in (*e, eb)], gap=round(gap), official=int((off[s] & m).sum()), plant=bool(plant), free=bool(free), limb=bool((sharp or ((A >= 250 or gap > 8) and max(sp, pp) > .35)) and not plant and not free) if kind in ("plate", "dark") else bool(np.abs(d).max() >= 1.2 or e[1] >= 1.0) if kind == "part" else bool(A >= 300 and (np.abs(d).max() >= .8 or sp > .7) and not plant)))      # a part mask over something that equals the plate is seabed or the plant
    B = np.dstack([g(D[..., c], 1.5) for c in range(3)]); c, lb, st, _ = cv2.connectedComponentsWithStats(op((B[..., 2] > 1.5) & (B[..., 0] > -2.5) & (dist > 2) & (dist < 45) & kn))      # hazy skin joined to him: as bright as the sand, only yellower (noise .3)
    for k in range(1, c):
        x, y, w, h, A = st[k]; s = np.s_[y:y + h, x:x + w]; m = lb[s] == k; dt = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; dl = np.median(D[s][m], 0)
        if A < 250 or dt.max() < 4 or dist[s][m].min() > 6 or (np.hypot(x + w / 2 + r[0] - pl[0], y + h / 2 + r[1] - pl[1]) < 130 and dl[0] < 0): continue
        q = np.argwhere(m).astype(np.float32); c0 = q.mean(0); ax = np.linalg.svd((q - c0)[::max(len(q) // 2000, 1)], full_matrices=False)[2][0]; t = (q - c0) @ ax; n = int(np.clip(round(np.ptp(t) / 90), 1, 5)); e = np.linspace(t.min(), t.max() + 1e-3, n + 1)      # one click per 90 px along the strip
        for j in range(n):
            u = q[(t >= e[j]) & (t < e[j + 1])].astype(int)
            if len(u) < 80: continue
            v = u[int(dt[u[:, 0], u[:, 1]].argmax())]; lo, hi = u.min(0), u.max(0); out.append(dict(kind="hazy", area=len(u), x=int(v[1] + x + r[0]), y=int(v[0] + y + r[1]), rad=round(float(dt[v[0], v[1]]), 1), box=[int(lo[1] + x + r[0]), int(lo[0] + y + r[1]), int(hi[1] + x + r[0] + 1), int(hi[0] + y + r[1] + 1)], d=[round(float(o), 1) for o in dl], edge=[0, 0, 0], gap=2, official=0, plant=False, free=False, limb=True))
    out += links(i, al, z)
    din = cv2.distanceTransform((al > .5).astype(np.uint8), cv2.DIST_L2, 5); same = op((np.sqrt((g(D[..., 0], 1.5) ** 2 + g(D[..., 1], 1.5) ** 2 + g(D[..., 2], 1.5) ** 2)) < 1.3) & (din > 3) & kn, 4); c, lb, st, _ = cv2.connectedComponentsWithStats(same); neg = []
    for k in range(1, c):
        if st[k, 4] < 350: continue
        if mine[lb == k].mean() > .35: continue                         # SAM's own part masks call it his: shins and forearms match the seabed
        hold = (al > .5).astype(np.uint8); cnt = lambda q: int((cv2.connectedComponentsWithStats(q)[2][1:, 4] >= 250).sum()); n0 = cnt(hold); hold[cv2.dilate((lb == k).astype(np.uint8), MK.ELL(6)) > 0] = 0
        if cnt(hold) > n0: continue                                     # it carries a hand or a shoe: a sand-coloured shin / forearm, not seabed
        dt = cv2.distanceTransform((lb == k).astype(np.uint8), cv2.DIST_L2, 5); v = np.unravel_index(int(dt.argmax()), dt.shape); neg.append(dict(area=int(st[k, 4]), x=int(v[1] + r[0]), y=int(v[0] + r[1]), rad=round(float(dt.max()), 1)))
    return out, neg


def scan_one(a):
    i, src = a; cv2.setNumThreads(1)
    if src == "alpha": al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255
    else: al = MK.sam_mask(i)
    return i, *find(i, al)


def scan(n, frames, src):
    fr = [i for i in frames if (WORK / "plate" / f"{i:04d}.npz").exists() and (WORK / "sam" / f"{i:04d}.npz").exists()]
    with Pool(n) as P: R = {i: (p, q) for i, p, q in P.imap_unordered(scan_one, [(i, src) for i in fr], chunksize=2)}
    todo = {str(i): dict(pos=[v for v in R[i][0] if v["limb"]], neg=R[i][1]) for i in sorted(R) if any(v["limb"] for v in R[i][0]) or R[i][1]}; (WORK / "reprompt.json").write_text(json.dumps(todo)); glow = sum(v["official"] >= 150 and not v["limb"] for i in R for v in R[i][0]); print(f"{len(fr)} frames scanned: {len(todo)} to re-prompt; flagged areas without a sharp edge (glow, shadow): {glow}; plant {sum(v['plant'] for i in R for v in R[i][0])}, particles {sum(v['free'] for i in R for v in R[i][0])}")
    for i in list(todo)[:70]: print("  ", i, f"t{int(i) / PL.FPS:.2f}", "; ".join(f"+{v['kind']} {v['area']}px@{v['x']},{v['y']} gap{v['gap']} d{v['d'][0]:+.0f} e{v['edge'][1]:.1f}" for v in todo[i]["pos"][:5]), "; ".join(f"-{v['area']}px@{v['x']},{v['y']}" for v in todo[i]["neg"][:4]))


def blinks():
    """pieces that both neighbours have and this frame lacks (work/blink.json, "missing") join the click list of their own frame; "extra" pieces that also equal the clean plate are dropped"""
    B = json.loads((WORK / "blink.json").read_text()); T = json.loads((WORK / "reprompt.json").read_text()); n = 0; cut = []
    for i, L in B.items():
        for nm, A, x, y in L:
            if nm == "missing":
                if any(v["box"][0] - 10 <= x <= v["box"][2] + 10 and v["box"][1] - 10 <= y <= v["box"][3] + 10 for v in T.get(i, {}).get("pos", [])): continue
                e = np.sqrt(A) / 2 + 8; T.setdefault(i, dict(pos=[], neg=[]))["pos"].append(dict(kind="blink", area=A, x=x, y=y, rad=round(float(.45 * np.sqrt(A / np.pi)), 1), box=[int(x - e), int(y - e), int(x + e), int(y + e)], d=[0, 0, 0], edge=[0, 0, 0], gap=0, official=0, plant=False, free=False, limb=True)); n += 1
            elif any(np.hypot(v["x"] - x, v["y"] - y) < 60 for v in T.get(i, {}).get("neg", [])): cut.append((i, x, y, A))
    for i in sorted({c[0] for c in cut}):
        cur = MK.sam_mask(int(i)); r = PL.roi(int(i)); I, p, kn = maps(int(i)); same = (np.sqrt((np.dstack([g((I - p)[..., c], 1.5) for c in range(3)]) ** 2).sum(-1)) < 1.6) & kn & (cur > .5)
        for _, x, y, A in [c for c in cut if c[0] == i]: z = np.zeros(cur.shape, np.uint8); cv2.circle(z, (x - r[0], y - r[1]), int(1.8 * np.sqrt(A / np.pi) + 6), 1, -1); m = cv2.morphologyEx((same & (z > 0)).astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(3)); m = cv2.dilate(m, MK.ELL(4)); cur = np.where(m > 0, 0, cur); T[i]["neg"] = [v for v in T[i]["neg"] if np.hypot(v["x"] - x, v["y"] - y) >= 60]
        FIX.mkdir(exist_ok=True); cv2.imwrite(str(FIX / f"{int(i):04d}.png"), (np.clip(cur, 0, 1) * 255 + .5).astype(np.uint8))
    T = {i: T[i] for i in sorted(T, key=int) if T[i]["pos"] or T[i]["neg"]}; (WORK / "reprompt.json").write_text(json.dumps(T)); print(f"blinks: {n} clicks added, sand patches dropped: {cut}; {len(T)} frames to re-prompt")


def run(k, n, th, frames=None, keep=False):
    # keep: only the listed clicks (two crops), nothing looked up again
    import torch; from . import sam_frames as SF; torch.set_num_threads(th); torch.set_flush_denormal(True); cv2.setNumThreads(1); FIX.mkdir(exist_ok=True); T = json.loads((WORK / "reprompt.json").read_text()); todo = [i for i in T if frames is None or int(i) in frames][k::n]; S = SF.Sam() if todo else None; log = {}; t0 = time.time()
    for c, key in enumerate(todo):
        i = int(key); r = PL.roi(i); cur = MK.sam_mask(i).astype(np.float32); pos, neg0 = list(T[key]["pos"]), list(T[key]["neg"]); roi = load16(WORK / "roi" / f"{i:04d}.png"); M = maps(i); diff = (np.sqrt(((M[0] - M[1]) ** 2).sum(-1)) > 1.6) | ~M[2]; note = []; H, W = cur.shape; A0 = (cur > .5).sum(); safe = [(v["x"], v["y"]) for v in pos if v["kind"] in ("blink", "link")]      # confirmed by both neighbours or needed as a link: no negative click there
        for rd, mg in enumerate((.15, .35) if keep else (.15, .35, None)):
            if rd and not keep: a, b_ = find(i, cur, M); old = {(v["x"] // 40, v["y"] // 40): v.get("tries", []) for v in pos + neg0}; pos, neg0 = [v for v in a if v["limb"]], b_; [v.setdefault("tries", list(old.get((v["x"] // 40, v["y"] // 40), []))) for v in pos + neg0]      # look again: sand beside a shoe that is now in the mask has no sharp edge any more
            if not pos and not neg0: break
            ys, xs = np.nonzero(cur > .5); b = np.array([xs.min() + r[0], ys.min() + r[1], xs.max() + r[0], ys.max() + r[1]], float)
            if mg is None:                                              # last round: a close look at the first open piece only
                q = (pos or [dict(box=[v["x"] - 40, v["y"] - 40, v["x"] + 40, v["y"] + 40]) for v in neg0])[0]["box"]; cx, cy, hs = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2, max(q[2] - q[0], q[3] - q[1]) * .5 + 140; cb = tuple(int(v) for v in (max(cx - hs, r[0]), max(cy - hs, r[1]), min(cx + hs, r[2]), min(cy + hs, r[3])))
            else:
                for v in pos: b = np.array([min(b[0], v["box"][0]), min(b[1], v["box"][1]), max(b[2], v["box"][2]), max(b[3], v["box"][3])])
                cb = SF.crop_box(b, i, mg)
            im = SF.stretch(roi[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]); S.image(im); nrm = lambda x, y: (float((x - cb[0]) / (cb[2] - cb[0])), float((y - cb[1]) / (cb[3] - cb[1]))); ins = lambda v: 0 < nrm(v["x"], v["y"])[0] < 1 and 0 < nrm(v["x"], v["y"])[1] < 1; sub = cur[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]; pr = cv2.resize(sub, (288, 288), interpolation=cv2.INTER_AREA); lg = np.log(np.clip(pr, 1e-3, 1 - 1e-3) / np.clip(1 - pr, 1e-3, 1)); N = SF.neg_points(im, pr, cb, i); P = [v for v in pos if ins(v)]; neg0 = [v for v in neg0 if all(np.hypot(v["x"] - x_, v["y"] - y_) > 90 for x_, y_ in safe)]; Q = [v for v in neg0 if ins(v)]; pp, qq = [nrm(v["x"], v["y"]) for v in P], [nrm(v["x"], v["y"]) for v in Q]; core = SF.core_points(pr, 4); full = [float(np.clip(v, 0, 1)) for v in (*nrm(b[0], b[1]), *nrm(b[2], b[3]))]; C = []
            if core: C += [("all", SF.sig(S.refine(lg, core[:3] + pp, N + qq)[0]), None), ("box", SF.sig(S.refine(None, core + pp, N + qq, full if mg is not None else None)[0]), None)]
            for v, u in zip(P, pp) if rd else ():                         # from round 2 on the piece on its own: hand, shoe, snorkel tip
                bx = [float(np.clip(t, 0, 1)) for t in (*nrm(v["box"][0] - 4, v["box"][1] - 4), *nrm(v["box"][2] + 4, v["box"][3] + 4))]; C.append(("piece", SF.sig(S.refine(None, [u], N + qq, bx)[0]), v))
            for nm, a, only in C:
                m = MK.to_roi(a * 255, cb, i); new = ((m > .5) & (cur <= .5)).astype(np.uint8); cc, lb, st, _ = cv2.connectedComponentsWithStats(new); inside = np.zeros((H, W), bool); inside[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]] = True; zone = np.zeros((H, W), np.uint8)
                for v in P + Q: cv2.circle(zone, (v["x"] - r[0], v["y"] - r[1]), int(2.2 * np.sqrt(v["area"] / np.pi) + 30), 1, -1)
                w = inside & (zone == 0) & (cur > .5); same = float((m[w] > .5).mean()) if w.sum() > 500 else 1.0
                for v in [only] if only else list(P):
                    if v not in pos: continue
                    q = np.s_[max(v["box"][1] - r[1], 0):v["box"][3] - r[1], max(v["box"][0] - r[0], 0):v["box"][2] - r[0]]; ly, lx = v["y"] - r[1], v["x"] - r[0]; core_ = cv2.circle(np.zeros((H, W), np.uint8), (lx, ly), max(int(.8 * v["rad"]), 3), 1, -1) > 0; hit = float((m[core_] > .5).mean()); ids = np.unique(lb[core_ & (new > 0)]); ids = ids[ids > 0]; add = np.isin(lb, ids); A = int(add.sum()); ev = float(diff[add].mean()) if A else 0; lim = max(3.0 * v["area"] + 1500, .02 * A0); link = v["kind"] == "link"; ok = hit > .7 and (link or v["kind"] == "blink" or ev > .5) and A < (75 * v["len"] + 1800 if link else lim if only or v["kind"] == "blink" else max(lim, .12 * A0)) and (only is not None or same > .93); v.setdefault("tries", []).append((nm, rd, round(hit, 2), A, round(ev, 2), round(same, 3)))
                    if ok: cur = np.where(cv2.dilate(add.astype(np.uint8), MK.ELL(3)) > 0, np.maximum(cur, m), cur); note.append(f"+{v['kind']}@{v['x']},{v['y']} {v['area']}->{A}px {nm}{rd}"); pos.remove(v)
                if only is None:
                    for v in list(Q):
                        if v not in neg0: continue
                        ly, lx = v["y"] - r[1], v["x"] - r[0]; core_ = cv2.circle(np.zeros((H, W), np.uint8), (lx, ly), max(int(.8 * v["rad"]), 3), 1, -1) > 0; hit = float((m[core_] > .5).mean()); rem = ((m < .5) & (cur > .5)).astype(np.uint8); _, l2 = cv2.connectedComponents(rem); ids = np.unique(l2[core_ & (rem > 0)]); ids = ids[ids > 0]; cut = np.isin(l2, ids); A = int(cut.sum()); ev = float((~diff)[cut].mean()) if A else 0; v.setdefault("tries", []).append((nm, rd, round(hit, 2), A, round(ev, 2), round(same, 3)))
                        if hit < .3 and same > .93 and ev > .5 and A < 3 * v["area"] + 1500: cur = np.where(cv2.dilate(cut.astype(np.uint8), MK.ELL(3)) > 0, np.minimum(cur, m), cur); note.append(f"-@{v['x']},{v['y']} {v['area']}->{A}px {nm}{rd}"); neg0.remove(v)
        if not keep: a, b_ = find(i, cur, M); pos = [v for v in a if v["limb"]]; neg0 = b_
        for v in () if keep else pos:                                                   # clicks failed: this frame's own SAM part mask (hair, shoe, skin ..) if it covers the piece
            q = np.s_[max(v["box"][1] - r[1] - 6, 0):v["box"][3] - r[1] + 6, max(v["box"][0] - r[0] - 6, 0):v["box"][2] - r[0] + 6]; w = diff[q] & (cur[q] <= .5) & (cv2.distanceTransform((cur <= .5).astype(np.uint8), cv2.DIST_L2, 5)[q] > 4); best = (.6, None, None)
            for n_, (m, sc) in MK.parts(i).items():
                if m is not None and len(np.atleast_1d(sc)) and np.max(sc) >= .3 and w.sum() > 100 and (m[q] > .5)[w].mean() > best[0]: best = (float((m[q] > .5)[w].mean()), n_, m)
            if best[1] is None: continue
            _, lb = cv2.connectedComponents(((best[2] > .5) & (cur <= .5)).astype(np.uint8)); sub_ = np.zeros((H, W), bool); sub_[q] = w; ids = np.unique(lb[sub_]); add = np.isin(lb, ids[ids > 0]); A = int(add.sum())
            if A < 3 * v["area"] + 1500 and diff[add].mean() > .5: cur = np.where(cv2.dilate(add.astype(np.uint8), MK.ELL(3)) > 0, np.maximum(cur, best[2]), cur); note.append(f"+{v['kind']}@{v['x']},{v['y']} {v['area']}->{A}px part:{best[1]}")
        if any("part:" in t for t in note): a, b_ = find(i, cur, M); pos = [v for v in a if v["limb"]]; neg0 = b_
        if note: cv2.imwrite(str(FIX / f"{i:04d}.png"), (np.clip(cur, 0, 1) * 255 + .5).astype(np.uint8))
        log[i] = dict(done=note, open=pos, open_neg=neg0); print(f"[re{k}] {c + 1}/{len(todo)} f{i}", "; ".join(note) or "-", "| open:", [(v["kind"], v["area"], v["x"], v["y"], v["d"][0], v["edge"][1]) for v in pos], [(v["area"], v["x"], v["y"]) for v in neg0], f"{(time.time() - t0) / (c + 1):.0f}s/frame", flush=True)
    (WORK / f"reprompt_log_{k}.json").write_text(json.dumps(log)); print(f"[re{k}] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scan", type=int); ap.add_argument("--run", nargs=2, type=int); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--frames"); ap.add_argument("--blinks", action="store_true"); ap.add_argument("--src", default="sam"); ap.add_argument("--keep", action="store_true"); a = ap.parse_args(); fr = [int(v) for v in a.frames.split(",")] if a.frames else None
    if a.scan: scan(a.scan, fr or PL.used(), a.src)
    if a.blinks: blinks()
    if a.run: run(*a.run, a.threads, fr, a.keep)
