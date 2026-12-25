"""Final matte and class maps of one picture at output size (1080x1920), only from that picture's own data: SAM answers, MatAnyone matte, stick
lines and colours. Order: SAM consensus -> soft matte limited to it -> limbs SAM lost (body-dark or sun-lit skin that touches him) -> holes with
water seen through him -> the stick as a straight tapered tube -> edge() -> gear / skin map.
   python -m pipeline.alpha916 k n [--frames a,b] | --decide | --second   -> work/oa/NNNN.png (alpha), _g.png (gear), _c.png (regions), .json (what was changed)"""
import argparse, json, sys, time
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, matte as MT, tested as TS
OW, OH = 1080, 1920; OUT = WORK / "oa"; ELL = MK.ELL; PRT = MK.PARTS
UV = np.stack(np.meshgrid(np.arange(OW, dtype=np.float32), np.arange(OH, dtype=np.float32)), -1)
GEAR = {"shorts": .4, "flipper": .45, "snorkel mask": .36, "snorkel": .3, "hair": .3, "bracelet": .25}
sc = lambda M: float(np.hypot(M[0, 0], M[1, 0]))
_cam = {}


def cam(i):
    if not _cam: _cam.update({int(k): np.array(v) for k, v in json.loads((WORK / "cam.json").read_text()).items()})
    return _cam[i].copy()


def src_xy(M): P = UV @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32); return P[..., 0], P[..., 1]


def warp(a, M, r, inter=cv2.INTER_LANCZOS4, border=cv2.BORDER_REFLECT_101):
    """ROI array -> output pixels: a light pre-blur against aliasing, then one Lanczos resampling"""
    k = sc(M); M2 = M.copy(); M2[0, 2] -= r[0]; M2[1, 2] -= r[1]
    if k > 1.02: a = cv2.GaussianBlur(a, (0, 0), .42 * np.sqrt(k * k - 1))
    return cv2.warpAffine(a, M2, (OW, OH), flags=inter | cv2.WARP_INVERSE_MAP, borderMode=border)


def from288(m, cb, X, Y, sm=.6):
    """288x288 map of a SAM crop -> output pixels (0 outside the crop)"""
    u = (X - cb[0] + .5) * (288. / (cb[2] - cb[0])) - .5; v = (Y - cb[1] + .5) * (288. / (cb[3] - cb[1])) - .5
    o = cv2.remap(cv2.GaussianBlur(m.astype(np.float32), (0, 0), sm), u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); return np.where((u > -1) & (u < 288) & (v > -1) & (v < 288), np.clip(o, 0, 1), 0).astype(np.float32)


def water(L, away):
    """local water colour: diffused from the pixels `away` from him; computed at 1/4 size"""
    s = 4; l = cv2.resize(L, (OW // s, OH // s), interpolation=cv2.INTER_AREA); w = (cv2.resize(away.astype(np.float32), (OW // s, OH // s), interpolation=cv2.INTER_AREA) > .99).astype(np.float32); P = np.zeros_like(l); done = np.zeros(w.shape, bool)
    for g in (6, 15, 40, 110):
        n = cv2.GaussianBlur(w, (0, 0), g); q = ~done & (n > .06); P[q] = (cv2.GaussianBlur(l * w[..., None], (0, 0), g) / np.maximum(n, 1e-4)[..., None])[q]; done |= q
    P[~done] = np.median(l[w > 0], 0) if (w > 0).any() else l.mean((0, 1)); return cv2.resize(cv2.GaussianBlur(P, (0, 0), 3), (OW, OH), interpolation=cv2.INTER_LINEAR)


def local_max(y, k, him):
    """local water brightness of the missed-limb test: maximum over ~130 photo px, blurred; him = pixels that are not water (the shine of the stick)"""
    s = 8; q = cv2.resize(y, (OW // s, OH // s), interpolation=cv2.INTER_AREA); w = cv2.resize((~him).astype(np.float32), (OW // s, OH // s), interpolation=cv2.INTER_AREA) > .99; r = int(round(65 * k / s)); mx = lambda v: cv2.dilate(v, np.ones((2 * r + 1,) * 2, np.uint8)); a = mx(np.where(w, q, 0)); a = np.where(a > 0, a, mx(q)); return cv2.resize(cv2.GaussianBlur(a, (0, 0), r / 2), (OW, OH), interpolation=cv2.INTER_LINEAR)


def tube(i, z, X, Y, k):
    """(stick alpha, zone below the ring where only the tube counts as stick, ring y in the source)"""
    f = WORK / "stick" / f"{i:04d}.json"; s = json.loads(f.read_text()) if f.exists() else MK.stick_fit(i, z); m = from288(z[f"p{MK.STK}"].astype(np.float32) / 255, z["cb"], X, Y) if max(z[f"s{MK.STK}"].tolist(), default=0) >= .3 else np.zeros((OH, OW), np.float32)
    if s is None: return m, np.zeros((OH, OW), bool), None
    up = Y < s["ring"] + 30; n, lab = cv2.connectedComponents(((m > .25) & up).astype(np.uint8)); on = np.unique(lab[(np.abs(Y - s["ring"]) < 45) & (X > MK.edge_x(s, "left", Y) - 30) & (X < MK.edge_x(s, "right", Y) + 30)]); m = np.where(up & ~np.isin(lab, on[on > 0]), 0, m)
    l, r = X - MK.edge_x(s, "left", Y), MK.edge_x(s, "right", Y) - X; a = MK.tube_alpha(s, X, Y, k); u = np.clip((Y - s["ring"]) / 14., 0, 1)
    m = TS.ss(.3, .7, m); return (np.where(Y > s["ring"] - 30, np.maximum(m * (1 - u), a), m)).astype(np.float32), (l > -70) & (r > -70) & (Y > s["ring"] + 14), s["ring"]


def comps(b, amin):
    n, lab, st, ce = cv2.connectedComponentsWithStats(b.astype(np.uint8)); return [(lab == j, int(st[j, 4]), (int(ce[j, 0]), int(ce[j, 1]))) for j in range(1, n) if st[j, 4] >= amin]


def compute(i, M, L, rgb, dec=None):
    """L = Lab, rgb = the picture at output size -> dict(a, gear, matte, sam, stick, info) or None without a diver; dec = decisions about the doubtful
    regions from decide() (second pass)"""
    t = i / PL.FPS
    if t >= PL.GONE + .1 or not (WORK / "sam" / f"{i:04d}.npz").exists(): return None
    z = MK.load(i)
    if "det" not in z: return None
    X, Y = src_xy(M); k = sc(M); kp = PL.FW / TS.W / k; cb = z["cb"].astype(float); P3 = [from288(z[q].astype(np.float32) / 255, cb, X, Y) for q in ("det", "ref", "un")]; lo3, hi3 = np.minimum.reduce(P3), np.maximum.reduce(P3); part = MK.parts288(z); info = dict(cand=[]); hz = head_zone(z, cb, X, Y)
    T, zone, ring = tube(i, z, X, Y, k); body = np.median(np.stack(P3), 0); keep = arm_in_front(body, T, zone); g0 = L[..., 0] / 100; acc = np.zeros_like(T); wa = np.zeros_like(T)
    for w, a, c in MT.matte(i):
        u, v = ((X - c[0] + .5) / c[2] - .5).astype(np.float32), ((Y - c[1] + .5) / c[2] - .5).astype(np.float32); hh, ww = a.shape; ok = np.clip(np.minimum(np.minimum(u, ww - 1 - u) / 12, (hh - 1 - v) / 12), 0, 1); acc += w * ok * np.clip(cv2.remap(a, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1); wa += w * ok
    joined = from288(one_body(z), cb, X, Y) > .5; tidy = lambda v: np.maximum(np.where(joined, v, MK.clean(v, .004, .0002)), T); S0 = np.where(zone, np.where(keep, body, 0), from288(MK.combine(z), cb, X, Y)); S = np.where(zone, S0, np.clip(S0 + .35 * wa * (2 * acc - 1) * (1 - np.abs(2 * S0 - 1)), 0, 1))          # where SAM is undecided the matte of this very picture settles it
    # soft matte, limited to the picture's own SAM mask dilated by 6 px; solid where all SAM answers agree
    S = tidy(np.maximum(S, T).astype(np.float32)); b = S > .5; b0 = np.maximum(S0, T) > .5
    if b.sum() < 500 or t > PL.GONE: return None
    cap = np.clip(cv2.GaussianBlur(cv2.dilate(b.astype(np.uint8), ELL(6)).astype(np.float32), (0, 0), 1.2), 0, 1); core = cv2.erode((b & ((lo3 > .5) | (T > .9))).astype(np.uint8), ELL(7)) > 0; m = np.clip(guided_filter(g0, b.astype(np.float32), 4, 3e-4), 0, 1); m = acc + (1 - wa) * m; info["matte"] = round(float(wa.max()), 2); sam = b.copy(); m = np.where(core, np.maximum(m, .999), np.minimum(m, cap)); state = (m >= .5).astype(np.uint8)[::2, ::2]

    def weight(kind, q, A, p, score, force=False):
        """0..1: how much a doubtful region is taken for him (limb) or for water (hole); own score, or the decision steadied over the neighbours"""
        C = info["cand"]; c = float(TS.ss(-.5, .5, np.float64(score))); near = [d for d in dec or [] if d[0] == kind and np.hypot(d[1] - p[0], d[2] - p[1]) < max(14, .3 * A ** .5)]
        if near: c = min(near, key=lambda d: np.hypot(d[1] - p[0], d[2] - p[1]) + 10 * abs(np.log(d[3] / A)))[4]
        eye = by_eye(i, kind, p, A); c = 1. if force else c if eye is None else float(eye) if kind in ("lit", "dark") else 1 - float(eye); C.append((kind, *p, A, round(float(score), 2), round(c, 3)))
        if len(C) < 250: state[q[::2, ::2]] = 1 + len(C)
        return c
    # local colours: water around him, his own dark body
    y = luma(rgb).astype(np.float32); Pw = water(L, cv2.dilate((b | (m > .1)).astype(np.uint8), ELL(12)) == 0); W = local_max(y, kp, cv2.dilate((b | (m > .1)).astype(np.uint8), ELL(3)) > 0); r = y / np.maximum(W, 1e-3); dk = r < .42; q = (core & dk & ~zone).astype(np.float32); n = cv2.GaussianBlur(q, (0, 0), 25); Fg = np.median(L[core & ~zone], 0) if (core & ~zone).any() else np.array([8, -6, -3.]); F = np.where(n[..., None] > .05, cv2.GaussianBlur(L * q[..., None], (0, 0), 25) / np.maximum(n, .05)[..., None], Fg).astype(np.float32)
    d = Pw - F; mix = ((L - F) * d).sum(-1) / np.maximum((d * d).sum(-1), 60); res = np.linalg.norm(L - F - mix[..., None] * d, axis=2); sk = from288(part["skin"][0], cb, X, Y); sup = np.maximum.reduce([hi3, acc * (wa > .5), sk] + [from288(part[n][0], cb, X, Y) for n in GEAR if max(part[n][1], default=0) >= GEAR[n]])
    # limbs that SAM lost: body-dark or sun-lit skin blobs that touch him. One bright bubble nearby lifts the local maximum, so a dark limb is also clearly
    # darker than the water right there. From t 3 to the roll-over every such dark area belongs to him, elsewhere one answer or part has to support it
    dko = dk & (L[..., 0] < .6 * Pw[..., 0]); clear = 3. <= t < 16.3; lit = (L[..., 2] - Pw[..., 2] > 8) & (res > 7) & (L[..., 0] > 20); add = np.zeros_like(m); touch = cv2.dilate((m > .5).astype(np.uint8), ELL(2)) > 0
    if t < 15.6:                                               # measured on the whole clip: until then nothing but him is darker than L* 10, so a black blob is always he, touching or not
        for q, A, p in comps(cv2.morphologyEx(((cv2.GaussianBlur(L[..., 0], (0, 0), 1.) < 8.5) & (m < .5) & ~zone).astype(np.uint8), cv2.MORPH_OPEN, ELL(3)), 150): q = (cv2.dilate(q.astype(np.uint8), ELL(3)) > 0) & (r < .5) & (m < .9) & ~zone; weight("dark", q, int(q.sum()), p, 3., True); add = np.maximum(add, q.astype(np.float32))
        touch |= cv2.dilate((add > .5).astype(np.uint8), ELL(2)) > 0
    for nm, key in (("dark", (r < (.5 if clear else .42)) & ((L[..., 0] < .65 * Pw[..., 0]) | (acc * wa > .7)) & (add < .5) if t < 17.35 else np.zeros_like(dk)), ("lit", lit)):
        for q, A, p in comps(cv2.morphologyEx((key & (m < (.9 if nm == "dark" and clear else .5)) & ~zone).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)), 90):
            if not (q & touch).any() or A > 60000: continue
            u = float(np.median(sup[q])); rq = float(np.median(r[q])); thin = nm == "lit" and hz[q].mean() < .3 and cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 3).max() < 6
            q3, w3 = np.median(L[q], 0), np.median(Pw[q], 0); fringe = 8 * float(TS.ss(2., 5., np.float64(w3[1] - q3[1]))) * (q3[0] > .7 * w3[0])         # as bright as the water but greener: the lens's colour fringe on the water, not skin (skin is less green)
            c = weight(nm, q, A, p, 10 * (u - (.14 if thin else .35)) - fringe if nm == "lit" else np.clip((.42 - rq) / .03 + .5, -2, 3) if clear else 10 * (u - .22), nm == "dark" and clear and int((q & dko).sum()) >= 200)
            if c > .02: add = np.maximum(add, q * c)
    if add.any(): q = add > 0; e = cv2.morphologyEx((q | (m > .5)).astype(np.uint8), cv2.MORPH_CLOSE, ELL(2)) > 0; m = np.maximum(m, cv2.GaussianBlur((e * cv2.dilate(add.astype(np.float32), ELL(3))).astype(np.float32), (0, 0), .7)); sam |= add > .5
    # holes: water seen through him = a mixture of body and local water colour, told from sun-lit skin by the skin colours of this very picture
    ws = watch(z, cb, X, Y); h = TS.ss(.22, .78, mix) * (1 - TS.ss(1.15, 1.35, mix)) * (1 - TS.ss(5., 9., res)) * (d[..., 0] > 14); solid = ~zone & ~(cv2.dilate((T > .3).astype(np.uint8), ELL(2)) > 0) & ~ws; cand = [("hole", *q) for q in comps((h > .45) & (m > .5) & solid, 40)]
    n_, lab, st, ce = cv2.connectedComponentsWithStats((m < .5).astype(np.uint8), connectivity=4); cand += [("gap", lab == j, int(st[j, 4]), (int(ce[j, 0]), int(ce[j, 1]))) for j in range(1, n_) if 12 <= st[j, 4] < 12000 and st[j, 0] > 0 and st[j, 1] > 0 and st[j, 0] + st[j, 2] < OW and st[j, 1] + st[j, 3] < OH]        # and gaps the soft matte left inside him
    cl = np.logical_or.reduce([np.zeros_like(b)] + [q[1] for q in cand]); hue = skin_curve(L[(cv2.erode(((sk > .6) & (lo3 > .5) & (m > .95) & (T < .05)).astype(np.uint8), ELL(4)) > 0) & ~(cv2.dilate(cl.astype(np.uint8), ELL(3)) > 0)]); fill = np.zeros_like(m); carve = np.zeros_like(m); yb = cv2.GaussianBlur(L[..., 0], (0, 0), 1.)
    for nm, q, A, p in cand:
        l, e = np.median(L[q], 0), np.median((F + mix[..., None] * d)[q], 0); D = float((np.hypot(*(l[1:] - hue(l[0]))) if hue else 9.) - np.hypot(*(l[1:] - e[1:]))); pure = float(np.percentile(mix[q], 85)); v = sum(float(np.median(u[q])) < .5 for u in P3); q8 = q.astype(np.uint8); rim = (cv2.dilate(q8, ELL(7)) > 0) & ~(cv2.dilate(q8, ELL(3)) > 0); rd = float((yb[rim] < l[0] - 15).mean())
        pw = np.median(Pw[q], 0); s_ = (-9 if clear and float(np.median(r[q])) < .42 else 0) + 8 * float(TS.ss(2., 5., np.float64(pw[1] - l[1]))) * (l[0] > .7 * pw[0]) + hole_score(nm == "hole", D, v, pure, rd, t) + (3 if nm == "gap" else 2) * (float(np.median(hz[q])) > .5 and l[0] > .6 * float(np.median(Pw[..., 0][q]))); c = weight(nm, q, A, p, s_); big_ = cv2.dilate(q8, ELL(3)) > 0; carve = np.maximum(carve, h * big_ * c)        # hair, dive mask and snorkel are never as bright as the water
        if nm == "gap": fill = np.maximum(fill, big_ * (1 - c))
    m = np.maximum(m, cv2.GaussianBlur(fill.astype(np.float32), (0, 0), .7)) if fill.any() else m; m = m * (1 - carve)
    # align the soft edge with the picture, then the tested edge solve; stick, watch and sun-lit rims keep their own edge
    band = cv2.dilate(((m > .02) & (m < .98)).astype(np.uint8), ELL(4)) > 0; m = np.where(band, np.clip(guided_filter(g0, m.astype(np.float32), 3, 1.5e-4), 0, 1), m); m = np.where(zone & ~keep, T, np.maximum(m, T)).astype(np.float32); a = TS.edge(L, m)[0]
    rim = TS.ss(4.5, 8.5, res) * TS.ss(4., 9., L[..., 2] - Pw[..., 2]); a = np.maximum(a, m * np.maximum(rim, ws)); a = np.where(zone & ~keep, T, np.maximum(a, T)) * (1 - carve * (T < .3)); a = np.maximum(a, fill); a = np.maximum(a, TS.ss(4., 9., cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5)) * m * ~zone); big = (MK.clean((a > .5).astype(np.float32), .002, 0) > .5) | ((a > .5) & joined); a = np.where(cv2.dilate((big | (add > .5)).astype(np.uint8), ELL(4)) > 0, a, 0).astype(np.float32)
    if t < 15.6:                                               # black seam between his arm and the stick, inside the zone that otherwise belongs to the tube alone
        q = cv2.morphologyEx(((cv2.GaussianBlur(L[..., 0], (0, 0), 1.) < 8.5) & zone & (a < .6)).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); n, lab, st, _ = cv2.connectedComponentsWithStats(q); a = np.maximum(a, cv2.GaussianBlur(cv2.dilate((np.isin(lab, 1 + np.flatnonzero(st[1:, 4] >= 60)) & (q > 0)).astype(np.float32), ELL(1)), (0, 0), .8))
        a = np.maximum(a, seam(a, L, zone, Pw[..., 0]))
    if t > 19.3 and i in PL.means(): a = np.maximum(a, trail(a, L, F))
    a = np.clip(1.06 * a - .02, 0, 1)                           # his interior is solid: a value of .95 there would let the grade borrow its colour from a neighbour
    # the two mask tests of the brief on this picture: agreement with SAM, body-dark areas that touch the alpha from outside
    o = a > .5; info["iou"] = round(float((o & b0).sum() / max((o | b0).sum(), 1)), 3); q = cv2.morphologyEx((dko & (a < .25)).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); near = cv2.dilate(o.astype(np.uint8), ELL(2)) > 0; info["limb"] = [(A, *c) for f, A, c in comps(q, 400) if (f & near).any()]
    ev = class_evidence(L, z, cb, X, Y, T, zone, hz); return dict(a=a, gear=classes(L, a, T, zone, ws, ev), ev=ev, matte=m, sam=sam, stick=T, zone=zone & ~keep, ring=ring, W=W, dark=dk, info=info, state=state)


def seam(a, L, zone, P):
    """narrow dark gaps between his arm or hand and the stick (up to ~20 px, both sides are he): their alpha from the brightness between black and water,
    as the tube's own edge leaves them open"""
    y = cv2.GaussianBlur(L[..., 0], (0, 0), .8); o = (a > .5).astype(np.uint8); q = (cv2.morphologyEx(o, cv2.MORPH_CLOSE, ELL(10)) > 0) & zone & (o == 0); k = np.clip((y - 4) / np.maximum(P - 4, 10), 0, 1); n, lab, st, _ = cv2.connectedComponentsWithStats((q & (k < .4)).astype(np.uint8))
    m = np.isin(lab, 1 + np.flatnonzero(st[1:, 4] >= 40)) & (lab > 0); return np.where(cv2.dilate(m.astype(np.uint8), ELL(2)) > 0, TS.ss(.05, .9, 1 - k), 0).astype(np.float32) if m.any() else np.zeros_like(a)


def seam_pass(k, n):
    """the same on the stored alphas; prints the pictures it changed"""
    o = []
    for i in [i for i in PL.used() if i / PL.FPS < 15.6 and (OUT / f"{i:04d}.png").exists()][k::n]:
        p = OUT / f"{i:04d}.png"; a = cv2.imread(str(p), 0).astype(np.float32) / 255
        if a.max() < .5: continue
        M, _, L = picture(i); z = MK.load(i); X, Y = src_xy(M); T, zone, _ = tube(i, z, X, Y, sc(M)); b = np.maximum(a, seam(a, L, zone, water(L, cv2.dilate((a > .1).astype(np.uint8), ELL(12)) == 0)[..., 0])); c = int((b - a > .15).sum())
        if c >= 40: write(p, u8(b)); o.append((i, c))
    print(f"[seam{k}]", o, flush=True)


def settle(i, U, mn=120):
    """last look over time: a patch that is his (or water) in this picture alone while the pictures before and after and the median of six agree on the opposite.
    Only that yes / no comes from them, and only where the picture itself still shows the same thing there (colour); the outline is aligned with this picture.
    Not for the stick (a fitted tube) and the whip (the flow does not hold there). -> (alpha, [(what, px, x, y, colour difference)])"""
    w, h = OW // 2, OH // 2; X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); k = U.index(i); half = lambda j: cv2.resize(cv2.imread(str(OUT / f"{j:04d}.png"), 0), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; y = lambda j: cv2.imread(str(OUT / f"{j:04d}_y.png"), 0); yi = y(i); V = {}; fl = {}
    for s in (-1, 1):
        for n in (1, 2, 3):
            j = U[k + s * n] if 0 <= k + s * n < len(U) else None
            if j is None or abs(j - i) > 14 or y(j) is None: break
            f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(yi, y(j), None); V[s * n] = cv2.remap(half(j), X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); fl[s * n] = (j, X + f[..., 0], Y + f[..., 1])
    if yi is None or -1 not in V or 1 not in V: return None, []
    a = half(i); m = np.median(list(V.values()), 0); lo, hi = np.minimum(V[-1], V[1]), np.maximum(V[-1], V[1]); A = None; log = []; C = {}
    def colour(z):
        """how far the colours of this patch are from those of the same place in the picture before and after (the larger one)"""
        if not C:
            lab_ = lambda j: cv2.GaussianBlur(TS.lab(cv2.resize(picture(j)[1], (w, h), interpolation=cv2.INTER_AREA)), (0, 0), 1.); C[0] = lab_(i)
            for n in (-1, 1): j, u, v = fl[n]; C[n] = cv2.remap(lab_(j), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(1e3,) * 3)
            M = cam(i); C["tube"] = cv2.dilate((cv2.resize(tube(i, MK.load(i), *src_xy(M), sc(M))[0], (w, h), interpolation=cv2.INTER_AREA) > .02).astype(np.uint8), ELL(5)) > 0
        return 1e3 if C["tube"][z].mean() > .3 else max(float(np.median(np.linalg.norm(C[0] - C[n], axis=2)[z])) for n in (-1, 1))
    for what, q in (("extra", (a > .6) & (m < .4) & (hi < .4)), ("missing", (a < .4) & (m > .6) & (lo > .6))):
        n, lab, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, ELL(1))); cd = {j: colour(lab == j) for j in range(1, n) if 4 * st[j, 4] >= mn}; keep = [j for j in cd if cd[j] < 7]
        if not keep: continue
        A = cv2.imread(str(OUT / f"{i:04d}.png"), 0).astype(np.float32) / 255 if A is None else A; side = (m < .5) if what == "extra" else (m > .5); z = cv2.morphologyEx(np.isin(lab, keep).astype(np.uint8), cv2.MORPH_DILATE, ELL(5)) * side; z = cv2.resize(z.astype(np.float32), (OW, OH), interpolation=cv2.INTER_LINEAR); log += [(what, int(4 * st[j, 4]), int(2 * ce[j, 0]), int(2 * ce[j, 1]), round(cd[j], 1)) for j in keep]
        if what == "extra": A = A * (1 - cv2.GaussianBlur(z, (0, 0), 1.2))
        else: g = picture(i)[2][..., 0] / 100; A = np.maximum(A, np.clip(1.06 * guided_filter(g, np.maximum(A, z), 3, 1.5e-4) - .02, 0, 1) * cv2.dilate(z, ELL(3)))
    return A, log


def settle_pass(k, n):
    """all pictures, twice at most would change nothing more: reads the alphas as they are, writes the changed ones as NNNN_new.png; --settled puts them in place"""
    U = [i for i in PL.used() if i / PL.FPS < PL.GONE + .1 and (OUT / f"{i:04d}_y.png").exists()]; R = []
    for i in [i for i in U if i / PL.FPS < 19.3][k::n]:
        A, log = settle(i, U)
        if log: write(OUT / f"{i:04d}_new.png", u8(A)); R.append((i, log))
    json.dump(R, open(WORK / f"settle_{k}.json", "w")); print(f"[settle{k}]", R, flush=True)


def settled():
    """puts the settled alphas in place and redoes their gear / skin map"""
    fr = []
    for f in sorted(OUT.glob("*_new.png")):
        i = int(f.name[:4]); p = OUT / f"{i:04d}.png"; f.replace(p); M, _, L = picture(i); near = cv2.resize(cv2.imread(str(OUT / f"{i:04d}_n.png"), 0), (OW, OH), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 * 1.6 - .8; write(OUT / f"{i:04d}_g.png", u8(reclass(i, L, M, cv2.imread(str(p), 0).astype(np.float32) / 255, near))); fr.append(i)
    print("settled", ",".join(map(str, fr)), flush=True)


_eye = {}


def by_eye(i, kind, p, A):
    """True (him) / False (water) for a region settled by eye on the contact sheet (work/override.json), else None"""
    if not _eye: f = WORK / "override.json"; _eye.update(json.loads(f.read_text()) if f.exists() else {}); _eye["-"] = []
    o = [(np.hypot(p[0] - x, p[1] - y), v) for limb, x, y, v in _eye.get(str(i), []) if limb == (kind in ("lit", "dark")) and np.hypot(p[0] - x, p[1] - y) < max(12, .3 * A ** .5)]; return bool(min(o)[1]) if o else None


def one_body(z):
    """the diver with his stick in SAM's own crop, which is wider than the picture: parts of him that leave the picture and come back belong to it"""
    b = cv2.morphologyEx(np.maximum(MK.combine(z), z[f"p{MK.STK}"].astype(np.float32) / 255 if max(z[f"s{MK.STK}"].tolist(), default=0) >= .3 else 0).__gt__(.5).astype(np.uint8), cv2.MORPH_CLOSE, ELL(1)); n, lab, st, _ = cv2.connectedComponentsWithStats(b); return (lab == 1 + int(st[1:, 4].argmax())).astype(np.float32) if n > 1 else b.astype(np.float32)


def arm_in_front(body, T, zone):
    """parts of him beside the stick below the ring (the arm in the whip): these keep SAM's answer there"""
    far = (body > .5) & zone & (cv2.dilate((T > .5).astype(np.uint8), ELL(12)) == 0); return (cv2.dilate(far.astype(np.uint8), ELL(15)) > 0) & (body > .5) if far.any() else np.zeros_like(zone)


def watch(z, cb, X, Y):
    m = MK.parts288(z)["bracelet"]; return cv2.dilate((from288(m[0], cb, X, Y) > .4).astype(np.uint8), ELL(5)) > 0 if max(m[1], default=0) >= .25 else np.zeros((OH, OW), bool)


def head_zone(z, cb, X, Y):
    part = MK.parts288(z); return near_hull(from288(np.maximum.reduce([part[n][0] for n in ("snorkel mask", "snorkel", "hair")]), cb, X, Y) > .5, 10, 40)


def class_evidence(L, z, cb, X, Y, T, zone, hz):
    """> 0 gear, < 0 skin. On both graded photos SAM's skin answer alone splits them cleanly: > .59 near the head (hair, dive mask, snorkel), > .42 elsewhere.
    The grip in his hand is gear; bright pixels that no gear or stick prompt claims are lit skin"""
    part = MK.parts288(z); G = np.maximum.reduce([part[n][0] for n in GEAR]); K = from288(part["skin"][0], cb, X, Y) if max(part["skin"][1], default=0) > .3 else 1 - from288(G, cb, X, Y); e = np.maximum(.42 + .17 * hz - K, 1.2 * (T * ~zone - .45))
    lit_ = TS.ss(24., 34., cv2.GaussianBlur(L[..., 0], (0, 0), 1.5)) * (~zone) * (1 - hz) * (1 - np.clip(from288(np.maximum(G, part[MK.PARTS[MK.STK]][0]), cb, X, Y) * 2.5 - .5, 0, 1)); return (e * (1 - lit_) - .3 * lit_).astype(np.float32)


def classes(L, a, T, zone, ws, e):
    """gear map (0 skin .. 1 gear) from the evidence, aligned with the edges of this picture"""
    ge = TS.ss(.3, .7, np.clip(guided_filter(L[..., 0] / 100, np.clip(.5 + 2. * e, 0, 1).astype(np.float32), 4, 4e-4), 0, 1)); ge = np.maximum(ge, T * zone); return cv2.GaussianBlur(inner_class(islands(ge, a > .5, ws), a).astype(np.float32), (0, 0), .7)


def reclass(i, L, M, a, e):
    """class map of a finished picture from the evidence steadied over its neighbours"""
    z = MK.load(i); X, Y = src_xy(M); cb = z["cb"].astype(float); T, zone, _ = tube(i, z, X, Y, sc(M)); return classes(L, a, T, zone, watch(z, cb, X, Y), e)


def hole_score(solid, D, v, pure, rd, t):
    """> 0: water seen through him. D = how much closer its colour is to the body-water mixture than to his own skin, v = SAM answers that leave it out,
    pure = brightness relative to the water, rd = share of its rim with a sharp step down to the dark body (a sun-lit shoulder fades out, a gap does not)"""
    D = float(np.clip(D, -6, 12))
    if solid: return D - 5 + 1.5 * v + (v == 3) + 3 * float(np.clip((rd - .8) / .2, -1, .5))
    return D - 2 + 1.5 * v - 6 * (pure < .3) - ((1.5 if t < 17.2 else 6. * (D < 6)) if pure > (1.5 if t < 17.2 else 1.25) else 0)


def near_hull(b, r0, r1, s=4):
    """1 inside the convex hull of b, falling to 0 between r0 and r1 px outside it"""
    q = cv2.morphologyEx(cv2.resize(b.astype(np.float32), (OW // s, OH // s), interpolation=cv2.INTER_AREA).round().astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); p = cv2.findNonZero(q)
    if p is None or len(p) < 20: return np.zeros((OH, OW), np.float32)
    z = np.zeros_like(q); cv2.fillConvexPoly(z, cv2.convexHull(p), 1); d = cv2.distanceTransform(1 - z, cv2.DIST_L2, 5) * s; return cv2.resize(1 - TS.ss(r0, r1, d), (OW, OH), interpolation=cv2.INTER_LINEAR)


def decide(i, U, span=.13, far=.4):
    """(decisions about the doubtful regions, class evidence) of picture i, steadied with the evidence at the same place (optical flow) in the pictures
    within `span` seconds (classes: `far`, as long as he hardly moves). Shapes always come from the picture itself, only the yes / no is shared"""
    him = lambda c: float(np.clip(c[4], -3, 3)) * (1 if c[0] in ("lit", "dark") else -1)                                                    # evidence that the region is he
    rd = lambda j: (cv2.imread(str(OUT / f"{j:04d}_c.png"), 0), cv2.imread(str(OUT / f"{j:04d}_y.png"), 0), json.loads((OUT / f"{j:04d}.json").read_text()).get("cand", []), cv2.imread(str(OUT / f"{j:04d}_e.png"), 0))
    S, y, C, E = rd(i); num = np.array([1.5 * him(c) for c in C]); den = np.full(len(C), 1.5); X, Y = np.meshgrid(np.arange(OW // 2, dtype=np.float32), np.arange(OH // 2, dtype=np.float32)); idx = [S == 2 + k for k in range(len(C))]; q4 = lambda v: v[::2, ::2]; en = E.astype(np.float32); ew = np.ones_like(en); yb = cv2.GaussianBlur(y.astype(np.float32), (0, 0), 2)
    J = [j for j in U if j != i and abs(j - i) / PL.FPS <= far and (OUT / f"{j:04d}_c.png").exists()]; last = {}; body = q4(y) < 90
    for j in sorted(J, key=lambda j: abs(j - i)):
        dt = abs(j - i) / PL.FPS; s = j > i
        if dt > span and dt - last.get(s, 0) < .045: continue
        last[s] = dt
        Sj, yj, Cj, Ej = rd(j); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(y, yj, None); mx, my = X + f[..., 0], Y + f[..., 1]; T = cv2.remap(Sj, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE); lut = np.zeros(256); lut[:2] = -2.5, 2.; lut[2:2 + len(Cj)] = [him(c) for c in Cj[:254]]; w = 1 - abs(j - i) / PL.FPS / (span + .02)
        same = np.exp(-(cv2.remap(cv2.GaussianBlur(yj.astype(np.float32), (0, 0), 2), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - yb) ** 2 / 2 / 9 ** 2); v = float(np.median(np.hypot(q4(f[..., 0]), q4(f[..., 1]))[body])) if body.any() else 0.; we = np.exp(-.5 * (dt / .16) ** 2 - .5 * (v / 20) ** 2) * q4(same); en += we * cv2.remap(Ej, (q4(mx) - .5) / 2, (q4(my) - .5) / 2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); ew += we
        for n, q in enumerate(idx if dt <= span else []):
            if q.any(): ws = w * same[q].mean(); num[n] += ws * float(np.average(lut[T[q]], weights=same[q] + 1e-6)); den[n] += ws
    ev = num / den
    for k, c in enumerate(C):
        v = by_eye(i, c[0], c[1:3], c[3]); ev[k] = ev[k] if v is None else 3. if v else -3.
    return [(c[0], c[1], c[2], c[3], round(float(TS.ss(-.5, .5, np.float64(e if c[0] in ("lit", "dark") else -e))), 3)) for c, e in zip(C, ev)], en / ew


def trail(a, L, F, far=75):
    """motion trail of his black gear in the averaged pictures of the whip: the smear beside the solid black edge, from its brightness between the reef
    and the gear; it is wider than the 6 px around the SAM mask"""
    him = a > .5; ink = cv2.morphologyEx((him & (cv2.blur(L[..., 0], (5, 5)) < 12)).astype(np.uint8), cv2.MORPH_OPEN, ELL(4)); d = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5); o = cv2.dilate(him.astype(np.uint8), ELL(far)) == 0; P = water(L, o)[..., 0]; y = cv2.GaussianBlur(L[..., 0], (0, 0), 3.)
    q = ((y < .72 * P) & (d < far) & ~him).astype(np.uint8); q = cv2.morphologyEx(q, cv2.MORPH_OPEN, ELL(4)); n, lab = cv2.connectedComponents(q | ink); keep = np.isin(lab, np.unique(lab[ink > 0])) & (q > 0); f = np.clip((.8 * P - y) / np.maximum(.8 * P - 4, 4), 0, .95) * TS.ss(far, .6 * far, d); return (f * cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 4.)).astype(np.float32)


def skin_curve(P):
    """a*, b* of his skin as a function of its brightness, from the solid skin pixels of this picture (None if there are too few)"""
    C = [(b0, *np.median(P[q][:, 1:], 0)) for b0 in np.arange(6, 80, 6.) for q in [np.abs(P[:, 0] - b0) < 4] if q.sum() > 150] if len(P) > 500 else []
    if len(C) < 3: return None
    C = np.array(C); return lambda l: np.array([np.interp(l, C[:, 0], C[:, 1]), np.interp(l, C[:, 0], C[:, 2])])


def islands(g, him, keep):
    """small gear spots inside skin and small skin spots inside gear (the glass of the dive mask) take the class around them; the watch is exempt"""
    g = g.copy()
    for cls, lim in ((g > .5, 1200), (g <= .5, 9000)):
        n, lab, st, _ = cv2.connectedComponentsWithStats((cls & him).astype(np.uint8))
        for j in range(1, n):
            if st[j, 4] > lim: continue
            x, y, w, h = st[j, :4]; q = (slice(max(y - 8, 0), y + h + 8), slice(max(x - 8, 0), x + w + 8)); c = lab[q] == j; r = (cv2.dilate(c.astype(np.uint8), ELL(5)) > 0) & ~(cv2.dilate(c.astype(np.uint8), ELL(1)) > 0)
            if (c & keep[q]).mean() > .2 * c.mean() or (r & ~cls[q] & him[q]).sum() < .93 * r.sum(): continue
            z = cv2.GaussianBlur((cv2.dilate(c.astype(np.uint8), ELL(3)) > 0).astype(np.float32), (0, 0), 1.); g[q] = g[q] * (1 - z) + z * (0. if cls is not None and lim == 1200 else 1.)
    return g


def from_signed(m, cb, X, Y): return from288(np.clip(m, -1, 1) * .5 + .5, cb, X, Y) * 2 - 1


def inner_class(g, a):
    """mixed edge pixels take the class of the solid body just inside"""
    w = cv2.erode((a > .96).astype(np.float32), np.ones((3, 3), np.uint8)); o = g.copy(); left = w < .5
    for s in (2., 5., 12.): n, d = cv2.GaussianBlur((g * w).astype(np.float32), (0, 0), s), cv2.GaussianBlur(w, (0, 0), s); q = left & (d > .04); o[q] = n[q] / d[q]; left &= ~q
    return o


def picture(i, M=None):
    M = cam(i) if M is None else M; rgb = np.clip(warp(load16(WORK / "roi" / f"{i:04d}.png"), M, PL.roi(i)), 0, 1); return M, rgb, TS.lab(rgb)


def write(p, m): t = p.with_name(f"tmp_{p.name}"); cv2.imwrite(str(t), m); t.rename(p)


u8 = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--decide", action="store_true", help="after the first pass: hole weights and class evidence from the neighbourhood -> NNNN_h.json, NNNN_n.png"); ap.add_argument("--seam", action="store_true"); ap.add_argument("--settle", action="store_true"); ap.add_argument("--settled", action="store_true"); ap.add_argument("--second", action="store_true", help="redo the holes that changed and all class maps"); a = ap.parse_args(); cv2.setNumThreads(1); OUT.mkdir(exist_ok=True); U = [i for i in PL.used() if i / PL.FPS < PL.GONE + .1]; fr = [int(v) for v in a.frames.split(",")] if a.frames else U; t0 = time.time(); fr = fr[a.k::a.n]; redo = 0
    if a.seam: seam_pass(a.k, a.n); sys.exit()
    if a.settle: settle_pass(a.k, a.n); sys.exit()
    if a.settled: settled(); sys.exit()
    for c, i in enumerate(fr):
        F = lambda x: OUT / f"{i:04d}{x}"; p = F(".png")
        if a.decide:
            if F("_c.png").exists(): d, e = decide(i, U); F("_h.json").write_text(json.dumps(d)); write(F("_n.png"), (e + .5).astype(np.uint8))
            continue
        dec = near = None
        if a.second:
            if not F("_n.png").exists(): continue
            near = cv2.resize(cv2.imread(str(F("_n.png")), 0), (OW, OH), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 * 1.6 - .8; dec = json.loads(F("_h.json").read_text()); own = json.loads(F(".json").read_text()).get("cand", [])
            if not dec or max(abs(d[4] - c[5]) for d, c in zip(dec, own)) < .08: dec = None
        elif p.exists() and not a.frames: continue
        M, rgb, L = picture(i)
        if a.second and dec is None: write(F("_g.png"), u8(reclass(i, L, M, cv2.imread(str(p), 0).astype(np.float32) / 255, near))); continue
        R = compute(i, M, L, rgb, dec); redo += 1
        if R is None: write(p, np.zeros((OH, OW), np.uint8)); F(".json").write_text("{}"); continue
        write(F("_y.png"), u8(np.clip(cv2.resize(luma(rgb).astype(np.float32), (OW // 2, OH // 2), interpolation=cv2.INTER_AREA), 0, 1) ** .6)); write(F("_c.png"), R["state"]); write(F("_e.png"), u8((cv2.resize(R["ev"], (OW // 4, OH // 4), interpolation=cv2.INTER_AREA) + .8) / 1.6))
        write(F("_g.png"), u8(R["gear"] if near is None else reclass(i, L, M, R["a"], near))); F(".json").write_text(json.dumps(R["info"])); write(p, u8(R["a"]))
        if c % 25 == 0: print(f"[oa{a.k}] {c + 1}/{len(fr)} f{i} {(time.time() - t0) / (c + 1):.1f}s/picture", flush=True)
    print(f"[oa{a.k}] {'decided' if a.decide else 'done'} {redo} of {len(fr)} pictures {time.time() - t0:.0f}s", flush=True)
