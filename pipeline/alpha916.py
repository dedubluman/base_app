"""Final matte and class maps of one picture at output size (1080x1920), only from that picture's own data: SAM answers, MatAnyone matte, stick
lines and colours. Order: SAM consensus -> soft matte limited to it -> limbs SAM lost (body-dark or sun-lit skin that touches him) -> holes with
water seen through him -> the stick as a straight tapered tube -> edge() -> gear / skin map.
   python -m pipeline.alpha916 k n [--frames a,b]   -> work/oa/NNNN.png (alpha), NNNN_g.png (gear), NNNN.json (what was changed)"""
import argparse, json, time
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, matte as MT, tested as TS
OW, OH = 1080, 1920; OUT = WORK / "oa"; ELL = MK.ELL; PRT = MK.PARTS
UV = np.stack(np.meshgrid(np.arange(OW, dtype=np.float32), np.arange(OH, dtype=np.float32)), -1)
GEAR = {"shorts": .4, "flipper": .45, "snorkel mask": .4, "snorkel": .35, "hair": .3, "bracelet": .25}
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


def local_max(y, k):
    """local water brightness of the missed-limb test: maximum over ~130 photo px, blurred"""
    s = 8; q = cv2.resize(y, (OW // s, OH // s), interpolation=cv2.INTER_AREA); r = int(round(65 * k / s)); return cv2.resize(cv2.GaussianBlur(cv2.dilate(q, np.ones((2 * r + 1,) * 2, np.uint8)), (0, 0), r / 2), (OW, OH), interpolation=cv2.INTER_LINEAR)


def tube(i, z, X, Y, k):
    """(stick alpha, zone below the ring where only the tube counts as stick, ring y in the source)"""
    f = WORK / "stick" / f"{i:04d}.json"; s = json.loads(f.read_text()) if f.exists() else MK.stick_fit(i, z); m = from288(z[f"p{MK.STK}"].astype(np.float32) / 255, z["cb"], X, Y) if max(z[f"s{MK.STK}"].tolist(), default=0) >= .3 else np.zeros((OH, OW), np.float32)
    if s is None: return m, np.zeros((OH, OW), bool), None
    l, r = X - MK.edge_x(s, "left", Y), MK.edge_x(s, "right", Y) - X; a = MK.tube_alpha(s, X, Y, k); u = np.clip((Y - s["ring"]) / 14., 0, 1)
    return (np.where(Y > s["ring"] - 30, np.maximum(m * (1 - u), a), m)).astype(np.float32), (l > -70) & (r > -70) & (Y > s["ring"] + 14), s["ring"]


def comps(b, amin):
    n, lab, st, ce = cv2.connectedComponentsWithStats(b.astype(np.uint8)); return [(lab == j, int(st[j, 4]), (int(ce[j, 0]), int(ce[j, 1]))) for j in range(1, n) if st[j, 4] >= amin]


def compute(i, M, L, rgb):
    """L = Lab, rgb = the picture at output size -> dict(a, gear, matte, sam, stick, info) or None without a diver"""
    t = i / PL.FPS
    if t >= PL.GONE + .1 or not (WORK / "sam" / f"{i:04d}.npz").exists(): return None
    z = MK.load(i)
    if "det" not in z: return None
    X, Y = src_xy(M); k = sc(M); kp = PL.FW / TS.W / k; cb = z["cb"].astype(float); P3 = [from288(z[q].astype(np.float32) / 255, cb, X, Y) for q in ("det", "ref", "un")]; lo3, hi3 = np.minimum.reduce(P3), np.maximum.reduce(P3); part = MK.parts288(z); info = {}
    S = from288(MK.combine(z), cb, X, Y); T, zone, ring = tube(i, z, X, Y, k); body = np.median(np.stack(P3), 0); far = (body > .5) & zone & (cv2.dilate((T > .5).astype(np.uint8), ELL(12)) == 0); keep = (cv2.dilate(far.astype(np.uint8), ELL(15)) > 0) & (body > .5) if far.any() else np.zeros_like(zone); S = np.where(zone, np.where(keep, body, 0), S)
    # soft matte, limited to the picture's own SAM mask dilated by 6 px; solid where all SAM answers agree
    S = MK.clean(np.maximum(S, T).astype(np.float32), .004, .0002); b = S > .5
    if b.sum() < 500: return None
    cap = np.clip(cv2.GaussianBlur(cv2.dilate(b.astype(np.uint8), ELL(6)).astype(np.float32), (0, 0), 1.2), 0, 1); core = cv2.erode((b & ((lo3 > .5) | (T > .9))).astype(np.uint8), ELL(7)) > 0; g0 = L[..., 0] / 100; m = np.clip(guided_filter(g0, b.astype(np.float32), 4, 3e-4), 0, 1); acc = np.zeros_like(m); wa = np.zeros_like(m)
    for w, a, c in MT.matte(i):
        u, v = ((X - c[0] + .5) / c[2] - .5).astype(np.float32), ((Y - c[1] + .5) / c[2] - .5).astype(np.float32); hh, ww = a.shape; ok = np.clip(np.minimum(np.minimum(u, ww - 1 - u) / 12, (hh - 1 - v) / 12), 0, 1); acc += w * ok * np.clip(cv2.remap(a, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1); wa += w * ok
    m = acc + (1 - wa) * m; info["matte"] = round(float(wa.max()), 2); sam = b.copy(); m = np.where(core, np.maximum(m, .999), np.minimum(m, cap))
    # local colours: water around him, his own dark body
    y = luma(rgb).astype(np.float32); Pw = water(L, cv2.dilate((b | (m > .1)).astype(np.uint8), ELL(12)) == 0); W = local_max(y, kp); dk = y < .42 * W; q = (core & dk & ~zone).astype(np.float32); n = cv2.GaussianBlur(q, (0, 0), 25); Fg = np.median(L[core & ~zone], 0) if (core & ~zone).any() else np.array([8, -6, -3.]); F = np.where(n[..., None] > .05, cv2.GaussianBlur(L * q[..., None], (0, 0), 25) / np.maximum(n, .05)[..., None], Fg).astype(np.float32)
    d = Pw - F; mix = ((L - F) * d).sum(-1) / np.maximum((d * d).sum(-1), 60); res = np.linalg.norm(L - F - mix[..., None] * d, axis=2); sup = np.maximum.reduce([hi3, acc * (wa > .5)] + [from288(part[n][0], cb, X, Y) for n in GEAR if max(part[n][1], default=0) >= GEAR[n]] + [from288(part["skin"][0], cb, X, Y)])
    # limbs that SAM lost: body-dark or sun-lit skin blobs that touch him and that at least one answer or part supports
    lit = (L[..., 2] - Pw[..., 2] > 8) & (res > 7) & (L[..., 0] > 20); add = np.zeros_like(b); info["add"] = []; info["miss"] = []
    for nm, key in (("dark", dk if t < 17.35 else np.zeros_like(dk)), ("lit", lit)):
        c = cv2.morphologyEx((key & (m < .5) & ~zone).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); near = cv2.dilate((m > .5).astype(np.uint8), ELL(2)) > 0
        for q, A, p in comps(c, 90):
            if not (q & near).any(): continue
            s = float(np.median(sup[q])); thin = nm == "lit" and cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 3).max() < 6; ok = s > (.22 if nm == "dark" else .12 if thin else .35) and A < 60000; (info["add"] if ok else info["miss"]).append((nm, A, *p, round(s, 2)))
            if ok: add |= q                                     # a thin sun-lit rim along his edge is him, too
    if add.any(): e = cv2.morphologyEx((add | (m > .5)).astype(np.uint8), cv2.MORPH_CLOSE, ELL(2)) > 0; m = np.maximum(m, cv2.GaussianBlur((e & cv2.dilate(add.astype(np.uint8), ELL(3)).astype(bool)).astype(np.float32), (0, 0), .7)); sam |= add
    # holes: water seen through him = a mixture of body and local water colour, told from sun-lit skin by the skin colours of this very picture
    ws = cv2.dilate((from288(part["bracelet"][0], cb, X, Y) > .4).astype(np.uint8), ELL(5)) > 0 if max(part["bracelet"][1], default=0) >= .25 else np.zeros_like(b); h = TS.ss(.22, .78, mix) * (1 - TS.ss(1.15, 1.35, mix)) * (1 - TS.ss(5., 9., res)) * (d[..., 0] > 14); solid = ~zone & ~(cv2.dilate((T > .3).astype(np.uint8), ELL(2)) > 0) & ~ws; info["holes"] = []; carve = np.zeros_like(m); cand = [(q, A, p, True) for q, A, p in comps((h > .45) & (m > .5) & solid, 40)]
    n_, lab, st, ce = cv2.connectedComponentsWithStats((m < .5).astype(np.uint8), connectivity=4); cand += [(lab == j, int(st[j, 4]), (int(ce[j, 0]), int(ce[j, 1])), False) for j in range(1, n_) if 12 <= st[j, 4] < 12000 and st[j, 0] > 0 and st[j, 1] > 0 and st[j, 0] + st[j, 2] < OW and st[j, 1] + st[j, 3] < OH]        # and gaps the soft matte left inside him
    sk = from288(part["skin"][0], cb, X, Y); cl = np.zeros_like(b)
    for q, A, p, _ in cand: cl |= q
    hue = skin_curve(L[(cv2.erode(((sk > .6) & (lo3 > .5) & (m > .95) & (T < .05)).astype(np.uint8), ELL(4)) > 0) & ~(cv2.dilate(cl.astype(np.uint8), ELL(3)) > 0)]); fill = np.zeros_like(b)
    for q, A, p, solid_ in cand:
        l, e = np.median(L[q], 0), np.median((F + mix[..., None] * d)[q], 0); D = float((np.hypot(*(l[1:] - hue(l[0]))) if hue else 9.) - np.hypot(*(l[1:] - e[1:]))); pure = float(np.percentile(mix[q], 85)); v = sum(float(np.median(u[q])) < .5 for u in P3); mt = float(np.median(m[q]))
        ok = (mt < .5 and D > -4) or (D > 4 and pure > .5) or (D > 2 and (v >= 1 or pure > .95)) or (D > 0 and (v >= 2 or mt < .8)) or (v >= 2 and mt < .8); ok = ok if solid_ else (D > 0 or v >= 2) and not (v == 0 and D < 2) and pure > .3 and pure < (1.5 if t < 17.2 or D > 6 else 1.25); info["holes"].append((A, *p, round(pure, 2), round(D, 1), v, round(mt, 2), bool(ok), solid_))
        if ok: carve = np.maximum(carve, h * (cv2.dilate(q.astype(np.uint8), ELL(3)) > 0))
        elif not solid_: fill |= cv2.dilate(q.astype(np.uint8), ELL(3)) > 0
    m = np.maximum(m, cv2.GaussianBlur(fill.astype(np.float32), (0, 0), .7)) if fill.any() else m; m = m * (1 - carve)
    # align the soft edge with the picture, then the tested edge solve; stick, watch and sun-lit rims keep their own edge
    band = cv2.dilate(((m > .02) & (m < .98)).astype(np.uint8), ELL(4)) > 0; m = np.where(band, np.clip(guided_filter(g0, m.astype(np.float32), 3, 1.5e-4), 0, 1), m); m = np.where(zone & ~keep, T, np.maximum(m, T)).astype(np.float32); a = TS.edge(L, m)[0]
    rim = TS.ss(4.5, 8.5, res) * TS.ss(4., 9., L[..., 2] - Pw[..., 2]); a = np.maximum(a, m * np.maximum(rim, ws)); a = np.where(zone & ~keep, T, np.maximum(a, T)) * (1 - carve * (T < .3)); a = np.maximum(a, fill * 1.); big = MK.clean((a > .5).astype(np.float32), .002, 0) > .5; a = np.where(cv2.dilate(big.astype(np.uint8), ELL(4)) > 0, a, 0).astype(np.float32)
    if t > 19.3 and i in PL.means(): a = np.maximum(a, trail(a, L, F))
    # the two mask tests of the brief on this picture: agreement with SAM, body-dark areas that touch the alpha from outside
    o = a > .5; info["iou"] = round(float((o & b).sum() / max((o | b).sum(), 1)), 3); q = cv2.morphologyEx((dk & ~o).astype(np.uint8), cv2.MORPH_OPEN, ELL(1)); near = cv2.dilate(o.astype(np.uint8), ELL(2)) > 0; info["limb"] = [(A, *c) for f, A, c in comps(q, 400) if (f & near).any()]
    # gear / skin
    G = np.maximum.reduce([np.zeros((288, 288), np.float32)] + [part[n][0] for n in GEAR if max(part[n][1], default=0) >= GEAR[n]]); K = part["skin"][0] * (max(part["skin"][1], default=0) > .3)
    hd = np.maximum.reduce([np.zeros_like(G)] + [part[n][0] for n in ("snorkel mask", "snorkel", "hair") if max(part[n][1], default=0) >= GEAR[n]]); e = G - K + .35 * TS.ss(.2, .4, cv2.GaussianBlur(hd, (0, 0), 1.5)) * (1 - TS.ss(.66, .78, K))                      # the glass of the dive mask scores as both: head gear wins unless the skin is sure (the fist in front of it)
    w = np.clip(np.abs(e) * 2 - .3, 0, 1) + 1e-4; f = e * w; cf = w.copy()
    ge = np.clip(.5 + .5 * from_signed(f / np.maximum(cf, .3), cb, X, Y) * 1.6, 0, 1); ge = np.clip(guided_filter(g0, ge, 4, 4e-4), 0, 1); st_ = np.where(zone, T, T * TS.ss(.3, .6, T)); lit_ = TS.ss(24., 34., L[..., 0]) * (~zone) * (1 - np.clip(from288(np.maximum(G, part[MK.PARTS[MK.STK]][0]), cb, X, Y) * 2.5 - .5, 0, 1)); ge = np.maximum(TS.ss(.3, .7, ge) * (1 - cv2.GaussianBlur(lit_.astype(np.float32), (0, 0), 1.5)), st_)      # bright and no gear or stick prompt claims it: lit skin
    ge = islands(ge, a > .5, ws); ge = inner_class(ge, a)
    return dict(a=a, gear=cv2.GaussianBlur(ge.astype(np.float32), (0, 0), .7), matte=m, sam=sam, stick=T, zone=zone & ~keep, ring=ring, W=W, dark=dk, info=info)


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); a = ap.parse_args(); cv2.setNumThreads(1); OUT.mkdir(exist_ok=True); fr = [int(v) for v in a.frames.split(",")] if a.frames else [i for i in PL.used() if i / PL.FPS < PL.GONE + .1]; t0 = time.time(); fr = fr[a.k::a.n]
    for c, i in enumerate(fr):
        p = OUT / f"{i:04d}.png"
        if p.exists() and not a.frames: continue
        M, rgb, L = picture(i); R = compute(i, M, L, rgb)
        if R is None: cv2.imwrite(str(p), np.zeros((OH, OW), np.uint8)); (OUT / f"{i:04d}.json").write_text("{}"); continue
        y = cv2.resize(luma(rgb).astype(np.float32), (OW // 2, OH // 2), interpolation=cv2.INTER_AREA); cv2.imwrite(str(OUT / f"{i:04d}_y.png"), (np.clip(y, 0, 1) ** .6 * 255 + .5).astype(np.uint8))
        cv2.imwrite(str(OUT / f"{i:04d}_g.png"), (R["gear"] * 255 + .5).astype(np.uint8)); (OUT / f"{i:04d}.json").write_text(json.dumps(R["info"])); cv2.imwrite(str(OUT / f"tmp{a.k}.png"), (R["a"] * 255 + .5).astype(np.uint8)); (OUT / f"tmp{a.k}.png").rename(p)
        if a.frames or c % 25 == 0: print(f"[oa{a.k}] {c + 1}/{len(fr)} f{i} {(time.time() - t0) / (c + 1):.1f}s/picture", json.dumps(R["info"]) if a.frames else "", flush=True)
    print(f"[oa{a.k}] done {time.time() - t0:.0f}s", flush=True)
