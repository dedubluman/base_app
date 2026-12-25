"""Per-picture SAM masks in ROI coordinates (soft, bicubic from the 288x288 outputs): the three SAM answers of the SAME picture (detector, interactive
with negative points, interactive seeded with the parts) vote, the confident parts that touch him are joined, loose islands are removed.
The selfie stick is a straight tapered tube: its two edges are fitted from the grip ring to the bottom edge and the area between them is filled.
Diver and stick are one mask.     python -m pipeline.masks --stick k n | --stick-join   (edge fits -> work/stick/NNNN.json)"""
import json, sys
import numpy as np, cv2
from .common import *
from . import plan as PL, tested as TS
from .sam_frames import PARTS, JOIN, union, BED, BED_FROM
ELL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
FIX = WORK / "sam_fix"; STK = PARTS.index("selfie stick")


_SC = {}


def scores():
    """best score of every part in every finished picture (cached in work/scores.json)"""
    f = WORK / "scores.json"; F = sorted((WORK / "sam").glob("[0-9]*.npz")); o = json.loads(f.read_text()) if f.exists() else {}
    if len(o) != len(F): o = {p.stem: [float(max(z[f"s{k}"].tolist(), default=0)) if f"s{k}" in z.files else 0. for k in range(len(PARTS))] for p in F for z in [np.load(p)]}; t = f.with_name(f"scores{__import__('os').getpid()}.tmp"); t.write_text(json.dumps(o)); t.rename(f)
    return {int(k): v for k, v in o.items()}


def load(i, span=.14):
    """the answers for picture i. A part whose own score hovers around its threshold keeps the median score of the pictures within `span` seconds, so that
    it does not come and go; the mask stays the picture's own"""
    z = np.load(WORK / "sam" / f"{i:04d}.npz"); o = {k: z[k] for k in z.files}; f = FIX / f"{i:04d}_parts.npz"
    if f.exists(): q = np.load(f); o.update({k: q[k] for k in q.files})                      # re-prompted parts of this very picture
    if "det" in o:                                              # an answer that caught only a piece of him while the other two agree does not vote
        io = lambda a, b: float(((o[a] > 127) & (o[b] > 127)).sum() / max(((o[a] > 127) | (o[b] > 127)).sum(), 1))
        for a, b, c in (("det", "ref", "un"), ("ref", "det", "un"), ("un", "det", "ref")):
            if io(b, c) > .82 and max(io(a, b), io(a, c)) < .7: o[a] = np.minimum(o[b], o[c]); break
    if not _SC: _SC.update(scores())
    nb = np.array([_SC[j] for j in range(i - int(span * PL.FPS), i + int(span * PL.FPS) + 1) if j in _SC])
    for k in range(len(PARTS)):
        if f"s{k}" in o and len(o[f"s{k}"]) and len(nb): o[f"s{k}"] = np.array([max(float(o[f"s{k}"].max()), float(np.median(nb[:, k])))], np.float32)
    return o


def to_roi(m, cb, i, inter=cv2.INTER_CUBIC):
    r = PL.roi(i); o = np.zeros((r[3] - r[1], r[2] - r[0]), np.float32); w, h = int(cb[2] - cb[0]), int(cb[3] - cb[1])
    u = cv2.resize(cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), .6), (w, h), interpolation=inter); o[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]] = np.clip(u, 0, 1); return o


def parts288(z): return {n: (z[f"p{k}"].astype(np.float32) / 255, z[f"s{k}"].tolist()) for k, n in enumerate(PARTS)}


def combine(z):
    """288x288 consensus in 0..1: median of the three SAM answers, joined with the confident parts that touch it"""
    a = np.median(np.stack([z["det"], z["ref"], z["un"]]).astype(np.float32), 0) / 255; P = parts288(z); u = union(a, P); p = np.maximum.reduce([P[n][0] if len(P[n][1]) and max(P[n][1]) >= JOIN[n] else 0 * a for n in PARTS]); return np.where(u, np.maximum(a, p), np.minimum(a, .49))


def clean(m, keep=.004, maxhole=.0004):
    """keep the main body and big detached pieces close to it; fill pin holes"""
    b = (m > .5).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1: return m
    big = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax()); A = st[big, cv2.CC_STAT_AREA]; near = cv2.dilate((lab == big).astype(np.uint8), ELL(14)) > 0; ok = np.zeros(n, bool); ok[big] = True
    for k in range(1, n):
        if k != big and st[k, cv2.CC_STAT_AREA] > keep * A and near[lab == k].any(): ok[k] = True
    m = np.where(ok[lab] | (b == 0), m, 0); inv = (m <= .5).astype(np.uint8); n2, l2, s2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for k in range(1, n2):
        if s2[k, cv2.CC_STAT_AREA] < maxhole * A: m = np.where(l2 == k, 1.0, m)
    return m.astype(np.float32)


# ------------------------------------------------------------------ the stick
def _line(y, x, it=8):
    """robust straight line x = a + b*y (Tukey weights)"""
    w = np.ones(len(y)); p = np.array([np.median(x), 0.])
    for _ in range(it): X = np.stack([np.ones_like(y), y], 1); p = np.linalg.lstsq(X * w[:, None], x * w, rcond=None)[0]; e = np.abs(X @ p - x); s = max(1.5, 1.48 * np.median(e)); w = np.sqrt(np.clip(1 - (e / (4.7 * s)) ** 2, 0, 1) ** 2)
    return p, float(np.median(e)), float((w > .3).mean())


def edge_x(s, e, y):
    """x of the left / right edge of the tube at source row y"""
    c = s[e]; return c[0] + c[1] * y + (c[2] * y * y if len(c) > 2 else 0)


_OFF = np.arange(-40, 64, 2.); _C = np.arange(-24, 31, 1.); _WD = np.array([2, 4, 6, 9, 12, 16, 20, 25, 31, 38, 46.])
_ST = np.clip((_OFF[None, None] - _C[:, None, None]) / _WD[None, :, None] + .5, 0, 1); _ST = _ST * _ST * (3 - 2 * _ST)                       # soft steps: position, width, offsets


def soft_edge(p, w):
    """best soft step (position, width) of an outward brightness profile p, weights w -> (c, width, contrast, residual)"""
    sw = w.sum(); m = (_ST * w).sum(-1) / sw; q = (p * w).sum() / sw; d = _ST - m[..., None]; v = (d * d * w).sum(-1) + 1e-6; k = (d * (p - q) * w).sum(-1) / v; r = np.sqrt(np.maximum((((p - q) - k[..., None] * d) ** 2 * w).sum(-1) / sw, 0)); r = np.where(k > 0, r, 9e9); j = np.unravel_index(int(r.argmin()), r.shape); return _C[j[0]], _WD[j[1]], float(k[j]), float(r[j])


def stick_fit(i, z=None):
    """the tapered tube below the grip ring, from this picture's own stick mask and its own brightness: ring y, both edges as x(y) (straight, with a small
    bend for the lens) and the width of their blur, which grows towards the camera (source px)"""
    z = z or load(i); m = z[f"p{STK}"].astype(np.float32) / 255; sc = max(z[f"s{STK}"].tolist(), default=0)
    if sc < .3 or (m > .5).sum() < 200: return None
    cb = z["cb"]; r = PL.roi(i); H, W = 288, 288; sx, sy = (cb[2] - cb[0]) / W, (cb[3] - cb[1]) / H; b = m > .5; n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8)); b = lab == 1 + int(st[1:, 4].argmax()); ys = np.flatnonzero(b.any(1)); L, R, Y = [], [], []
    for y in ys:                                               # sub-pixel crossings of the soft mask, row by row
        q = np.flatnonzero(b[y]); a, c = q[0], q[-1]; f = lambda u, v: (m[y, u] - .5) / max(m[y, u] - m[y, v], 1e-3) if 0 <= v < W else .5; L.append(a - np.clip(f(a, a - 1), 0, 1)); R.append(c + np.clip(f(c, c + 1), 0, 1)); Y.append(y)
    L, R, Y = np.array(L), np.array(R), np.array(Y, float); X0 = cb[0] + (L + .5) * sx; X1 = cb[0] + (R + .5) * sx; YY = cb[1] + (Y + .5) * sy; wd = X1 - X0
    # grip ring: the wide bulge near the top of the mask; the tube starts at the width minimum right below it. Each edge uses the rows where it is not cut by the crop
    okL, okR = X0 > cb[0] + 1.5 * sx, X1 < cb[2] - 1.5 * sx; h = YY - YY.min(); ws = np.convolve(np.pad(wd, 2, mode="edge"), np.ones(5) / 5, "valid"); z1 = (h > 60) & (h < 520)
    if z1.sum() < 12: return None
    kb = np.flatnonzero(z1)[int(ws[z1].argmax())] if ws[z1].argmax() < z1.sum() - 2 else np.flatnonzero(z1)[int(np.argmax(ws[z1] - np.linspace(ws[z1][0], ws[z1][-1], z1.sum())))]; z2 = (h > h[kb]) & (h < h[kb] + 420); ring = float(YY[np.flatnonzero(z2)[int(ws[z2].argmin())]]) if z2.any() else float(YY[kb])
    tl, tr = (YY > ring + 40) & okL, (YY > ring + 40) & okR
    if max(tl.sum(), tr.sum()) < 12: return None
    (pl, el, _), (pr, er, _) = [_line(YY[m], X[m]) if m.sum() >= 12 else (None, 99., 0.) for m, X in ((tl, X0), (tr, X1))]; one = [pl is not None, pr is not None]; gap = np.array([np.median(wd[okL & okR][-12:]) if (okL & okR).any() else 250., 0.]); pl = pr - gap if pl is None else pl; pr = pl + gap if pr is None else pr        # one edge outside the crop: a parallel for now, stick_join gives it the width of its neighbours
    lum = TS.lab(load16(WORK / "roi" / f"{i:04d}.png"))[..., 0]; g = cv2.GaussianBlur(lum, (0, 0), 1.2); out = dict(ring=float(ring), top=float(YY.min()), score=float(sc), mask=[float(el), float(er)]); bins = np.arange(ring + 60, PL.FH - 20, 45.)
    for nm, p, s in (("left", pl, -1), ("right", pr, 1)):
        C = []; out[nm] = [float(p[0]), float(p[1]), 0.]; out["w_" + nm] = [6., 0.]
        if not one[s > 0]: continue
        for y0 in bins:                                        # one averaged profile across the edge per ~90 rows
            yy = np.arange(y0 - 40, min(y0 + 44, PL.FH - 2), 6.); xx = p[0] + p[1] * yy; mx = (xx[:, None] + s * _OFF[None]).astype(np.float32); ok = ((mx > r[0] + 2) & (mx < r[2] - 3)).all(0)
            if ok[: np.searchsorted(_OFF, 26)].sum() < 30: continue
            pf = cv2.remap(g, mx - r[0], np.repeat((yy - r[1])[:, None], len(_OFF), 1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).mean(0); c, w, k, e = soft_edge(pf, ok * np.exp(-.5 * np.clip(np.abs(_OFF - 8) - 22, 0, None) ** 2 / 14 ** 2))
            if k > 4 and e < .16 * k + .8 and abs(c) < 24: C.append((float(yy.mean()), p[0] + p[1] * yy.mean() + s * c, w, k))
        C = np.array(C); q = [float(p[0]), float(p[1]), 0.]; wl = [6., 0.]
        if len(C) >= 4:
            out["y_" + nm] = [float(C[:, 0].min()), float(C[:, 0].max())]
            yn = (C[:, 0] - ring) / 1000.; dg = 2 if np.ptp(C[:, 0]) > 800 and len(C) > 12 else 1; X = np.vander(yn, dg + 1, increasing=True); w = np.ones(len(C))
            for _ in range(8): sw = np.sqrt(w); f = np.linalg.lstsq(X * sw[:, None], C[:, 1] * sw, rcond=None)[0]; e = np.abs(X @ f - C[:, 1]); w = np.clip(1 - (e / (4.7 * max(1.2, 1.48 * np.median(e)))) ** 2, 0, 1) ** 2
            f = np.pad(f, (0, 3 - len(f))); a2 = f[2] / 1e6
            if np.median(e) < 4 and (w > .3).mean() > .5 and abs(f[2]) < 45: q = [float(f[0] - f[1] * ring / 1000 + a2 * ring ** 2), float(f[1] / 1000 - 2 * a2 * ring), float(a2)]; k = w > .3; u = np.polyfit(yn[k], C[k, 2], 1) if k.sum() > 4 else [0, np.median(C[:, 2])]; wl = [float(u[1]), float(u[0] / 1000)]; out["res_" + nm] = float(np.median(e))
        out[nm] = q; out["w_" + nm] = wl
    return out


def stick_join(span=.16):
    """the stick is rigid: its width (and the blur of its edges, and the ring) changes slowly. Where the profile fit of one edge failed or jumps, that edge is
    rebuilt from the other one and the width measured in the pictures around; edges that were measured stay as they are"""
    S = {int(p.stem): json.loads(p.read_text()) for p in sorted((WORK / "stick").glob("[0-9]*.json"))}; S = {i: s.get("raw", s) for i, s in S.items()}; I = np.array(sorted(S)); t = I / PL.FPS; G = np.array([60, 200, 400, 700, 1000, 1400.]); n = len(I); fix = 0
    ring = np.array([S[i]["ring"] for i in I]); med = lambda v, w, k: (lambda o: v[o][np.searchsorted(np.cumsum(w[o]), .5 * w.sum())])(np.argsort(v)); av = lambda w, k: np.average(ring, weights=w) if w[k] > 0 else ring[k]; rs = np.array([av(np.exp(-.5 * ((t - t[k]) / .035) ** 2) * (np.abs(ring - np.median(ring[np.abs(t - t[k]) < .1])) < 30), k) for k in range(n)])
    Y = np.minimum(rs[:, None] + G, PL.FH - 1); xl = np.array([edge_x(S[i], "left", y) for i, y in zip(I, Y)]); xr = np.array([edge_x(S[i], "right", y) for i, y in zip(I, Y)]); wd = xr - xl
    ok = {e: np.array([[("res_" + e) in S[i] and S[i]["y_" + e][0] - 150 < v < S[i]["y_" + e][1] + 150 for v in y] for i, y in zip(I, Y)]) for e in ("left", "right")}; both = ok["left"] & ok["right"]; bw = {e: np.array([[blur_w(S[i], e, v) if o else np.nan for v, o in zip(y, q)] for i, y, q in zip(I, Y, ok[e])]) for e in ok}
    Hc = Y - rs[:, None]
    for k, i in enumerate(I):
        s = dict(S[i]); xs = {"left": xl[k].copy(), "right": xr[k].copy()}; ch = 0; ws = {}
        for sp in (.4, 1.5, 9.):                               # the camera sits on the stick, so its width is a straight line over the distance from the ring, the same through the whole clip
            q = both & (np.abs(t - t[k]) < sp)[:, None]
            if q.any(1).sum() >= 6 and np.ptp(Hc[q]) > 300: break
        h, v = Hc[q] / 1000, wd[q]; w0 = np.exp(-.5 * (np.repeat((t - t[k])[:, None], len(G), 1)[q] / (.4 * sp)) ** 2); w = w0.copy(); X = np.stack([np.ones_like(h), h], 1)
        for _ in range(8): r = np.sqrt(w); f = np.linalg.lstsq(X * r[:, None], v * r, rcond=None)[0]; d = np.abs(X @ f - v); w = w0 * np.clip(1 - (d / 45.) ** 2, 0, 1) ** 2
        W = f[0] + f[1] * Hc[k] / 1000; o = {e: ok[e][k].copy() for e in ok}; off = wd[k] - W; far = o["left"] & o["right"] & (np.abs(off) > 22)
        if far.any(): span = {e: float(np.ptp(S[i].get("y_" + e, [0, 1]))) for e in ok}; a, b = sorted(ok, key=span.get); o[a if span[a] < .75 * span[b] else max(ok, key=lambda e: S[i].get("res_" + e, 9))][far] = False                     # they contradict each other: the one measured over the shorter stretch goes
        good = o["left"] & o["right"]
        for c in range(len(G)):
            if good[c]: continue
            z = np.flatnonzero(good); near = z[np.abs(z - c).argmin()] if len(z) else None; Wc = W[c] + (0 if near is None else off[near] * np.exp(-abs(Hc[k, c] - Hc[k, near]) / 500)); ch = 1
            if o["left"][c]: xs["right"][c] = xl[k, c] + Wc
            elif o["right"][c]: xs["left"][c] = xr[k, c] - Wc
            else: m = (xl[k, c] + xr[k, c]) / 2; xs["left"][c], xs["right"][c] = m - Wc / 2, m + Wc / 2
        for e in ok:
            z = (Y[k] - rs[k]) / 1000.; p = np.polyfit(z, xs[e], 2); a2 = p[0] / 1e6; s[e] = [float(p[2] - p[1] * rs[k] / 1000 + a2 * rs[k] ** 2), float(p[1] / 1000 - 2 * a2 * rs[k]), float(a2)]; B = []
            for c in range(len(G)): q = ~np.isnan(bw[e][:, c]) & (np.abs(t - t[k]) < .5); B.append(np.nan if q.sum() < 3 else float(med(bw[e][q, c], np.exp(-.5 * ((t[q] - t[k]) / .1) ** 2) + 1e-6, k)))
            B = np.array(B); q = ~np.isnan(B); o = "right" if e == "left" else "left"
            if q.sum() >= 2: u = np.polyfit(z[q] * 1000, B[q], 1); ws[e] = [float(u[1]), float(max(u[0], 0))]
        for e in ok: s["w_" + e] = ws.get(e) or ws.get("right" if e == "left" else "left") or S[i].get("w_" + e, [6., 0.])
        s["ring"] = float(rs[k]); s["raw"] = S[i]; fix += ch; (WORK / "stick" / f"{i:04d}.json").write_text(json.dumps(s))
    print(f"stick: {n} pictures, one edge rebuilt from the width in {fix}")


def blur_w(s, e, y):
    """width of the blurred edge at row y (source px)"""
    c = s.get("w_" + e, [6., 0.]); return np.clip(c[0] + c[1] * (y - s["ring"]), 4., 44.)


def tube_alpha(s, x, y, k=1.):
    """soft alpha of the tube at source positions x, y (arrays); k = source px per output px (the edge is never sharper than one output px)"""
    a = 1.
    for e, g in (("left", 1.), ("right", -1.)): w = np.maximum(blur_w(s, e, y), 1.2 * k); u = np.clip(g * (x - edge_x(s, e, y)) / w + .5, 0, 1); a = a * u * u * (3 - 2 * u)
    return a


def tube_full(s, w=TS.W, h=TS.H, top=30.):
    """the tube over the whole frame at proxy size (the frame is wider than the ROI): 0..1"""
    kx, ky = PL.FW / w, PL.FH / h; y = (np.arange(h, dtype=np.float32)[:, None] + .5) * ky - .5; x = (np.arange(w, dtype=np.float32)[None] + .5) * kx - .5; return (tube_alpha(s, x, y, kx) * (y > s["ring"] - top)).astype(np.float32)


def stick_mask(i, z=None, soft=True):
    """the stick with its ring in ROI coordinates: SAM above the ring, the fitted tube below; antialiased, opaque at the bottom edge"""
    f = WORK / "stick" / f"{i:04d}.json"; s = json.loads(f.read_text()) if f.exists() else stick_fit(i, z); r = PL.roi(i); z = z or load(i); m = to_roi(z[f"p{STK}"], z["cb"], i) if max(z[f"s{STK}"].tolist(), default=0) >= .3 else np.zeros((r[3] - r[1], r[2] - r[0]), np.float32)
    if s is None: return m
    h, w = m.shape; y = np.arange(h, dtype=np.float32)[:, None] + r[1]; x = np.arange(w, dtype=np.float32)[None] + r[0]; a = tube_alpha(s, x, y); k = np.clip((y - s["ring"]) / 14., 0, 1)
    out = np.where(y > s["ring"] + 14, a, np.maximum(m, a * (y > s["ring"] - 30)) * (1 - k) + a * k); return out.astype(np.float32)


# ------------------------------------------------------------------ the whole mask
def sam_mask(i, z=None, stick=True):
    """soft SAM mask of diver + stick in ROI coordinates, or None if he is out of the picture"""
    if i / PL.FPS >= PL.GONE + .1: return None
    f = FIX / f"{i:04d}.png"; z = z or load(i)
    if "det" not in z and not f.exists(): return None
    if f.exists(): m = cv2.imread(str(f), 0).astype(np.float32) / 255
    else: m = to_roi(combine(z) * 255, z["cb"], i)
    if stick:
        s = stick_mask(i, z); q = WORK / "stick" / f"{i:04d}.json"; g = json.loads(q.read_text()) if q.exists() else None
        if g:                                                  # below the ring only the tube counts as stick: SAM's coarse stick edge is replaced by the fitted one
            y = np.arange(m.shape[0], dtype=np.float32)[:, None]; r = PL.roi(i); body = to_roi(np.median(np.stack([z["det"], z["ref"], z["un"]]).astype(np.float32), 0), z["cb"], i) if "det" in z else m; x = np.arange(m.shape[1], dtype=np.float32)[None] + r[0]
            zone = (x > edge_x(g, "left", y) - 60) & (x < edge_x(g, "right", y) + 60) & (y > g["ring"] + 14); m = np.where(zone, np.maximum(np.where(body > .5, body, 0), s), np.maximum(m, s))
        else: m = np.maximum(m, s)
    m = clean(m); return m if (m > .5).sum() > 1500 else None


def parts(i, z=None):
    z = z or load(i); return {n: (to_roi(z[f"p{k}"], z["cb"], i) if f"p{k}" in z else None, z[f"s{k}"] if f"s{k}" in z else np.zeros(0)) for k, n in enumerate(PARTS)}


def bed288(i):
    """seabed (union of the words, sam_frames.run_words) on the 288 grid of its crop"""
    f = WORK / "bed" / f"{i:04d}.npz"
    if not f.exists(): return None, None
    z = np.load(f); return np.maximum.reduce([z[f"p{k}"] for k in range(6) if f"p{k}" in z.files]).astype(np.float32) / 255, z["cb"]


if __name__ == "__main__":
    if sys.argv[1] == "--stick-join": stick_join(); sys.exit()
    k, n = int(sys.argv[2]), int(sys.argv[3]); cv2.setNumThreads(1); (WORK / "stick").mkdir(exist_ok=True); c = 0
    fr = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [i for i in PL.used() if i / PL.FPS < PL.GONE + .1][k::n]
    for i in fr:
        s = stick_fit(i); c += s is not None
        if s: (WORK / "stick" / f"{i:04d}.json").write_text(json.dumps(s))
    print("stick", k, c, "of", len(fr))
