"""python p3/m3.py GRADED.mp4 OUT.json [step]  — Revision-3 numeric QA vs ORIGINAL (bt709-correct decode).
HF energy ratios per class, ring tests (luma+chroma, 1-4 px vs 15-25 px outside every object), class Lab medians, water stats, per-frame water luma ratio."""
import sys, json; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2
from p3.rd import *
from col.grade2 import column_weights
OBJ = {"frag": ["sculpt_r", "sculpt_ul"], "amph": ["pile", "amph_l"]}
ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def er(m, r): return cv2.erode(m.astype(np.uint8), ell(r)) > 0
def di(m, r): return cv2.dilate(m.astype(np.uint8), ell(r)) > 0
def lab(rgb):
    l = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32); return l[..., 0] * 100 / 255, l[..., 1] - 128, l[..., 2] - 128
def classes(i, yo):
    ac = mask("column", i); col = ac > .5; M = {}
    w3 = column_weights(yo / 255, ac)
    M["column"] = col
    if w3 is not None: M["capital"] = (w3[0] * ac) > .5; M["shaft"] = (w3[1] * ac) > .5; M["base"] = (w3[2] * ac) > .5
    allm = col.copy()
    for g, ns in OBJ.items():
        m = np.zeros_like(col)
        for n in ns:
            a = mask(n, i); m |= (a > .5) if a is not None else False
        M[g] = m; allm |= m
    M["_all"] = allm; M["water"] = ~di(allm, 31)
    M["seabed"] = M["water"] & (np.arange(H)[:, None] > 0.72 * H)
    return M
def ring(M, name, a, b, ex):
    m = M[name]
    if m.sum() < 400: return None
    r1 = di(m, 4) & ~di(m, 1) & ~ex; r2 = di(m, 25) & ~di(m, 15) & ~ex
    return r1, r2
def frame(i, o, g):
    yo = o.astype(np.float32) @ LUMA; yg = g.astype(np.float32) @ LUMA; M = classes(i, yo); r = {"f": i}
    r["water_ratio"] = float(yg[M["water"]].mean() / yo[M["water"]].mean())
    hf = {}
    for n in ("capital", "shaft", "frag", "amph", "water", "seabed"):
        m = er(M[n], 4) if n not in ("water", "seabed") else er(M[n], 5)
        if m.sum() > 500: hf[n] = lapv(yg, m) / max(1e-6, lapv(yo, m))
    r["hf"] = hf
    Lo, ao, bo = lab(o); Lg, ag, bg = lab(g); cg = np.hypot(ag, bg); co = np.hypot(ao, bo)
    rg = {}
    for n in ("column", "frag", "amph"):
        ex = M["_all"] & ~M[n]; ex = di(ex, 6) if n != "column" else di(ex, 6)
        rr = ring(M, n, 0, 0, ex)
        if rr is None or rr[0].sum() < 200 or rr[1].sum() < 200: continue
        r1, r2 = rr
        rg[n] = dict(dL_g=float(Lg[r1].mean() / Lg[r2].mean() - 1) * 100, dC_g=float(cg[r1].mean() / cg[r2].mean() - 1) * 100,
                     dL_o=float(Lo[r1].mean() / Lo[r2].mean() - 1) * 100, dC_o=float(co[r1].mean() / co[r2].mean() - 1) * 100)
    r["ring"] = rg
    st = {}
    for n in ("water", "capital", "shaft", "base", "frag", "amph", "seabed"):
        m = M.get(n)
        if m is None or m.sum() < 300: continue
        st[n] = [float(np.median(x[m])) for x in (Lg, ag, bg)] + [float(np.median(L[m])) for L in (Lo,)] + [float(np.median(x[m])) for x in (ao, bo)]
    r["lab"] = st
    mean = g[M["water"]].astype(np.float32).mean(0); r["water_rgb"] = mean.tolist()
    hsv = cv2.cvtColor(g, cv2.COLOR_RGB2HSV); r["water_hue"] = float(np.median(hsv[..., 0][M["water"]]) * 2)
    cap = M.get("capital")
    if cap is not None and cap.sum() > 300: r["capital_clip"] = float((g.max(2)[cap] >= 252).mean() * 100); r["capital_L35"] = float((Lg[cap] < 35).mean() * 100)
    sh = M.get("shaft")
    if sh is not None and sh.sum() > 300: r["shaft_nearblack"] = float((g.max(2)[sh] < 20).mean() * 100)
    return r
def summary(rs):
    hf = {n: [r["hf"][n] for r in rs if n in r["hf"]] for n in ("capital", "shaft", "frag", "amph", "water", "seabed")}
    out = {"hf_median": {k: float(np.median(v)) for k, v in hf.items() if v}, "hf_p90": {k: float(np.percentile(v, 90)) for k, v in hf.items() if v}}
    rg = {}
    for n in ("column", "frag", "amph"):
        a = [r["ring"][n] for r in rs if n in r["ring"]]
        if a: rg[n] = {k: float(np.mean([x[k] for x in a])) for k in a[0]}
    out["ring_mean"] = rg
    wr = np.array([r["water_ratio"] for r in rs]); out["water_ratio"] = dict(mean=float(wr.mean()), std=float(wr.std()), max_step=float(np.abs(np.diff(wr)).max()))
    for k in ("water_hue", "capital_clip", "capital_L35", "shaft_nearblack"):
        v = [r[k] for r in rs if k in r]
        if v: out[k] = float(np.mean(v))
    out["water_rgb"] = np.mean([r["water_rgb"] for r in rs], 0).tolist()
    lab = {}
    for n in ("water", "capital", "shaft", "base", "frag", "amph", "seabed"):
        a = np.array([r["lab"][n] for r in rs if n in r["lab"]])
        if len(a): lab[n] = dict(graded_Lab=np.median(a[:, :3], 0).round(1).tolist(), orig_Lab=np.median(a[:, 3:], 0).round(1).tolist() if False else None)
    out["lab"] = lab
    return out
if __name__ == "__main__":
    G, OUT = sys.argv[1], sys.argv[2]; step = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    og = reader(SRC, step=1); gg = reader(G, step=1); rs = []; ser = []
    for (i, o), (j, g) in zip(og, gg):
        if i % step == 0:
            r = frame(i, o, g); rs.append(r); ser.append(r["water_ratio"])
        else:
            yo = o.astype(np.float32) @ LUMA; ac = mask("column", i); m = np.ones((H, W), bool)
            allm = ac > .5
            for ns in OBJ.values():
                for n in ns:
                    a_ = mask(n, i); allm |= (a_ > .5) if a_ is not None else False
            w = ~di(allm, 31); ser.append(float((g.astype(np.float32) @ LUMA)[w].mean() / yo[w].mean()))
    s_ = summary(rs); s_["water_ratio_all"] = dict(mean=float(np.mean(ser)), std=float(np.std(ser)), max_step=float(np.abs(np.diff(ser)).max()))
    json.dump(dict(frames=rs, summary=s_, series=ser), open(OUT, "w")); print(json.dumps(s_))
