"""artificial contour lines: local brightness profile across the outline (1 px rings, averaged 20 px along the outline). A line = ridge or valley parallel to the outline, 7-20 px away from it, that the plain grade of the same pixels does not have. python -m shell.lines frames|all [step] [file dir: grd|grd2]"""
import sys
from multiprocessing import Pool
from shell.base import *
from shell import frames2 as F2, grade2 as G2, grade as GR
from shell.masks import lab, sdf
def profile(L, d, sg=20., n=24, sign=-1):
    """(rings, outline points): ring q = q..q+1 px outside (sign -1) or inside (+1)"""
    pt = (d <= 0) & (d > -1.5); P = []; dd = sign * d
    for q in range(n): m = ((dd >= q) & (dd < q + 1)).astype(np.float32); w = blur(m, sg); P.append(np.where(w[pt] > 2e-3, blur(L * m, sg)[pt] / np.maximum(w[pt], 1e-6), np.nan))
    return np.array(P)
def line(P, a=7, b=20, r=3): q = np.arange(a, b); return P[q] - .5 * (P[q - r] + P[q + r])
def new(y, ref, d, sign=-1):
    """height of ridges (+) and depth of valleys (-) that the reference does not have, L"""
    A, B = line(profile(y, d, sign=sign)), line(profile(ref, d, sign=sign)); up = np.maximum(A, 0) - np.maximum(B, 0); dn = np.maximum(-A, 0) - np.maximum(-B, 0); f = lambda v: (round(float(np.nanpercentile(np.nanmax(v, 0), 90)), 1), round(float(np.nanmax(v)), 1), int(np.nanargmax(np.nanmax(v, 1))) + 7); return f(up), f(dn)
def one(i):
    cv2.setNumThreads(1)
    if os.environ.get("OLD"): import importlib.util as iu; sp = iu.spec_from_file_location("g2o", os.environ["OLD"]); mo = iu.module_from_spec(sp); sp.loader.exec_module(mo); of = mo.unleak; G2.unleak = lambda c, d, r2, **k: of(c, d, r2 > .5)
    M = F2.cams(); p = F2.look()[i]; (x, W, kb), (y, m, r2, info) = F2.make(i, M[i], p); keep = G2.unleak; G2.unleak = lambda c, *a, **k: c; s0 = G2.layers(x, W, *GR.load_look(), np.hypot(*M[i][:, 0]), kb, p); G2.unleak = keep; q = info["q"]; d = sdf(m)[q].astype(np.float32); L = lambda v: lab(blur(v[q], .7))[..., 0]; o = new(L(y), L(s0[1]), d)
    return i, o
if __name__ == "__main__":
    L = [int(v) for v in sys.argv[1].split(",")] if sys.argv[1] != "all" else [int(i) for i in used()][::int(sys.argv[2]) if len(sys.argv) > 2 else 1]
    with Pool(4) as P: R = P.map(one, L, chunksize=2)
    if len(L) < 25:
        for i, (u, d) in R: print(f"{i:4d} outside: new bright line p90/max {u[0]}/{u[1]} L at {u[2]} px | new dark line {d[0]}/{d[1]} L at {d[2]} px")
    v = np.array([[max(r[1][0][0], r[1][1][0]), max(r[1][0][1], r[1][1][1])] for r in R]); k = v[:, 0].argsort()[::-1][:12]; print("worst (p90/max):", [(R[a][0], *v[a]) for a in k], "| median", np.median(v, 0))
