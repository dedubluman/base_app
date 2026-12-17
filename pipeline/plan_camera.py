"""Plan the single virtual camera: stabilising warps B_f, diver-following 9:16 crop path (L1-optimal LP),
and the composite out->src affine per frame.  Saves work/camera.json (+ prints diagnostics)."""
import sys, json, pickle
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2
from scipy.ndimage import median_filter
cv2.setNumThreads(1)
from pipeline.common import *
from pipeline import camera as CM

LAMS = (1.0, 8.0, 40.0)
W_CX, W_CY, W_HC = 1.0, 0.8, 1.0
SMOOTH_MULT = (1.0, 1.0, 0.3)
DMAX_HC = 22.0                   # px / source frame (~0.9 %/frame, ~13 %/s at 2500 px)
UNDER_HC = 0.3                   # extra cost on a crop smaller than the target (cut-off arms)
FILL = 0.62                      # target diver height / crop height


def load_diver_stats(q=0.005, sig=1.5):
    """Diver bbox / torso centroid from the soft MatAnyone alpha only (1/4 res). The bbox is the alpha-mass
    [q, 1-q] extent on each axis, so isolated bubble specks never drive the zoom; every series is Gaussian-smoothed."""
    from scipy.ndimage import gaussian_filter1d
    S = 4
    rows = []
    for i in range(N_FRAMES):
        a = cv2.imread(str(WORK / "masks_mat" / f"{i:05d}.png"), 0)
        A = cv2.resize(a, (FULL_W // S, FULL_H // S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        st = CM.diver_stats([A > 0.5])[0]
        for ax, (k0, k1) in ((0, ("y0", "y1")), (1, ("x0", "x1"))):
            c = np.cumsum(A.sum(axis=1 - ax)); c /= c[-1]
            st[k0] = int(np.searchsorted(c, q)); st[k1] = int(np.searchsorted(c, 1 - q)) + 1
        for k in ("x0", "x1", "y0", "y1", "tx", "ty"):
            st[k] = st[k] * S
        rows.append(st)
    for k in ("x0", "x1", "y0", "y1", "tx", "ty"):
        v = gaussian_filter1d(np.array([r[k] for r in rows], float), sig, mode="nearest")
        for r, x in zip(rows, v):
            r[k] = float(x)
    return rows


def main(win=31):
    tr = pickle.load(open(WORK / "track.pkl", "rb"))
    C = CM.cumulative(tr["T"])
    Bs, P0, Ps = CM.stabilising_warps(C, win=win)
    st = load_diver_stats()
    T = N_FRAMES
    def tf(B, x, y):
        v = B @ np.array([x, y, 1.0]); return v[0], v[1]
    tgt = np.zeros((T, 3)); lo = []; hi = []
    bw = np.array([s["x1"] - s["x0"] for s in st], float); bh = np.array([s["y1"] - s["y0"] for s in st], float)
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d
    bw_s, bh_s = median_filter(bw, 5, mode="nearest"), median_filter(bh, 5, mode="nearest")
    for f in range(T):
        s = st[f]; B = Bs[f]
        txs, tys = tf(B, s["tx"], s["ty"])
        bcx, bcy = tf(B, (s["x0"] + s["x1"]) / 2, (s["y0"] + s["y1"]) / 2)
        hc_h = bh_s[f] / FILL
        hc_w = 1.12 * bw_s[f] / CM.ASPECT
        tgt[f] = [txs, 0.5 * tys + 0.5 * bcy, np.clip(max(hc_h, hc_w), CM.HC_MIN, CM.HC_MAX)]
        q = np.array([[0, 0, 1], [FULL_W, 0, 1], [0, FULL_H, 1], [FULL_W, FULL_H, 1]]) @ B.T
        mx, my = CM.MARGIN / 2 * FULL_W, CM.MARGIN / 2 * FULL_H
        lo.append((max(q[0, 0], q[2, 0]) + mx, max(q[0, 1], q[1, 1]) + my))
        hi.append((min(q[1, 0], q[3, 0]) - mx, min(q[2, 1], q[3, 1]) - my))
    # zoom target: widen spikes into short plateaus (arm-spread events) before the LP
    tgt[:, 2] = gaussian_filter1d(maximum_filter1d(tgt[:, 2], 9, mode="nearest"), 3.0, mode="nearest")
    p = CM.l1_path(tgt, lo, hi, weights=(W_CX, W_CY, W_HC), dmax_hc=DMAX_HC, lams=LAMS, smooth_mult=SMOOTH_MULT, under_hc=UNDER_HC)
    Ms = [CM.out_to_src(Bs[f], *p[f]) for f in range(T)]
    # diagnostics
    d1 = np.abs(np.diff(p, axis=0)); d2 = np.abs(np.diff(p, 2, axis=0)); d3 = np.abs(np.diff(p, 3, axis=0))
    print("mean |p-target| cx,cy,hc:", np.abs(p - tgt).mean(0).round(1), "max", np.abs(p - tgt).max(0).round(0))
    print("max |d1| per frame (px):", d1.max(0).round(1), " max |d2|:", d2.max(0).round(1), " max |d3|:", d3.max(0).round(2))
    print("hc every 10 frames:", p[::10, 2].round(0).tolist(), "\ntarget hc       :", tgt[::10, 2].round(0).tolist())
    print("hc range", p[:, 2].min().round(0), p[:, 2].max().round(0), "max zoom speed %.2f%%/frame" % (100 * (np.abs(np.diff(p[:, 2])) / p[:-1, 2]).max()))
    # torso offset from crop centre in output px, and diver height fill
    off = []; fill = []
    for f in range(T):
        s = st[f]; k = p[f, 2] / CM.OUT_H
        txs, tys = tf(Bs[f], s["tx"], s["ty"])
        off.append(((txs - p[f, 0]) / k, (tys - p[f, 1]) / k)); fill.append(bh[f] / p[f, 2])
    off = np.array(off)
    print("torso offset from crop centre (output px): mean|x| %.0f max|x| %.0f  mean|y| %.0f max|y| %.0f" % (np.abs(off[:, 0]).mean(), np.abs(off[:, 0]).max(), np.abs(off[:, 1]).mean(), np.abs(off[:, 1]).max()))
    fill = np.array(fill); print("diver height fill: frame0 %.2f  f60 %.2f f93 %.2f f135 %.2f; max %.2f" % (fill[0], fill[60], fill[93], fill[135], fill.max()))
    # margin check: crop corners mapped to source px inside the frame?
    worst = 1e9
    for f in range(T):
        c = np.array([[0, 0, 1], [CM.OUT_W, 0, 1], [0, CM.OUT_H, 1], [CM.OUT_W, CM.OUT_H, 1]]) @ np.vstack([Ms[f], [0, 0, 1]]).T
        c = c.T if c.shape[0] == 3 else c
        pts = (np.array([[0, 0, 1], [CM.OUT_W, 0, 1], [0, CM.OUT_H, 1], [CM.OUT_W, CM.OUT_H, 1]]) @ Ms[f].T)
        worst = min(worst, pts[:, 0].min(), pts[:, 1].min(), FULL_W - pts[:, 0].max(), FULL_H - pts[:, 1].max())
    print("min distance of any crop corner to the frame border: %.0f px (must be > 0)" % worst)
    # hero frame: largest diver x most spread arms
    area = np.array([s["area"] for s in st], float)
    score = (area / area.max()) * (median_filter(bw, 5) / bw.max())
    hero = int(np.argmax(score))
    print("hero frame", hero, "score", score[hero].round(3), "| frame 93 score %.3f" % score[93])
    json.dump(dict(p=p.tolist(), target=tgt.tolist(), B=[b.tolist() for b in Bs], M=[m.tolist() for m in Ms], hero=hero,
                   fill=fill.tolist(), score=score.tolist(), bw=bw.tolist(), bh=bh.tolist()), open(WORK / "camera.json", "w"))


if __name__ == "__main__":
    main()
