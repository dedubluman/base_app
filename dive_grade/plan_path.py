"""Diver path + flex detection + speed ramp + single combined (stabilise + 9:16 crop) warp.
usage: plan_path.py plan   -> work/plan.json (path, timeline)      [fast, numeric]
       plan_path.py warp   -> work/frames_W/*.png (1080x1920 16-bit)"""
import sys, json, glob; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
W = Path("/home/user/base_app/work"); N = 115; SW, SH = 3840, 3360; K = SW / 1008
CW, CH = 1350, 2400; OW, OH = 1080, 1920; S = OW / CW
def unpack(f): return np.unpackbits(np.load(f))[:882 * 1008].reshape(882, 1008).astype(bool)

def load_A():
    meta = json.load(open(W / "maskA/stageA_meta.json")); idx = [r["src_idx"] for r in meta]
    dv, cl = {}, {}
    for i in idx:
        fs = [f for f in glob.glob(str(W / f"maskA/diver_*_{i:04d}.npy"))]
        if fs: dv[i] = np.any([unpack(f) for f in fs], 0)
        f = W / f"maskA/col_7_{i:04d}.npy"
        if f.exists(): cl[i] = unpack(f)
    return idx, dv, cl

def interp_series(idx, vals, n=N):
    vals = np.asarray(vals, float)
    return np.stack([np.interp(np.arange(n), idx, vals[:, k]) for k in range(vals.shape[1])], 1)

def ramp(s, sk, a, r1, r2, vmin=0.4, vend=0.75):
    def sm(x): x = np.clip(x, 0, 1); return x * x * x * (x * (x * 6 - 15) + 10)       # smootherstep (C2)
    v = np.ones_like(s)
    d = sk - a
    v = np.where(s < d, 1 - (1 - vmin) * sm((s - (d - r1)) / r1), v)
    v = np.where((s >= d) & (s <= sk + a), vmin, v)
    v = np.where(s > sk + a, vmin + (vend - vmin) * sm((s - (sk + a)) / r2), v)
    return v

def plan():
    idx, dv, cl = load_A(); ok = [i for i in idx if i in dv and dv[i].sum() > 200]
    bb, ct, upw = [], [], []
    for i in ok:
        m = dv[i]; ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min() * K, (xs.max() + 1) * K, ys.min() * K, (ys.max() + 1) * K
        bb.append([x0, y0, x1, y1]); ct.append([xs.mean() * K, ys.mean() * K])
        # arm spread: mask width over the upper 45% of its height, relative to its height
        h = ys.max() - ys.min() + 1; up = m[ys.min():ys.min() + int(.45 * h)]
        cols = np.nonzero(up.any(0))[0]; upw.append((cols.max() - cols.min() + 1) / h if len(cols) else 0)
    bb = np.array(bb); ct = np.array(ct); upw = np.array(upw)
    bbi = interp_series(ok, bb); cti = interp_series(ok, ct); upi = np.interp(np.arange(N), ok, upw)
    # column
    cc = [(i, np.nonzero(cl[i])) for i in idx if i in cl and cl[i].sum() > 100]
    colc = interp_series([i for i, _ in cc], [[xs.mean() * K, ys.mean() * K] for _, (ys, xs) in cc]) if cc else None
    # flex: smoothed arm-spread; key = centre of the interval above 75% of the (robust) peak
    us = gaussian_filter1d(upi, 3); base = np.percentile(us, 10); pk = np.percentile(us, 97)
    thr = base + 0.75 * (pk - base); above = np.nonzero(us >= thr)[0]
    runs = np.split(above, np.where(np.diff(above) > 3)[0] + 1); run = max(runs, key=len)
    f0, f1 = int(run.min()), int(run.max()); f_key = float(f0 + np.argmax(us[f0:f1 + 1]) * 0.5 + (f1 - f0) * 0.25)
    print(f"[plan] diver masks on {len(ok)}/{len(idx)} sampled frames; arm-spread base {base:.2f} peak {pk:.2f}; flex plateau frames {f0}-{f1}, centre {f_key:.1f} (t={f_key/15:.2f}s)")
    # camera shake (refined cam pairs): u = cumulative content displacement; shake = highpass(u)
    cp = np.load(W / "cam_pairs.npy"); u = np.vstack([[0, 0], np.cumsum(cp[:, :2], 0)])
    shake = u - gaussian_filter1d(u, 6, axis=0, mode="nearest")
    # follow path: bbox centre smoothed (Savitzky-Golay over ~2 s)
    tgt = np.stack([(bbi[:, 0] + bbi[:, 2]) / 2, (bbi[:, 1] + bbi[:, 3]) / 2], 1)
    sm = np.stack([savgol_filter(tgt[:, k], 45, 2, mode="interp") for k in range(2)], 1)
    # composition: diver bbox centre at 0.46*CH from top; bias toward the column (max 12% of crop width)
    ymid = (bbi[:, 1] + bbi[:, 3]) / 2
    CHn, CWn = 1920, 1080   # 1:1 crop (scale 1.0): never upscale; limited by the low diver position vs. the frame bottom
    global CW, CH, S
    CW, CH = CWn, CHn; S = OW / CW
    cx = sm[:, 0].copy()
    if colc is not None:
        cxs = savgol_filter(colc[:, 0], 45, 2, mode="interp"); cx = cx + np.clip(0.30 * (cxs - sm[:, 0]), -0.12 * CW, 0.12 * CW)
    cy = sm[:, 1] + (0.5 - 0.46) * CH
    cy = np.minimum(cy, SH - 24 - CH / 2); cy = savgol_filter(cy, 31, 2, mode="interp"); cy = np.minimum(cy, SH - 20 - CH / 2)
    cx = cx + shake[:, 0]; cy = cy + shake[:, 1]
    cx0, cy0 = cx.copy(), cy.copy()
    cx = np.clip(cx, CW / 2 + 12, SW - CW / 2 - 12); cy = np.clip(cy, CH / 2 + 12, SH - CH / 2 - 12)
    print(f"[plan] edge clamp moved the crop on {(np.abs(cx-cx0)+np.abs(cy-cy0) > 0.5).sum()} frames (max {np.max(np.abs(cx-cx0)+np.abs(cy-cy0)):.1f}px)")
    # constraints: whole diver (+margin) inside crop, crop inside the frame
    pad = 40; viol = 0; margins = []
    for t in range(N):
        l, r, tp, bt = cx[t] - CW / 2, cx[t] + CW / 2, cy[t] - CH / 2, cy[t] + CH / 2
        mh = min(bbi[t, 0] - l, r - bbi[t, 2]) / CW; mt = (bbi[t, 1] - tp) / CH; mb = (bt - bbi[t, 3]) / CH
        margins.append([mh, mt, mb]); viol += int(mh < .06 or mt < .08 or mb < .05)
        if l < 0 or r > SW or tp < 0 or bt > SH: viol += 100
    margins = np.array(margins)
    print(f"[plan] crop {CW}x{CH} -> {OW}x{OH} (scale {S:.3f}); margins min: side {margins[:,0].min():.3f} top {margins[:,1].min():.3f} bottom {margins[:,2].min():.3f}; violations {viol}")
    print(f"[plan] shake highpass std px: {shake.std(0).round(2)}, diver bbox height range {np.ptp(bbi[:,3]-bbi[:,1]):.0f} (min {np.min(bbi[:,3]-bbi[:,1]):.0f}, max {np.max(bbi[:,3]-bbi[:,1]):.0f})")
    # timeline: 30 fps with speed ramp (source seconds -> output seconds)
    sk = f_key / 15.0; a = max(0.5, (f1 - f0) / 15 / 2 * 0.8); r1, r2 = 1.5, 2.1
    s_grid = np.linspace(0, 114 / 15, 20001); v = ramp(s_grid, sk, a, r1, r2)
    tau = np.concatenate([[0], np.cumsum(0.5 * (1 / v[1:] + 1 / v[:-1]) * np.diff(s_grid))]); T = tau[-1]
    nout = int(np.floor(T * 30)) + 1; tj = np.arange(nout) / 30.0
    sj = np.interp(tj, tau, s_grid); fj = sj * 15
    print(f"[plan] speed ramp: 1.0x -> 0.40x (hold {sk-a:.2f}-{sk+a:.2f}s source, centre {sk:.2f}s) -> 0.75x; total output {T:.2f}s, {nout} frames @30fps; interpolated frames needed: {int((np.abs(fj-np.round(fj))>0.03).sum())}")
    json.dump({"flex_frames": [f0, f1], "flex_centre": f_key, "arm_spread": upi.tolist(), "bbox": bbi.tolist(), "centre": [cx.tolist(), cy.tolist()],
               "col": None if colc is None else colc.tolist(), "ramp": {"sk": sk, "a": a, "r1": r1, "r2": r2, "vmin": 0.4, "vend": 0.75}, "CW": CW, "CH": CH,
               "T": T, "fj": fj.tolist(), "margins": margins.tolist(), "shake": shake.tolist()}, open(W / "plan.json", "w"))

def warp():
    P = json.load(open(W / "plan.json")); cx, cy = P["centre"]; (W / "frames_W").mkdir(exist_ok=True)
    global CW, CH, S
    CW, CH = P["CW"], P["CH"]; S = OW / CW
    for t in range(N):
        im = cv2.imread(str(W / f"frames_src/{t+1:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
        M = np.array([[S, 0, OW / 2 - S * cx[t]], [0, S, OH / 2 - S * cy[t]]], np.float32)
        out = cv2.warpAffine(im, M, (OW, OH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(W / f"frames_W/{t:04d}.png"), np.clip(out * 65535 + .5, 0, 65535).astype(np.uint16))
    print("[warp] wrote", N, "frames", flush=True)

if __name__ == "__main__":
    {"plan": plan, "warp": warp}[sys.argv[1]]()
