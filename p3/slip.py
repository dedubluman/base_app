"""Shaft mask slip metric (section 1/3 of Revision 3).
rows y in [cb+90, cb+300] step 6 (cb = capital bottom); mask L/R edge vs strongest |dI/dx| of ORIGINAL luma (sigma 1.6) within +-14 px."""
import sys; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2, json
from p3.rd import *
from col.grade2 import column_weights
def capital_bottom(ys, ac):
    r = column_weights(ys, ac)
    if r is None: return None
    wc = r[0] * (ac > .3); rs = wc.sum(1); cs = (ac > .5).sum(1)
    ok = np.nonzero((rs > 0.3 * np.maximum(cs, 1)) & (cs > 20))[0]
    return int(ok.max()) if len(ok) else None
def slip_frame(rgb, ac, dx=0.0, cb=None):
    y = cv2.GaussianBlur(rgb.astype(np.float32) @ LUMA / 255, (0, 0), 1.6); gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    if cb is None: cb = capital_bottom(y, ac)
    if cb is None: return None
    res = []
    for r in range(cb + 90, cb + 301, 6):
        if r >= H: break
        m = ac[r] > .5
        if m.sum() < 20: continue
        xs = np.nonzero(m)[0]; mL, mR = xs.min(), xs.max() + 1.0   # edge positions (pixel-edge coordinates)
        mL += dx; mR += dx
        def peak(c, sign):
            lo, hi = int(max(2, c - 14)), int(min(W - 3, c + 14)); seg = np.abs(gx[r, lo:hi + 1])
            return lo + int(np.argmax(seg)) + .5            # +.5: sobel centre of pixel -> pixel-edge coordinate
        gL = peak(mL, +1); gR = peak(mR, -1)                 # object brighter-or-darker? decide by sign below
        res.append((mL, mR, gL, gR))
    return cb, res
def frame_slip(rgb, ac, dx=0.0):
    """returns dict(centre, left_in, right_out, bleed_l, bleed_r) medians over rows, or None. positive centre = mask shifted right of image edge."""
    out = slip_frame(rgb, ac, dx)
    if out is None or not out[1]: return None
    a = np.array(out[1]); dL = a[:, 0] - a[:, 2]; dR = a[:, 1] - a[:, 3]     # +: mask edge right of image edge
    return dict(centre=float(np.median((dL + dR) / 2)), dL=float(np.median(dL)), dR=float(np.median(dR)),
                bleed_l=float(np.median(np.maximum(0, -dL))), bleed_r=float(np.median(np.maximum(0, dR))), n=len(a))
def run(path, mask_dir="col/refined", dx=0.0, step=3):
    rows = []
    for i, f in reader(path, step=step):
        ac = mask("column", i, mask_dir)
        r = frame_slip(f, ac, dx)
        if r: r["f"] = i; rows.append(r)
    return rows
def summarize(rows, c_tol=3, b_tol=4):
    c = np.array([r["centre"] for r in rows]); dl = np.array([r["dL"] for r in rows]); dr = np.array([r["dR"] for r in rows])
    fail = np.array([(abs(r["centre"]) > 3) or max(r["bleed_l"], r["bleed_r"]) > b_tol for r in rows])
    run_, best = 0, 0
    for x in fail: run_ = run_ + 1 if x else 0; best = max(best, run_)
    return dict(n=len(rows), centre_mean=float(c.mean()), centre_min=float(c.min()), centre_max=float(c.max()), left_dL_mean=float(dl.mean()), right_dR_mean=float(dr.mean()), right_dR_max=float(dr.max()), fails=int(fail.sum()), longest_fail_run=int(best))
if __name__ == "__main__":
    dx = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    rows = run(sys.argv[1] if sys.argv[1] != "orig" else SRC, dx=dx); print(json.dumps(summarize(rows)))
