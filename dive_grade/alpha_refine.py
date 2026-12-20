"""Diver alpha refinement (kills the dark rim / concavity leaks of the warped SAM masks).
Inside the uncertain band of the diver alpha (0.02..0.95, dilated) the alpha is re-estimated from the image itself: local foreground / background
colour models (normalised convolution of the confident interior / confident water, in Lab) -> projection ("colour line") alpha, used where the two
colour models are separable, the original alpha elsewhere; guided-filter snap to the image edges, then a steepening so the transition is ~3 px.
Original masks are never touched: result -> work/masks_final2/{j}_d.png  (columns are copied as they are).
usage: alpha_refine.py [j0 j1]   |   alpha_refine.py test j"""
import sys, os, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
os.environ.setdefault("USE_PARTS", "0")
import grade as G
W = G.W; SRC = W / "masks_final"; DST = W / "masks_final2"

def refine(j, ret_all=False):
    d0 = cv2.imread(str(SRC / f"{j:04d}_d.png"), 0).astype(np.float32) / 255.; c0 = cv2.imread(str(SRC / f"{j:04d}_c.png"), 0).astype(np.float32) / 255.
    ys, xs = np.nonzero(d0 > 0.02)
    if len(ys) < 100: return d0, d0
    pad = 40; y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, G.OH), max(xs.min() - pad, 0), min(xs.max() + pad, G.OW)
    im = G.frame_i(j)[y0:y1, x0:x1]; d = d0[y0:y1, x0:x1]; c = c0[y0:y1, x0:x1]
    lab = G.rgb2lab(im).astype(np.float32); lab[..., 0] *= 0.8
    k3 = np.ones((3, 3), np.uint8)
    FG = cv2.erode((d > 0.92).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    BGm = ((cv2.dilate((d > 0.02).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0) & (c < 0.03)).astype(np.float32)
    def nc(x, m, s): return cv2.GaussianBlur(x * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-4)
    Fc = np.stack([nc(lab[..., k], FG, 9.0) for k in range(3)], -1); Bc = np.stack([nc(lab[..., k], BGm, 12.0) for k in range(3)], -1)
    okF = cv2.GaussianBlur(FG, (0, 0), 9.0) > 0.02; okB = cv2.GaussianBlur(BGm, (0, 0), 12.0) > 0.02
    FB = Fc - Bc; den = (FB ** 2).sum(-1) + 1.0
    ac = np.clip(((lab - Bc) * FB).sum(-1) / den, 0, 1)
    sep = np.sqrt((FB ** 2).sum(-1)); conf = G.smoothstep(9.0, 22.0, sep) * (okF & okB)
    U = cv2.dilate(((d > 0.02) & (d < 0.95)).astype(np.uint8), k3, iterations=2).astype(np.float32); U = cv2.GaussianBlur(U, (0, 0), 1.0)
    a = d + U * (conf * ac + (1 - conf) * d - d)
    a = np.where(d > 0.95, np.maximum(a, d * 0.0 + np.minimum(d, 1.0)), a)
    g = cv2.ximgproc.guidedFilter(np.ascontiguousarray(im, np.float32), np.ascontiguousarray(a, np.float32), 3, 1e-3)
    a = a + U * (np.clip(g, 0, 1) - a)
    a = d + np.clip(U * 1.0, 0, 1) * (G.smoothstep(0.24, 0.76, a) - d)
    out = d0.copy(); out[y0:y1, x0:x1] = np.clip(a, 0, 1)
    return (out, d0)

def width(a):
    hard = (a > 0.5).astype(np.uint8); per = cv2.Canny(hard * 255, 50, 150).sum() / 255.
    return ((a > 0.05) & (a < 0.95)).sum() / max(per, 1)

def run(j0=0, j1=400):
    DST.mkdir(exist_ok=True); t0 = time.time(); ws = []
    for j in range(j0, j1):
        a, d0 = refine(j); cv2.imwrite(str(DST / f"{j:04d}_d.png"), np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
        cf = SRC / f"{j:04d}_c.png"; df = DST / f"{j:04d}_c.png"
        if not df.exists(): df.write_bytes(cf.read_bytes())
        ws.append((width(d0), width(a), float(np.abs(a - d0).mean() * 1e3)))
        if j % 25 == 0: print(f"[ar] {j} {time.time()-t0:.0f}s width {ws[-1][0]:.1f}->{ws[-1][1]:.1f}", flush=True)
    ws = np.array(ws); print("[ar] mean transition width %.2f -> %.2f px; mean|da|x1e3 %.2f" % (ws[:, 0].mean(), ws[:, 1].mean(), ws[:, 2].mean()))

if __name__ == "__main__":
    if sys.argv[1] == "test":
        j = int(sys.argv[2]); a, d0 = refine(j); print("width %.2f -> %.2f" % (width(d0), width(a)))
        ys, xs = np.nonzero(d0 > 0.5); y0, x0 = ys.min() - 20, xs.min() - 20; box = (y0 + 40, y0 + 260, x0, x0 + 330)
        im = np.clip(G.frame_i(j)[..., ::-1] * 255 + .5, 0, 255).astype(np.uint8)
        def ov(m):
            c = im.copy().astype(np.float32); c[..., 2] = c[..., 2] * (1 - 0.5 * m) + 255 * 0.5 * m; return c.astype(np.uint8)
        S = np.hstack([im[box[0]:box[1], box[2]:box[3]], ov(d0)[box[0]:box[1], box[2]:box[3]], ov(a)[box[0]:box[1], box[2]:box[3]]])
        cv2.imwrite("/tmp/ar_test.jpg", cv2.resize(S, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])
    else: run(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 400)
