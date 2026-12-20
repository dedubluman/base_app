"""Pass 3 alpha: column alpha rebuilt as   SAM/warped mask (0.5 contour) -> trimap band (+-4 px) -> local colour-line matting from the frame itself
-> guided filter (r=3) -> steepening, giving a 3-5 px transition (the pass-2 column feather was ~15 px).  Diver alpha = masks_final2 (already refined).
output: work/masks_final3/{j}_d.png (copy of final2) and {j}_c.png.      usage: alpha3.py [j0 j1] | alpha3.py test j"""
import sys, os, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
os.environ.setdefault("USE_PARTS", "0")
import grade as G
W = G.W; D2 = W / "masks_final2"; C0 = W / "masks_final"; DST = W / "masks_final3"

def nc(x, m, s): return cv2.GaussianBlur(x * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-4)

def refine_col(j):
    c0 = cv2.imread(str(C0 / f"{j:04d}_c.png"), 0).astype(np.float32) / 255.; d = cv2.imread(str(D2 / f"{j:04d}_d.png"), 0).astype(np.float32) / 255.
    hard = (c0 > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hard, 8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 300: hard[lab == k] = 0
    if hard.sum() < 300: return np.zeros_like(c0)
    im = G.frame_i(j); labim = G.rgb2lab(im).astype(np.float32); labim[..., 0] *= 0.8
    e5 = np.ones((5, 5), np.uint8); e9 = np.ones((9, 9), np.uint8)
    FG = cv2.erode(hard, np.ones((9, 9), np.uint8)).astype(np.float32); BG = ((cv2.dilate(hard, np.ones((13, 13), np.uint8)) == 0) & (d < 0.05)).astype(np.float32)
    U = ((cv2.dilate(hard, e9) > 0) & (cv2.erode(hard, e9) == 0)).astype(np.float32)
    Fc = np.stack([nc(labim[..., k], FG, 8.0) for k in range(3)], -1); Bc = np.stack([nc(labim[..., k], BG, 10.0) for k in range(3)], -1)
    okF = cv2.GaussianBlur(FG, (0, 0), 8.0) > 0.01; okB = cv2.GaussianBlur(BG, (0, 0), 10.0) > 0.01
    FB = Fc - Bc; den = (FB ** 2).sum(-1) + 1.0; ac = np.clip(((labim - Bc) * FB).sum(-1) / den, 0, 1)
    conf = G.smoothstep(8.0, 20.0, np.sqrt((FB ** 2).sum(-1))) * (okF & okB)
    a_init = cv2.GaussianBlur(hard.astype(np.float32), (0, 0), 1.5)
    a = np.where(U > 0, conf * ac + (1 - conf) * a_init, hard.astype(np.float32))
    g = cv2.ximgproc.guidedFilter(np.ascontiguousarray(im, np.float32), np.ascontiguousarray(a, np.float32), 3, 1e-3)
    a = np.where(U > 0, np.clip(g, 0, 1), a)
    a = np.where(U > 0, G.smoothstep(0.25, 0.75, a), a)
    return np.minimum(a, 1 - d).astype(np.float32)

def width(a):
    hard = (a > 0.5).astype(np.uint8); per = cv2.Canny(hard * 255, 50, 150).sum() / 255.
    return ((a > 0.05) & (a < 0.95)).sum() / max(per, 1)

def run(j0=0, j1=400):
    DST.mkdir(exist_ok=True); t0 = time.time(); ws = []
    for j in range(j0, j1):
        a = refine_col(j); cv2.imwrite(str(DST / f"{j:04d}_c.png"), np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
        df = DST / f"{j:04d}_d.png"
        if not df.exists(): df.write_bytes((D2 / f"{j:04d}_d.png").read_bytes())
        c0 = cv2.imread(str(C0 / f"{j:04d}_c.png"), 0).astype(np.float32) / 255.
        if (c0 > 0.5).sum() > 2000: ws.append((width(c0), width(a)))
        if j % 50 == 0: print(f"[a3] {j} {time.time()-t0:.0f}s", flush=True)
    ws = np.array(ws); print("[a3] column transition width %.1f -> %.1f px (n=%d)" % (ws[:, 0].mean(), ws[:, 1].mean(), len(ws)))

if __name__ == "__main__":
    if sys.argv[1] == "test":
        j = int(sys.argv[2]); a = refine_col(j); c0 = cv2.imread(str(C0 / f"{j:04d}_c.png"), 0).astype(np.float32) / 255.; print("width %.1f -> %.1f" % (width(c0), width(a)))
    else: run(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 400)
