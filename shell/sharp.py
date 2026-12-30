"""measured edge blur of every used frame on its own raw picture (work/stab_L.npy), output px: at the strongest edges the gradient at two scales gives the sigma of the edge; per edge direction, because motion blurs only one. sig = blur of the worst direction, sigb = of the best one, on the shell with a margin of stone.
python -m shell.sharp -> work/sharp.json"""
import json
from multiprocessing import Pool
from shell.base import *
U = [int(i) for i in used()]; S1, S2 = .9, 2.7
def one(k):
    cv2.setNumThreads(1); y = np.load(WORK / "stab_L.npy", mmap_mode="r")[k].astype(np.float32); g = (cv2.resize(np.array(np.load(WORK / "guide_S.npy", mmap_mode="r")[k]), (OW, OH)) > 127).astype(np.uint8); ys, xs = np.nonzero(g); p = 40; q = np.s_[max(ys.min() - p, 0):ys.max() + p, max(xs.min() - p, 0):xs.max() + p]; y, g = y[q], g[q]; m = cv2.dilate(g, np.ones((41, 41), np.uint8)) > 0
    gr = lambda s: (lambda b: (cv2.Sobel(b, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(b, cv2.CV_32F, 0, 1) / 8))(blur(y, s)); ax, ay = gr(S1); bx, by = gr(S2); B = np.hypot(bx, by); nx, ny = bx / (B + 1e-6), by / (B + 1e-6); h, w = B.shape; Y, X = np.mgrid[:h, :w].astype(np.float32); at = lambda v, t: cv2.remap(v, X + t * nx, Y + t * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    pk = (B >= at(B, 1.)) & (B >= at(B, -1.)) & m; ang = np.degrees(np.arctan2(ny, nx)) % 180; A = np.maximum.reduce([at(ax * nx + ay * ny, t) for t in (-1., -.5, 0., .5, 1.)]); out = []
    for b in range(8):
        d = np.abs((ang - b * 22.5 + 90) % 180 - 90) < 17; v = pk & d
        if v.sum() < 40: out.append(np.nan); continue
        t = np.percentile(B[v], 80); v &= (B >= max(t, .5)); 
        if v.sum() < 12: out.append(np.nan); continue
        r = np.clip(A[v] / B[v], 1.001, S2 / S1 * .999) ** 2; s = np.sqrt(np.clip((S2 ** 2 - r * S1 ** 2) / (r - 1), 0, 400)); out.append(float(np.median(s)))
    return out
if __name__ == "__main__":
    with Pool(3) as P: R = np.array(P.map(one, range(len(U)), chunksize=8))
    w = np.nanmax(R, 1); b = np.nanmin(R, 1); (WORK / "sharp.json").write_text(json.dumps({i: dict(sig=round(float(a), 3), sigb=round(float(c), 3), bins=[None if not np.isfinite(v) else round(float(v), 2) for v in r]) for i, a, c, r in zip(U, w, b, R)})); from shell.timemap import build as tm; u = tm()[0]
    for a, e, st in ((0, 90, 2), (90, 420, 15), (420, 450, 1)): print([(j, round(float(np.interp(u[j], U, w)), 1), round(float(np.interp(u[j], U, b)), 1)) for j in range(a, e, st)])
