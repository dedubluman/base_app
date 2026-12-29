"""rough bright-blob track around the brief's table (crop / prompt placement only) + 960x840 proxy of all frames"""
from shell.base import *
from multiprocessing import Pool
T = "0:2315,1010,136x108 | 20:2257,1434,133x124 | 40:2279,1751,149x121 | 60:2223,1643,146x105 | 80:2330,1560,121x90 | 100:2404,1590,105x99 | 120:2279,1618,211x124 | 140:2488,1768,295x183 | 160:2070,1994,351x289 | 180:2268,1935,454x401 | 200:1699,2289,466x609 | 220:2362,2294,401x762 | 240:2505,2095,469x868 | 260:2136,2349,510x970 | 280:2169,2564,585x1082 | 300:2085,2649,575x1023 | 320:2126,2578,553x942 | 340:2422,2185,532x861 | 360:2471,2495,513x805 | 380:2275,2171,448x672 | 400:2322,2062,342x491 | 420:2209,2137,280x392 | 440:2153,2011,202x336 | 460:2016,1907,158x248 | 480:2012,1649,124x183"
def chunk(a): return [x.copy() for x in read(a, min(124, 495 - a), 960, 840, "rgb24")]
if __name__ == "__main__":
    with Pool(4) as P: X = np.stack(sum(P.map(chunk, range(0, 495, 124)), []))
    np.save(WORK / "prox.npy", X); print(X.shape)
    for k, f in RAW_FILES.items():
        s = cv2.resize(cv2.imread(str(f))[..., ::-1], (960, 840), interpolation=cv2.INTER_AREA).astype(np.float32); d = [np.abs(X[j] - s).mean() for j in range(AB[k] - 2, AB[k] + 3)]; print(k, np.round(d, 2))
    K = np.array([[float(v) for v in t.replace(":", ",").replace("x", ",").split(",")] for t in T.split("|")]); E = np.stack([np.interp(np.arange(495), K[:, 0], K[:, j]) for j in (1, 2, 3, 4)], 1); out = E.copy()
    for order in (range(495),):
        for i in order:
            L = cv2.cvtColor(X[i].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]; best = None
            for th in (45, 38, 32):
                n, lab, st, ce = cv2.connectedComponentsWithStats((L > th).astype(np.uint8))
                for j in range(1, n):
                    x, y, w, h, a = st[j]; c = np.array([x + w / 2, y + h / 2]) * 4; ea = (E[i, 2] / 4) * (E[i, 3] / 4) * .6; d = np.hypot(*(c - E[i, :2]))
                    if a < .25 * ea or a > 3 * ea or d > 420: continue
                    s = abs(np.log(a / ea)) + d / 200
                    if best is None or s < best[0]: best = (s, *c, w * 4, h * 4)
                if best: break
            if best: out[i] = best[1:]
            else: out[i] = np.nan
    bad = np.isnan(out[:, 0]); 
    for j in range(4): out[bad, j] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), out[~bad, j])
    from scipy.ndimage import median_filter
    m = median_filter(out[:, :2], (7, 1)); o = np.hypot(*(out[:, :2] - m).T) > 60; print("missing", int(bad.sum()), "outliers", np.flatnonzero(o)); out[o, :2] = m[o]
    np.save(WORK / "track.npy", out); K1 = K[:, 0].astype(int); print("vs table", np.round(np.abs(out[K1] - K[:, 1:]).max(1)).astype(int)); print("max step px", np.abs(np.diff(out[:, :2], axis=0)).max(0), "max dev from interp", np.abs(out[:, :2] - E[:, :2]).max(0))
