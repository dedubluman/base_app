"""Yellow snorkel tip in his shade (source frames 278-337): in the source it has the colour of his skin there, no colour rule or SAM click separates it.  Its place is followed from three known frames by matching its
surroundings (dark tube end on one side, hair below) -> work/tip.json {frame: [X, Y]} in source px; only its hue is changed (render916)."""
import json
import numpy as np, cv2
from .common import *
from . import plan as PL
H = 26
if __name__ == "__main__":
    cam = {int(i): np.array(m) for i, m in json.loads((WORK / "cam.json").read_text()).items()}; key = {286: (635, 1551), 293: (621, 1546), 325: (520, 1460)}; U = [i for i in PL.used() if 278 <= i <= 337]
    im = {i: cv2.GaussianBlur(luma(load16(WORK / "roi" / f"{i:04d}.png")), (0, 0), 1.2).astype(np.float32) for i in U}; T = {i: (cam[i] @ np.array([*p, 1.]), 1.0) for i, p in key.items()}
    def patch(i, p, h): r = PL.roi(i); return cv2.getRectSubPix(im[i], (2 * h + 1, 2 * h + 1), (float(p[0] - r[0]), float(p[1] - r[1])))
    def step(a, b, p, guess):
        c = cv2.matchTemplate(patch(b, guess, H + 22), patch(a, p, H), cv2.TM_CCOEFF_NORMED); _, v, _, (x, y) = cv2.minMaxLoc(c); return guess + np.array([x - 22, y - 22], float), float(v)
    def chain(a, seq):
        o = {}; p, v, last = T[a][0], np.zeros(2), a
        for b in seq: q, s = step(last, b, p, p + v); v = .5 * v + .5 * (q - p) if s > .7 else v * .5; p, last = q, b; o[b] = (q, s)
        return o
    k = sorted(key); O = {i: T[i] for i in k}; O.update(chain(k[0], [i for i in U if i < k[0]][::-1])); O.update(chain(k[-1], [i for i in U if i > k[-1]]))
    for a, b in zip(k[:-1], k[1:]):
        m = [i for i in U if a < i < b]; f, g = chain(a, m + [b]), chain(b, m[::-1]); print(a, b, "closing error px", np.round(f[b][0] - T[b][0], 1))
        for i in m: w = (i - a) / (b - a); O[i] = (f[i][0] * (1 - w) + g[i][0] * w, min(f[i][1], g[i][1])); 
        print("  forward/backward apart", [(i, round(float(np.hypot(*(f[i][0] - g[i][0]))), 1)) for i in m])
    (WORK / "tip.json").write_text(json.dumps({i: [round(float(v), 1) for v in O[i][0]] for i in sorted(O)})); print({i: round(O[i][1], 2) for i in sorted(O)})
