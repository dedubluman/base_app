"""contact sheet: crops around the shell from finished pictures. python -m shell.sheet2 OUT.png j,j,... [v1|v2 file or grd]  rows: version 1, version 2"""
import sys
from shell.base import *
from shell.timemap import build as tm
from shell.jerk import dec
def crop(im, c, r, px=400): x0, y0 = int(np.clip(c[0] - r, 0, max(im.shape[1] - 2 * r, 0))), int(np.clip(c[1] - r, 0, max(im.shape[0] - 2 * r, 0))); return cv2.resize(im[y0:y0 + 2 * r, x0:x0 + 2 * r], (px, px), interpolation=cv2.INTER_AREA if 2 * r > px else cv2.INTER_CUBIC)
def label(im, t): cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4); cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1); return im
def get(j, src, d):
    """picture j of a file, or of the graded frames before encoding (nearest real frame)"""
    u = tm()[0]
    if src.endswith(".mp4"): return dec(src, j, 1)[0].copy(), np.load(WORK / f"{d}/{int(round(u[j])):04d}.npy")[..., 1]
    i = int(round(u[j])); return (f16(np.load(WORK / f"{src}/{i:04d}.npy")) * 255 + .5).astype(np.uint8), np.load(WORK / f"{d}/{i:04d}.npy")[..., 1]
if __name__ == "__main__":
    out, F = sys.argv[1], [int(v) for v in sys.argv[2].split(",")]; rows = [a.split(":") for a in sys.argv[3:]] or [("v1", str(REPO / "output/shell_graded_9x16.mp4"), "grdw"), ("v2", "grd2", "grdw2")]; T = []
    for n, s, d in rows:
        t = []
        for j in F: im, m = get(j, s, d); ys, xs = np.nonzero(m > 127); r = int(np.clip(.62 * max(np.ptp(xs), np.ptp(ys)), 130, 540)); t.append(label(crop(im, (xs.mean(), (ys.min() + ys.max()) / 2), r), f"{n} {j}"))
        T.append(np.hstack(t))
    cv2.imwrite(out, np.vstack(T)[..., ::-1])
