"""Half-size copies of the used pictures, the five chains outwards from A, B, C, and mask transport between neighbouring pictures.
python -m eel.carry half k n | chains        chains = pure optical-flow transport of the photo outlines: only places the SAM crops"""
import sys, time
from .base import *
HALF = WORK / "half"; PRE = WORK / "pre"; WW, WH = (1240, 900) if CLIP == 2 else (760, 900)                    # source window of the flow, half size = 380 x 450


def chains():
    """picture lists outwards from the anchors; they meet at about t 11 and t 26"""
    U = used(); t = lambda n: n / FPS
    if CLIP == 2: return {f"A{i}": c.tolist() for i, c in enumerate(np.array_split(np.array(U), 4))}
    return dict(Af=[n for n in U if t(n) <= 11.], Bb=[n for n in U if 11. < t(n) <= 21.63][::-1], Bf=[n for n in U if 21.62 <= t(n) <= 26.], Cb=[n for n in U if 26. < t(n) <= 30.27][::-1], Cf=[n for n in U if t(n) >= 30.26])
def half(n): return np.load(HALF / f"{n:04d}.npy")
def window(box):
    """source window (x0, y0) of WW x WH around a box, even numbers, inside the picture"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2; return int(np.clip(cx - WW / 2, 0, W - WW)) // 2 * 2, int(np.clip(cy - WH / 2, 0, H - WH)) // 2 * 2
def cut(im, w): return im[w[1] // 2:(w[1] + WH) // 2, w[0] // 2:(w[0] + WW) // 2]
def bbox(m, th=.5):
    """box of a full half-size mask, source px"""
    ys, xs = np.nonzero(m > th); return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float) * 2
def carry(m0, n0, n1):
    """m0: full half-size 0/1 mask of picture n0 -> (carried, refined) full half-size masks on picture n1"""
    w = window(bbox(m0)); b, r = M.flow_mask(cut(m0, w).astype(np.uint8), cut(half(n0), w), cut(half(n1), w)); o = []
    for q in (b, r): z = np.zeros((H // 2, W // 2), np.uint8); z[w[1] // 2:(w[1] + WH) // 2, w[0] // 2:(w[0] + WW) // 2] = q; o.append(z)
    return o
def iou(a, b): a, b = a > .5, b > .5; return (a & b).sum() / max((a | b).sum(), 1)


def make_half(k, n):
    HALF.mkdir(exist_ok=True); cv2.setNumThreads(1)
    for i in (test_first() + used())[k::n]:
        p = HALF / f"{i:04d}.npy"
        if p.exists(): continue
        while not (DEN / f"{i:04d}.png").exists(): time.sleep(2)
        np.save(HALF / f"tmp{k}.npy", np.rint(small(den(i), W // 2, H // 2) * 255).astype(np.uint8)); (HALF / f"tmp{k}.npy").rename(p)
def test_first():
    from .prep import test_pictures; return test_pictures()


def make_chain(name):
    """transport along one chain; the flow field is composed with the outline (one single resampling per picture), so thin parts do not erode"""
    PRE.mkdir(exist_ok=True); c = chains()[name]; a = name[0]; m = M.outline(a, W // 2, H // 2); X, Y = np.meshgrid(np.arange(W // 2, dtype=np.float32), np.arange(H // 2, dtype=np.float32)); mx, my = X.copy(), Y.copy(); cur = (m > .5).astype(np.uint8); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); g = lambda n, w: cv2.cvtColor(cut(half(n), w), cv2.COLOR_RGB2GRAY)
    prev = ANCHOR[a]; o = []
    for n in c:
        if n != prev:
            w = window(bbox(cur)); f = np.zeros((H // 2, W // 2, 2), np.float32); f[w[1] // 2:(w[1] + WH) // 2, w[0] // 2:(w[0] + WW) // 2] = dis.calc(np.ascontiguousarray(g(n, w)), np.ascontiguousarray(g(prev, w)), None)
            qx, qy = X + f[..., 0], Y + f[..., 1]; mx, my = cv2.remap(mx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.remap(my, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); cur = (cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR) > .5).astype(np.uint8); prev = n
            k, l, s, _ = cv2.connectedComponentsWithStats(cur); cur = (l == 1 + s[1:, 4].argmax()).astype(np.uint8)
        np.save(PRE / f"{n:04d}.npy", np.packbits(cur)); o.append((n, *bbox(cur)))
    np.save(WORK / f"prebox_{name}.npy", np.array(o)); e = np.array([np.abs(np.array(q[1:]) - M.expect(q[0] / FPS)[0]) for q in o]); print(name, len(c), "pictures; |box - table|: median", np.median(e, 0), "max", e.max(0), flush=True)
def pre(n): return np.unpackbits(np.load(PRE / f"{n:04d}.npy"))[:H * W // 4].reshape(H // 2, W // 2)


if __name__ == "__main__":
    a = sys.argv[1:]; make_half(int(a[1]), int(a[2])) if a[0] == "half" else make_chain(a[1])
