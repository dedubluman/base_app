"""Motion-compensated temporal denoise over +-2 frames (luma careful, chroma stronger), occlusion-checked. Adapted from pipeline/denoise.py.
python -m shell.denoise [frames,...]   -> work/den/IIII.npy (uint16 crop CW x CH), and work/full_A|B.npy"""
import sys, time
from multiprocessing import Pool
from shell.base import *
TL, TC = .010, .020; WN = {1: 1., 2: .85}; FS = 4
def small(y): 
    s = cv2.resize(cv2.GaussianBlur(y, (0, 0), 1.5), (y.shape[1] // FS, y.shape[0] // FS), interpolation=cv2.INTER_AREA); return np.clip(np.sqrt(np.clip(s, 0, 1)) * 255 + .5, 0, 255).astype(np.uint8)
def ycc(x): y = luma(x).astype(np.float32); return y, np.stack([x[..., 0] - y, x[..., 2] - y], -1)
def rgb_(y, c): r, b = y + c[..., 0], y + c[..., 1]; return np.stack([r, (y - .2126 * r - .0722 * b) / .7152, b], -1)
def denoise(cur, nbs):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); h, w = cur.shape[:2]; y0, c0 = ycc(cur); s0 = small(y0); yb = blur(y0, 1.2); cb = blur(c0, 3.); gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    ay, wy, ac, wc = y0.copy(), np.ones((h, w), np.float32), c0.copy(), np.ones((h, w), np.float32); sh, sw = s0.shape; mx, my = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
    for d, nb in nbs:
        y1, c1 = ycc(nb); s1 = small(y1); f = dis.calc(s0, s1, None); bk = dis.calc(s1, s0, None); r = f + cv2.remap(bk, mx + f[..., 0], my + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(99, 99))
        occ = np.exp(-(np.hypot(r[..., 0], r[..., 1]) / .8) ** 2); occ = cv2.resize(cv2.erode(occ, np.ones((3, 3), np.uint8)), (w, h), interpolation=cv2.INTER_LINEAR); F = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) * FS
        a, b = gx + F[..., 0], gy + F[..., 1]; yw = cv2.remap(y1, a, b, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); cw = cv2.remap(c1, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dy = cv2.dilate(np.abs(blur(yw, 1.2) - yb), np.ones((5, 5), np.uint8)); dc = np.abs(blur(cw, 3.) - cb).max(-1)
        k = WN[d] * occ * np.exp(-(dy / TL) ** 2); ay += k * yw; wy += k; k = occ * np.exp(-(dy / (2.5 * TL)) ** 2 - (dc / TC) ** 2); ac += k[..., None] * cw; wc += k
    y, c = ay / wy, ac / wc[..., None]; g = np.sqrt(np.clip(y, 0, 1)); c = np.stack([guided(g, c[..., k], 6, .012 ** 2) for k in (0, 1)], -1)
    return rgb_(y, c), float((wy - 1).mean() / 3.7)
def chunk(F):
    cv2.setNumThreads(1); F = sorted(F); lo, hi = max(F[0] - 2, 0), min(F[-1] + 2, 494); win = {}; t = time.time(); out = []
    F = set(F)
    for j, x in enumerate(read(lo, hi - lo + 1), lo):
        win[j] = x; win.pop(j - 5, None)
        for i in ([j - 2] if j < hi else [j - 2, j - 1, j]):
            if i not in F: continue
            N = [k for k in (i - 2, i - 1, i + 1, i + 2) if k in win]; x0, y0 = origin(i); c = lambda k: f16(win[k][y0:y0 + CH, x0:x0 + CW]); o, m = denoise(c(i), [(abs(k - i), c(k)) for k in N]); np.save(WORK / f"den/tmp{i}.npy", u16(o)); (WORK / f"den/tmp{i}.npy").rename(WORK / f"den/{i:04d}.npy"); out.append((i, round(m, 2)))
            for a, k in AB.items():
                if k == i and not (WORK / f"full_{a}.npy").exists(): np.save(WORK / f"full_{a}.npy", u16(denoise(f16(win[i]), [(abs(q - i), f16(win[q])) for q in N])[0]))
    print(out, f"{(time.time() - t) / max(len(F), 1):.1f}s each", flush=True)
if __name__ == "__main__":
    (WORK / "den").mkdir(exist_ok=True); U = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else used(); U = [i for i in U if not (WORK / f"den/{i:04d}.npy").exists()]
    C = []
    for i in U:
        if C and i - C[-1][-1] <= 3 and len(C[-1]) < 12: C[-1].append(i)
        else: C.append([i])
    with Pool(4) as P: list(P.imap_unordered(chunk, C))
    print("done")
