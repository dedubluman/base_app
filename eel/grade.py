"""6. matte at output size + render() of every used picture -> work/graded/NNNN.png (16 bit), NNNN_a.png (alpha, 16 bit), NNNN_e.png (eyes)
python -m eel.grade k n [--frames a,b] [--force]"""
import sys, time, argparse
from .base import *
from .masks import one_blob, mask
from .eyes import load as eyes
from .cam import cam
from .look import looks


def matte(n, src, C, r=4, eps=3e-4):
    """SAM mask straight to output px (cubic, on the logits, so the contour stays exact), guided filter on luma within 6 px of its edge. On flat rock that filter spreads the edge
    over about 15 px, which render() turns into a bright rim, so the transition is brought back to the width of the real edge in the footage (about 4 px)"""
    z = np.load(MASKS / f"{n:04d}.npz"); T = np.vstack([C, [0, 0, 1]])
    if str(z["how"]) == "flow": q, G = M.blur(mask(n), 1.) - .5, np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]])
    else: x0, y0, s = z["crop"]; k = 288 / s; q = np.clip(z["logits"].astype(np.float32), -8, 8); b = one_blob(q > 0); q = np.where(b > 0, np.maximum(q, .05), np.minimum(q, -.05)); G = np.array([[k, 0, (.5 - x0) * k - .5], [0, k, (.5 - y0) * k - .5], [0, 0, 1]])
    S = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]]); m = one_blob(cv2.warpAffine(q.astype(np.float32), (G @ T @ S)[:2], (2 * OW, 2 * OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=-8) > 0); a = M.blur(cv2.resize(m.astype(np.float32), (OW, OH), interpolation=cv2.INTER_AREA), .8)
    y = luma(cv2.warpAffine(src, C, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)).astype(np.float32); m = (a > .5).astype(np.uint8); band = (cv2.dilate(m, M.ELL(6)) > 0) & (cv2.erode(m, M.ELL(6)) == 0)
    g = M.blur((guided_filter(y, a, r, eps) > .5).astype(np.float32), 1.3); return np.where(band, np.clip(g, 0, 1), m).astype(np.float32)


def picture(n, C, E, B, G, dst=GRD, k=0):
    src = den(n); o, a, e = M.render(src, matte(n, src, C[n]), E[n]["near"], E[n]["far"], C[n], n / FPS, B, G)
    cv2.imwrite(str(dst / f"{n:04d}_a.png"), np.rint(np.clip(a, 0, 1) * 65535).astype(np.uint16)); cv2.imwrite(str(dst / f"{n:04d}_e.png"), np.rint(e * 255).astype(np.uint8)); save16(dst / f"tmp{k}.png", o); (dst / f"tmp{k}.png").rename(dst / f"{n:04d}.png"); return o, a, e


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--force", action="store_true"); a = ap.parse_args(); cv2.setNumThreads(1); GRD.mkdir(exist_ok=True)
    B, G = looks(); C, E = cam(), eyes(); todo = [i for i in ([int(v) for v in a.frames.split(",")] if a.frames else used())[a.k::a.n] if a.force or not (GRD / f"{i:04d}.png").exists()]; t0 = time.time()
    for c, i in enumerate(todo):
        picture(i, C, E, B, G, k=a.k)
        if c == 1 or c % 25 == 0: d = (time.time() - t0) / (c + 1); print(f"[grade{a.k}] {c + 1}/{len(todo)} f{i} {d:.1f} s/picture ETA {d * (len(todo) - c - 1) / 60:.0f} min", flush=True)
    print(f"[grade{a.k}] done", flush=True)
