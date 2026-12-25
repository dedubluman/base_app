"""4. near and far eye of every used picture: fitted ellipse, cross-checked with SAM (text "eye" + a point at the expected centre) on the same features.
python -m eel.eyes k n [--force] | python -m eel.eyes merge | python -m eel.eyes far k n [--force] (SAM masks of the far eye, needed by eel.grade)"""
import sys, time, json
import torch
from .base import *
from .masks import Clicker, mask, bbox, sig


def sam_eye(S, n, e0):
    """centre of the eye SAM sees at the expected centre, source px (None if it sees none)"""
    x0, y0, s = S.load(n).crop; k = s / 288; g = np.array([(e0[0] + .5 - x0) / k, (e0[1] + .5 - y0) / k]); C = []; Y, X = np.mgrid[0:288, 0:288]; R = e0[2] / k
    def add(lg, w):
        q = lg > 0; k_, l, st, c = cv2.connectedComponentsWithStats(q.astype(np.uint8))
        for j in range(1, k_):
            if .15 < st[j, 4] / (np.pi * R * R * e0[3] / e0[2]) < 4: C.append((np.hypot(*(c[j] + .5 - g)) - 2 * w, c[j] + .5, lg))
    for p, m in zip(S.z["eye|text|p"], S.z["eye|text|m"]): add(m.astype(np.float32), float(p))
    det = min(C, key=lambda c: c[0]) if C else None; near = det if det and np.hypot(*(det[1] - g)) < 1.5 * R else None
    lg, _ = S.click(near[2] if near else None, [tuple((near[1] if near else g) / 288)], []); C.clear(); add(lg, 0); c = min(C, key=lambda c: c[0])[1] if C else near[1] if near else None
    return None if c is None or np.hypot(*(c - g)) > 3 * R else (np.array(c) * k + [x0 - .5, y0 - .5])


def one(S, n):
    x = M.lab(den(n)); e0 = M.expect(n / FPS, bbox(mask(n)))[1]; e, s = M.eye_fit(x, e0); c = sam_eye(S, n, e0); note = "ok"; d = None if c is None else float(np.hypot(*(c - e[:2])))
    if c is not None and (s < 12 or d > 6):
        e1, s1 = M.eye_fit(x, [*c, *e0[2:]]); note = "restarted"
        if s1 > s or s < 12: e, s = e1, s1
        d = float(np.hypot(*(c - e[:2])))
    return dict(n=n, near=np.round(e, 3).tolist(), far=np.round(M.far_eye(x, e), 3).tolist(), score=round(float(s), 2), sam=None if d is None else round(d, 2), note=note)


def main(k, n, force):
    torch.set_num_threads(1); cv2.setNumThreads(1); EYE.mkdir(exist_ok=True); S = Clicker(); t0 = time.time(); todo = [i for i in used()[k::n] if (MASKS / f"{i:04d}.npz").exists() and (force or not (EYE / f"{i:04d}.json").exists())]
    for c, i in enumerate(todo):
        (EYE / f"{i:04d}.json").write_text(json.dumps(one(S, i)))
        if c % 40 == 0: print(f"[eye{k}] {c + 1}/{len(todo)} {(time.time() - t0) / (c + 1):.1f} s/picture", flush=True)
    print(f"[eye{k}] done", flush=True)
# ---------- the far eye, red as well (asked for by the user after the first version). far_eye() finds its place, but its ellipse covers only a quarter to a half of the visible eye before t 11,
# so SAM draws it on every picture from one click there (own features of that picture; clicks on the near eye and between the eyes say what it is not)
FAR = WORK / "far"
def far_one(S, n, r):
    x0, y0, s = S.load(n).crop; k = s / 288; nr, fa = np.array(r["near"]), np.array(r["far"]); g = lambda p: tuple((np.array(p) + .5 - [x0, y0]) / k / 288); return S.click(None, [g(fa[:2])], [g(nr[:2]), g((nr[:2] + fa[:2]) / 2)])[0], (x0, y0, s)
def far_main(k, n_, force):
    torch.set_num_threads(1); S = Clicker(); FAR.mkdir(exist_ok=True); E = load()
    for n in used()[k::n_]:
        if force or not (FAR / f"{n:04d}.npz").exists(): lg, c = far_one(S, n, E[n]); np.savez_compressed(FAR / f"{n:04d}.npz", logits=np.asarray(lg, np.float16), crop=c)
    print(f"[far{k}] done", flush=True)
def far_mask(n, C, L, a, grow=1., gate=(3., 7.)):
    """soft mask of the far eye in output px, edge 2 px wide like that of the near eye. L: raw L, a: eel alpha, both in output px, C: matrix of the camera. SAM's mask, 1 px larger, says where the eye
    is; inside it the picture itself decides: only pixels brighter or darker than the skin around the eye count. So no skin turns red, and the edge stays steady from picture to picture"""
    z = np.load(FAR / f"{n:04d}.npz"); x0, y0, s = z["crop"]; k = 288 / s; G = np.array([[k, 0, (.5 - x0) * k - .5], [0, k, (.5 - y0) * k - .5], [0, 0, 1]]) @ np.vstack([C, [0, 0, 1]]); r = load_one(n); I = np.linalg.inv(np.vstack([C, [0, 0, 1]])); f = (I @ [r["far"][0], r["far"][1], 1])[:2]; R = int(1.5 * r["near"][2] * I[0, 0]) + 12
    X0, Y0 = int(f[0]) - R, int(f[1]) - R; S = np.array([[.5, 0, X0 - .25], [0, .5, Y0 - .25], [0, 0, 1]]); q = (cv2.warpAffine(z["logits"].astype(np.float32), (G @ S)[:2], (4 * R, 4 * R), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=-8) > 0).astype(np.uint8); c, l, st, ce = cv2.connectedComponentsWithStats(q); m = np.zeros_like(L)
    if c < 2: return m
    q = (l == 1 + int(np.argmin([np.abs(np.hypot(*(np.argwhere(l == i) - 2 * R).T)).min() for i in range(1, c)]))).astype(np.uint8); d = cv2.resize((cv2.distanceTransform(1 - q, cv2.DIST_L2, 5) - cv2.distanceTransform(q, cv2.DIST_L2, 5)) / 2, (2 * R, 2 * R), interpolation=cv2.INTER_AREA); o = np.clip(.5 - (d - grow) / 2, 0, 1); w = np.s_[Y0:Y0 + 2 * R, X0:X0 + 2 * R]
    v = ((d > 2.5) & (d < 9) & (a[w] > .97)).astype(np.float32); o = o * M.ss(*gate, np.sqrt(M.blur((L[w] - M.mb(L[w], v, 3.5)) ** 2, 1.2))); m[w] = o; return m
def load_one(n): return json.loads((EYE / f"{n:04d}.json").read_text())
def load(): return {r["n"]: r for r in (json.loads(p.read_text()) for p in sorted(EYE.glob("*.json")))}
def merge():
    E = load(); N = np.array(sorted(E)); s = np.array([E[n]["score"] for n in N]); d = np.array([E[n]["sam"] if E[n]["sam"] is not None else np.nan for n in N]); b = np.array([bbox(mask(n)) for n in N]); q = np.array([E[n]["near"] for n in N])
    r = q[:, :2] - np.stack([b[:, 0], b[:, 1]], 1); m = np.array([np.median(r[np.abs(N - n) <= 6], 0) for n in N]); j = np.hypot(*(r - m).T)
    print(f"{len(N)} eyes: score min {s.min():.1f} median {np.median(s):.1f}; distance to SAM's eye median {np.nanmedian(d):.1f} max {np.nanmax(d):.1f} px, none seen {int(np.isnan(d).sum())}; restarted {[int(n) for n in N if E[n]['note'] != 'ok']}")
    print("lowest scores", [(int(N[i]), round(float(s[i]), 1)) for i in s.argsort()[:6]], "| farthest from SAM", [(int(N[i]), float(d[i])) for i in np.argsort(-np.nan_to_num(d))[:6]], "| largest jump against the box median +-6", [(int(N[i]), round(float(j[i]), 1)) for i in j.argsort()[::-1][:6]])
    print("half length %.1f..%.1f half width %.1f..%.1f lean %.0f..%.0f" % (q[:, 2].min(), q[:, 2].max(), q[:, 3].min(), q[:, 3].max(), q[:, 4].min(), q[:, 4].max()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "far": far_main(int(a[1]), int(a[2]), "--force" in a); sys.exit()
    merge() if a[0] == "merge" else main(int(a[0]), int(a[1]), "--force" in a)
