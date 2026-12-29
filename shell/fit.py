"""4. one transform per region, fitted on both pairs together. python -m shell.fit -> work/look.npz + dE report"""
import sys
from shell.base import *
from shell import look as K
from shell.masks import zones, lab, ss
ZN = ("bed", "rock", "bowl", "aper", "rim", "crust"); SH = ZN[2:]
def full_weights(a):
    """region weights of pair a on the reference grid"""
    i = AB[a]; d = np.load(WORK / f"pair_{a}.npz"); h, w = d["ref"].shape[:2]; z = zones(i); T = d["M"].copy(); ox, oy = origin(i); X0, Y0, ww, hh = z["win"]; s = T[0, 0]
    def put(m, o): A = T.copy(); A[:, 2] += A[:, :2] @ np.array(o); return cv2.warpAffine(blur(m, .35 / s), A, (w, h), flags=cv2.INTER_LINEAR)
    S = put(z["shell"], (ox, oy)); R = put(z["rock"], (ox, oy)); Z = {k: put(v * z["a"], (ox + X0, oy + Y0)) for k, v in z["zone"].items()}
    # the stored window is narrower than the frame: rock outside it is unknown -> excluded from bed and rock
    q = np.zeros((h, w), np.float32); x0, x1, y0, y1 = [int(v) for v in ((ox * s) + 3, (ox + CW) * s - 3, oy * s + 3, (oy + CH) * s - 3)]; return d["raw"], d["ref"], S, R, Z
def er(m, k): return cv2.erode((m > .5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)).astype(np.float32) if k else (m > .5).astype(np.float32)
def pairs():
    P = {k: [] for k in ZN}; D = {}
    for a in AB:
        raw, ref, S, R, Z = full_weights(a); h, w = S.shape; ok = np.zeros((h, w), np.float32); ok[3:-4, 3:-4] = 1; bed = (1 - S - R).clip(0, 1)
        l3 = lambda x: lab(blur(x, 3)); l1 = lambda x: lab(blur(x, 1.2)); a3, b3, a1, b1 = l3(raw), l3(ref), l1(raw), l1(ref)
        P["bed"].append((a3, b3, er(bed, 8) * ok)); P["rock"].append((a3, b3, er(R, 7) * ok)); 
        for k, e in (("bowl", 2), ("aper", 1), ("rim", 0), ("crust", 2)): P[k].append((a1, b1, er(Z[k], e) * er(S, 2) * ok))
        D[a] = dict(raw=raw, ref=ref, S=S, R=R, Z=Z, bed=bed, ok=ok)
    return P, D
if __name__ == "__main__":
    from shell import grade as GR, cam as CM, score as SC; from shell.frames import warped
    P, D = pairs(); m = {k: GR.fit(P[k], GR.SPEC[k], bias=dict(bed=2.5).get(k, 1.)) for k in ZN}; [m.__setitem__(k, GR.spread(P[k], m[k], GR.SPEC[k], v)) for k, v in dict(crust=.6, rim=.4, aper=.3).items()]; np.savez(WORK / "cam.npz", M=CM.build()[0]) if not (WORK / "cam.npz").exists() else None
    MC = np.load(WORK / "cam.npz")["M"]; X = {a: warped(AB[a], MC[AB[a]]) for a in AB}; g = dict(bed=[1., 1., 1.], rock=[1., 1., 1.], shell=[1., 1., 1.], haze=.05)
    for it in range(7):
        im = {a: GR.render(X[a][0], X[a][1], m, g, np.hypot(*MC[AB[a]][:, 0]), X[a][2]) for a in AB}; r = SC.compare(im, True, it in (0, 6))
        if it < 6:
            for n in ("bed", "rock", "shell"): g[n] = [float(np.clip(v * (np.prod([r[a]["band_" + n][k] for a in AB]) ** -.5) ** 1.3, .8, 2.)) for k, v in enumerate(g[n])]
    print({k: np.round(v, 2).tolist() for k, v in g.items()}); GR.save(m, g)
    if 'sheet' in sys.argv:
        T = []
        for a in AB:
            Mc = MC[AB[a]].copy(); Mc[:, 2] += Mc[:, :2] @ [.5, .5] - .5; Q = (np.r_[np.load(WORK / f'pair_{a}.npz')['M'], [[0, 0, 1]]] @ np.r_[Mc, [[0, 0, 1]]])[:2]; rf = cv2.warpAffine(D[a]['ref'], Q, (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0)).clip(0, 1); T += [im[a], rf]
        f = lambda v: cv2.resize(v, (450, 800), interpolation=cv2.INTER_AREA); z = lambda v: v[600:1380, 150:930]; g2 = lambda v: cv2.resize(z(v), (450, 450), interpolation=cv2.INTER_AREA); cv2.imwrite(str(WORK / 'sheet2.jpg'), (np.vstack([np.hstack([f(v) for v in T]), np.hstack([g2(v) for v in T])])[..., ::-1] * 255), [1, 90])
