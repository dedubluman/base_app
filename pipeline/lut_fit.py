"""33^3 3D-LUT lattice regression (polynomial base + smoothness-regularised residual lattice),
LUT application (torch grid_sample, trilinear), and radial vignette V(r)."""
import numpy as np, cv2, torch
import scipy.sparse as sp
import scipy.sparse.linalg as spla

N = 33


# ------------------------------------------------------------------ LUT apply
def apply_lut(img: np.ndarray, lut: np.ndarray, rows: int = 256) -> np.ndarray:
    """img HxWx3 float32 RGB in [0,1]; lut (N,N,N,3) indexed [r,g,b]. Trilinear."""
    H, W = img.shape[:2]
    t = torch.from_numpy(np.ascontiguousarray(lut.transpose(3, 2, 1, 0)))[None].float()  # (1,3,B,G,R) -> D=b,H=g,W=r
    out = np.empty_like(img, dtype=np.float32)
    for y0 in range(0, H, rows):
        blk = np.clip(img[y0:y0 + rows], 0, 1)
        g = torch.from_numpy(blk * 2.0 - 1.0)[None, None]       # (1,1,h,W,3) order (x=r,y=g,z=b)
        o = torch.nn.functional.grid_sample(t, g, mode="bilinear", padding_mode="border", align_corners=True)
        out[y0:y0 + rows] = o[0, :, 0].permute(1, 2, 0).numpy()
    return out


# ------------------------------------------------------------------ lattice regression
def _tri(x):
    """x (n,3) in [0,1] -> sparse (n, N^3) trilinear weight matrix."""
    g = np.clip(x, 0, 1) * (N - 1)
    i0 = np.minimum(np.floor(g).astype(np.int64), N - 2)
    f = g - i0
    rows, cols, vals = [], [], []
    n = len(x)
    ar = np.arange(n)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (f[:, 0] if dr else 1 - f[:, 0]) * (f[:, 1] if dg else 1 - f[:, 1]) * (f[:, 2] if db else 1 - f[:, 2])
                idx = ((i0[:, 0] + dr) * N + (i0[:, 1] + dg)) * N + (i0[:, 2] + db)
                rows.append(ar); cols.append(idx); vals.append(w)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, N ** 3))


def _poly_feats(x, deg=3):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    f = [np.ones_like(r)]
    for d in range(1, deg + 1):
        for i in range(d + 1):
            for j in range(d + 1 - i):
                k = d - i - j
                f.append(r ** i * g ** j * b ** k)
    return np.stack(f, 1)


def _laplacian():
    """Second-difference smoothness operator over the 3D lattice (stacked along 3 axes)."""
    D = sp.diags([1, -2, 1], [0, 1, 2], shape=(N - 2, N)).tocsr()
    I = sp.identity(N, format="csr")
    Lr = sp.kron(sp.kron(D, I), I); Lg = sp.kron(sp.kron(I, D), I); Lb = sp.kron(sp.kron(I, I), D)
    return sp.vstack([Lr, Lg, Lb]).tocsr()


def balance_weights(x, cap=1.0):
    """1/sqrt(local colour density) so the huge water gradient does not dominate."""
    g = np.clip((x * 16).astype(np.int64), 0, 15)
    key = (g[:, 0] * 16 + g[:, 1]) * 16 + g[:, 2]
    cnt = np.bincount(key, minlength=4096).astype(np.float64)
    w = 1.0 / np.sqrt(cnt[key])
    return w / w.mean()


def fit_lut(x, y, w=None, lam_s=3e-2, lam_r=1e-3, deg=3, maxit=400):
    """x,y: (n,3) in [0,1]. Returns lut (N,N,N,3) float32 mapping x -> y."""
    n = len(x)
    w = np.ones(n) if w is None else w
    w = w / w.sum() * n
    P = _poly_feats(x, deg)
    Wd = w[:, None]
    # ridge polynomial base
    A = (P * Wd).T @ P + 1e-4 * np.eye(P.shape[1]) * n
    coef = np.linalg.solve(A, (P * Wd).T @ y)
    base_x = P @ coef
    T = _tri(x)
    L = _laplacian()
    Wm = sp.diags(w)
    # normalise so lam_* are relative to the data term
    H = (T.T @ Wm @ T) / n + lam_s * (L.T @ L) + lam_r * sp.identity(N ** 3)
    H = H.tocsr()
    d = 1.0 / H.diagonal()
    M = spla.LinearOperator(H.shape, matvec=lambda v: d * v)
    res = (y - base_x)
    delta = np.zeros((N ** 3, 3))
    for c in range(3):
        rhs = (T.T @ (w * res[:, c])) / n
        sol, info = spla.cg(H, rhs, M=M, maxiter=maxit, rtol=1e-6)
        delta[:, c] = sol
    # base on lattice nodes
    ax = np.linspace(0, 1, N)
    R, G, B = np.meshgrid(ax, ax, ax, indexing="ij")
    nodes = np.stack([R.ravel(), G.ravel(), B.ravel()], 1)
    lut = (_poly_feats(nodes, deg) @ coef + delta).reshape(N, N, N, 3)
    return np.clip(lut, -0.02, 1.02).astype(np.float32)


# ------------------------------------------------------------------ vignette
def radius_map(h, w):
    """Normalised elliptical radius, 0 at the centre, 1 at the corners."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx - (w - 1) / 2) / (w / 2); v = (yy - (h - 1) / 2) / (h / 2)
    return np.sqrt(u * u + v * v) / np.sqrt(2.0)


class Vignette:
    """Monotone-ish radial gain V(r), V(0)=1, sampled at knots, PCHIP-like linear interpolation."""
    KN = np.linspace(0, 1, 13)

    def __init__(self, vals=None):
        self.vals = np.ones_like(self.KN) if vals is None else np.asarray(vals, np.float64)

    def gain(self, r):
        return np.interp(r, self.KN, self.vals).astype(np.float32)

    def fit_step(self, pred, target, r, valid):
        """Least-squares V per radial bin: argmin sum (V*pred - target)^2 (luma-weighted over channels)."""
        vals = []
        for k in range(len(self.KN)):
            lo = self.KN[max(k - 1, 0)]; hi = self.KN[min(k + 1, len(self.KN) - 1)]
            m = valid & (r >= lo) & (r <= hi)
            p = pred[m]; t = target[m]
            vals.append(float((p * t).sum() / max((p * p).sum(), 1e-9)) if m.sum() > 50 else 1.0)
        v = np.asarray(vals)
        v = v / v[0]
        v = np.minimum.accumulate(np.clip(v, 0.02, 1.0))     # monotone non-increasing, <= 1
        # light smoothing
        v = np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        v[0] = 1.0
        self.vals = v
        return v
