import numpy as np, cv2
# Lab = OpenCV float Lab of display-referred BT.709 RGB in 0-1. Fitted on smoothed pairs, applied per pixel.
lab = lambda rgb: cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
KN = (5, 10, 15, 20, 25, 30)
def feats(A, scene):
    L, a, b = A[..., 0] / 50, A[..., 1] / 20, A[..., 2] / 20; f = [np.ones_like(L), L, a, b]
    if scene: f += [L * a, L * b, a * a, b * b, a * b] + [np.maximum(L - k / 50, 0) for k in KN]
    return np.stack(f, -1)
def fit(pairs, scene, lam=1e-6):              # pairs = [(raw_lab, ref_lab, weight 0..1)] from BOTH references together
    F = np.concatenate([feats(A, scene)[w > .5] for A, B, w in pairs]); T = np.concatenate([B[w > .5] for A, B, w in pairs])
    lo, hi = np.percentile(np.concatenate([A[w > .5] for A, B, w in pairs]), [.2, 99.8], axis=0)
    M = np.linalg.solve(F.T @ F + lam * len(F) * np.eye(F.shape[1]), F.T @ T); return M, lo, hi
def apply(A, model, scene):
    M, lo, hi = model; C = np.clip(A, lo, hi).astype(np.float32); out = feats(C, scene) @ M
    out[..., 0] += (A[..., 0] - C[..., 0]) * 1.0; out[..., 0] = np.clip(out[..., 0], 0, 97); return out.astype(np.float32)
