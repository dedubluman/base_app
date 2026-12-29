"""raw A/B (denoised, full frame) -> registered to the 1060x928 references. work/pair_A.npz: raw (float rgb at ref size), ref, M (source px -> ref px, 2x3)"""
from shell.base import *
def reg(a):
    ref = cv2.imread(str(REF_FILES[a]))[..., ::-1].astype(np.float32) / 255; raw = f16(np.load(WORK / f"full_{a}.npy")); h, w = ref.shape[:2]; s = np.array([w / W, h / H])
    sm = cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA); cl = cv2.createCLAHE(4, (8, 8)); g = lambda x, k: cl.apply((np.clip(luma(x), 0, 1) ** k * 255).astype(np.uint8))
    A, B = g(sm, .5), g(ref, .8); sf = cv2.SIFT_create(8000, contrastThreshold=.02); ka, da = sf.detectAndCompute(A, None); kb, db = sf.detectAndCompute(B, None)
    m = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < .75 * q.distance]; P = np.float32([ka[p.queryIdx].pt for p in m]); Q = np.float32([kb[p.trainIdx].pt for p in m])
    M, inl = cv2.estimateAffine2D(P, Q, ransacReprojThreshold=1.5, maxIters=5000, confidence=.999); r = np.hypot(*(P @ M[:, :2].T + M[:, 2] - Q)[inl[:, 0] > 0].T)
    print(a, "matches", len(m), "inliers", round(float(inl.mean()), 3), "M", np.round(M, 4).tolist(), "median err px", round(float(np.median(r)), 2))
    # source px (centre convention) -> ref px
    T = M @ np.array([[s[0], 0, .5 * s[0] - .5], [0, s[1], .5 * s[1] - .5], [0, 0, 1]]); lp = cv2.GaussianBlur(raw, (0, 0), .45 / s[0] * .9); x = cv2.warpAffine(lp, T, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    d = cv2.DISOpticalFlow_create(1).calc(g(ref, .8), g(x, .5), None); q = blur(d, 12); print("   residual flow px: median", np.round(np.median(np.abs(d), (0, 1)), 2), "p95", np.round(np.percentile(np.abs(q), 95, (0, 1)), 2))
    # white border of the reference file
    e = [ref[:, -k].min(1).mean().round(2) for k in (1, 2, 3, 4, 5)]; f = [ref[-k].min(1).mean().round(2) for k in (1, 2, 3, 4)]; print("   right cols", e, "bottom rows", f)
    np.savez(WORK / f"pair_{a}.npz", raw=x, ref=ref, M=T)
    L = cv2.cvtColor(blur(x, 3), cv2.COLOR_RGB2LAB); R = cv2.cvtColor(blur(ref, 3), cv2.COLOR_RGB2LAB)
    for lo in (8, 12, 16, 20, 26): q = np.abs(L[..., 0] - lo) < 1; print("   raw L", lo, "raw", np.round(np.median(L[q], 0), 1), "ref", np.round(np.median(R[q], 0), 1), int(q.sum()))
if __name__ == "__main__":
    for a in "AB": reg(a)
