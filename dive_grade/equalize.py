"""Frames that sit exactly on a source frame are 'special' (RIFE returns them untouched, ~12 % more high-frequency energy than the synthesised
frames around them).  Match their fine-texture energy (Laplacian variance of luma) to that of the neighbouring synthesised frames with a minimal
blend toward a 0.9 px Gaussian, so every output frame has the same sharpness / noise texture."""
import sys, os, json, numpy as np, cv2
from pathlib import Path
W = Path("/home/user/base_app/work"); DST = os.environ.get("RIFE_DST", "frames_I"); meta = json.load(open(W / os.environ.get("RIFE_META", "interp_meta.json"))); real = [m[0] for m in meta if m[4]]
def ld(j): return cv2.imread(str(W / f"{DST}/{j:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
def lap(x): return float(cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
done = []
for j in real:
    nb = [k for k in list(range(j - 4, j)) + list(range(j + 1, j + 5)) if 0 <= k < 400 and k not in real]
    if not nb: continue
    tgt = float(np.median([lap(ld(k)) for k in nb])); x = ld(j); l0 = lap(x)
    if l0 <= tgt * 1.01: done.append((j, l0 / tgt, 0.0)); continue
    lo, hi = 0.0, 1.0; g = cv2.GaussianBlur(x, (0, 0), 0.9)
    for _ in range(14):
        b = 0.5 * (lo + hi); l = lap((1 - b) * x + b * g)
        if l > tgt: lo = b
        else: hi = b
    b = 0.5 * (lo + hi); y = (1 - b) * x + b * g
    cv2.imwrite(str(W / f"{DST}/{j:04d}.png"), np.clip(y * 65535 + .5, 0, 65535).astype(np.uint16)); done.append((j, l0 / tgt, b))
print("[eq] frames on a source frame:", len(done), "; sharpness ratio before (min/mean/max): %.3f/%.3f/%.3f" % (min(d[1] for d in done), np.mean([d[1] for d in done]), max(d[1] for d in done)), "; mean blend %.2f" % np.mean([d[2] for d in done]))
