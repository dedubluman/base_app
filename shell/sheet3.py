"""contact sheet 3: the masks with the worst QA scores, raw (gamma) with outlines + graded crop"""
import json; from shell.base import *; from shell.masks import zones
q = {int(k): v for k, v in json.loads((WORK / "qa.json").read_text()).items()}; s = sorted(q, key=lambda i: min(q[i]["iou"]) + .5 * min(q[i]["biou"]) - .5 * q[i]["darea"] - 2e-3 * q[i]["spill"] / max(q[i]["w"] / 200, 1)); pick = []
for i in s:
    if all(abs(i - j) > 2 for j in pick): pick.append(i)
    if len(pick) == 10: break
M = np.load(WORK / "cam.npz")["M"]; T = []; col = dict(shell=(255, 0, 255), bowl=(255, 160, 0), aper=(0, 255, 255))
for i in pick:
    x = den(i); z = zones(i, x); X0, Y0, w, h = z["win"]; v = (np.clip(x[Y0:Y0 + h, X0:X0 + w], 0, 1) ** .55 * 255).astype(np.uint8); c = cv2.resize(v, (380, 380), interpolation=cv2.INTER_AREA)
    for n in ("bowl", "aper"): cv2.drawContours(c, cv2.findContours((cv2.resize(z["zone"][n] * z["a"], (380, 380)) > .5).astype(np.uint8), 0, 1)[0], -1, col[n], 1)
    cv2.drawContours(c, cv2.findContours((cv2.resize(z["a"], (380, 380)) > .5).astype(np.uint8), 0, 1)[0], -1, col["shell"], 1); cv2.putText(c, str(i), (6, 22), 0, .7, (255, 255, 255), 2); g = np.load(WORK / f"grd/{i:04d}.npy"); S = np.load(WORK / f"grdw/{i:04d}.npy")[..., 1] > 127; ys, xs = np.nonzero(S); r = int(.65 * max(np.ptp(ys), np.ptp(xs))); cy, cx = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2); T.append(np.vstack([c, cv2.resize((g[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r] >> 8).astype(np.uint8), (380, 380), interpolation=cv2.INTER_CUBIC)]))
print(pick); cv2.imwrite(str(WORK / "sheet3.jpg"), np.vstack([np.hstack(T[:5]), np.hstack(T[5:])])[..., ::-1], [1, 88])
