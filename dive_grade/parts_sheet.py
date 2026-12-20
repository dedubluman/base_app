"""ONE contact sheet of the colour-coded part masks on ~8 frames (flex pose, fastest fin kicks, spread) -> /home/user/base_app/work/parts_sheet.jpg
usage: parts_sheet.py [j,j,...]"""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from parts_build import load_alphas, PART_ORDER, W
COL = {"skin": (110, 220, 110), "hair": (220, 60, 220), "mask": (40, 230, 240), "shorts": (255, 150, 30), "fins": (255, 90, 60), "watch": (60, 60, 255)}   # RGB
plan = json.load(open(W / "plan.json"))
def pick():
    fl = plan.get("flex_frames", [])
    fin = np.zeros(400); prev = None
    for j in range(400):
        a = load_alphas(j)[4]; ys, xs = np.nonzero(a[::4, ::4] > 0.5)
        c = np.array([xs.mean(), ys.mean()]) if len(xs) else None
        if prev is not None and c is not None: fin[j] = np.linalg.norm(c - prev)
        prev = c
    kicks = []
    for j in np.argsort(-fin):
        if all(abs(j - k) > 12 for k in kicks): kicks.append(int(j))
        if len(kicks) == 3: break
    js = [int(fl[len(fl) // 2])] if len(fl) else []
    js += kicks + [10, 100, 230, 330, 390]
    out = []
    for j in js:
        if all(abs(j - k) > 3 for k in out): out.append(int(j))
    return sorted(out[:8])
js = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else pick()
tiles = []; TW = 360
d = [cv2.imread(str(W / f"masks_final2/{j:04d}_d.png"), 0) > 127 for j in js]
ys0 = min(np.nonzero(m.any(1))[0].min() for m in d) - 20; ys1 = max(np.nonzero(m.any(1))[0].max() for m in d) + 20
xs0 = min(np.nonzero(m.any(0))[0].min() for m in d) - 20; xs1 = max(np.nonzero(m.any(0))[0].max() for m in d) + 20
ys0, xs0, ys1, xs1 = max(ys0, 0), max(xs0, 0), min(ys1, 1920), min(xs1, 1080)
for j in js:
    im = cv2.imread(str(W / f"frames_G/{j:04d}.png"))[ys0:ys1, xs0:xs1].astype(np.float32); a = load_alphas(j)[:, ys0:ys1, xs0:xs1]
    ov = im * 0.35
    for ki, k in enumerate(PART_ORDER):
        c = np.array(COL[k][::-1], np.float32); ov += a[ki][..., None] * c * 0.65
    lab = np.argmax(a, 0); edge = cv2.morphologyEx(lab.astype(np.uint8) * (a.sum(0) > 0.5), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    ov[edge] = 255
    t = cv2.resize(np.clip(ov, 0, 255).astype(np.uint8), (TW, int(TW * (ys1 - ys0) / (xs1 - xs0))), interpolation=cv2.INTER_AREA)
    cv2.putText(t, f"frame {j}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(t)
rows = [np.hstack(tiles[i:i + 4]) if len(tiles[i:i + 4]) == 4 else np.hstack(tiles[i:i + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[i:i + 4]))) for i in range(0, len(tiles), 4)]
S = np.vstack(rows)
for n, k in enumerate(PART_ORDER):
    cv2.rectangle(S, (6 + n * 120, S.shape[0] - 24), (22 + n * 120, S.shape[0] - 8), COL[k][::-1], -1); cv2.putText(S, k, (26 + n * 120, S.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(W / "parts_sheet.jpg"), S, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("[sheet]", js, S.shape)
