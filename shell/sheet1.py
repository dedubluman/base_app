from shell.base import *; from shell.masks import zones
T = []; col = dict(shell=(255, 0, 255), bowl=(255, 160, 0), aper=(0, 255, 255), rim=(255, 60, 60), rock=(80, 255, 80))
for i in (30, 183, 229, 292, 450):
    x = den(i); z = zones(i, x); X0, Y0, w, h = z["win"]; v = (np.clip(x, 0, 1) ** .55 * 255).astype(np.uint8); k = 640 / w; c = cv2.resize(v[Y0:Y0 + h, X0:X0 + w], (640, 640), interpolation=cv2.INTER_AREA); plain = c.copy()
    for n in ("rim", "bowl", "aper"): q = (cv2.resize(z["zone"][n] * z["a"], (640, 640)) > .5).astype(np.uint8); cv2.drawContours(c, cv2.findContours(q, 0, 1)[0], -1, col[n], 1)
    cv2.drawContours(c, cv2.findContours((cv2.resize(z["a"], (640, 640)) > .5).astype(np.uint8), 0, 1)[0], -1, col["shell"], 1)
    f = cv2.resize(v, (422, 640), interpolation=cv2.INTER_AREA); cv2.drawContours(f, cv2.findContours((cv2.resize(z["rock"], (422, 640)) > .5).astype(np.uint8), 0, 1)[0], -1, col["rock"], 2); T.append(np.vstack([c, plain[::1], cv2.resize(f, (640, 970))[:640]]))
    print(i, {k: round(float((v * z["a"]).sum() / z["a"].sum()), 3) for k, v in z["zone"].items()}, "shell px", int(z["a"].sum()), "rock px", int(z["rock"].sum()))
cv2.imwrite(str(WORK / "sheet1.jpg"), np.hstack(T)[..., ::-1], [1, 88])
