"""contact sheet 4: 12 frames of the finished video (full frame + shell close-up)"""
from shell.accept import *
if __name__ == "__main__":
    J = [6, 21, 38, 47, 66, 84, 162, 240, 266, 330, 393, 436]; u = tm()[0]; T = []
    for j in J:
        x = dec(j, 1)[0]; S = wt(u[j])[..., 1] > .5; ys, xs = np.nonzero(S); r = int(.62 * max(np.ptp(ys), np.ptp(xs))); cy, cx = min(int((ys.min() + ys.max()) / 2), OH - r), int((xs.min() + xs.max()) / 2); c = x[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r]; f = cv2.resize(x, (320, 569), interpolation=cv2.INTER_AREA); cv2.putText(f, f"{j / 30:.1f}s", (6, 20), 0, .55, (255, 255, 255), 1); T.append(np.vstack([f, cv2.resize(c, (320, 320), interpolation=cv2.INTER_AREA if r > 160 else cv2.INTER_CUBIC)]))
    cv2.imwrite(str(WORK / "sheet4.jpg"), np.vstack([np.hstack(T[:6]), np.hstack(T[6:])])[..., ::-1], [1, 92])
