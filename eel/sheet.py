"""Contact sheets. python -m eel.sheet test <out.jpg> [frames]   raw with 1 px outline above, graded below | final <out.jpg>   12 frames of the MP4"""
import sys
from .base import *


def tile(im, box, C=None, w=400, h=500, flags=cv2.INTER_CUBIC):
    """box in px of im, fitted into w x h"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2; s = min(w / (box[2] - box[0]), h / (box[3] - box[1])) / 1.22; T = np.array([[s, 0, w / 2 - s * cx], [0, s, h / 2 - s * cy]]); return cv2.warpAffine(im, T, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
def put(im, s, y=22): cv2.putText(im, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(im, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA); return im


def test_sheet(dst, N, cols=6):
    from .cam import cam
    C = cam(); up, dn = [], []
    for n in N:
        g = load16(GRD / f"{n:04d}.png"); a = cv2.imread(str(GRD / f"{n:04d}_a.png"), -1).astype(np.float32) / 65535; r = cv2.warpAffine(den(n), C[n], (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP); ys, xs = np.nonzero(a > .5); b = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        t = np.clip((tile(r, b) - .08) / .42, 0, 1); t = np.ascontiguousarray((t * 255).astype(np.uint8)); q = (tile(a, b) > .5).astype(np.uint8); cv2.drawContours(t, cv2.findContours(q, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 40, 200), 1); up.append(put(t, f"f{n} t{n / FPS:.1f}")); dn.append(np.ascontiguousarray((np.clip(tile(g, b), 0, 1) * 255).astype(np.uint8)))
    R = [np.hstack(s[i:i + cols]) for i in range(0, len(N), cols) for s in (up, dn)]; cv2.imwrite(dst, np.vstack(R)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])


def final_sheet(dst, J=(0, 30, 62, 95, 130, 180, 235, 290, 345, 420, 500, 590)):
    c = cv2.VideoCapture(str(REPO / "output/moray_graded_9x16.mp4")); T = []; j = 0
    while True:
        ok, f = c.read()
        if not ok: break
        if j in J: T.append(put(np.ascontiguousarray(cv2.resize(f, (405, 720), interpolation=cv2.INTER_AREA)), f"{j} {j / 30:.1f}s"))
        j += 1
    cv2.imwrite(dst, np.vstack([np.hstack(T[:6]), np.hstack(T[6:])]), [cv2.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "test":
        from .prep import test_pictures; test_sheet(a[1], [int(v) for v in a[2].split(",")] if len(a) > 2 else test_pictures())
    else: final_sheet(a[1])
