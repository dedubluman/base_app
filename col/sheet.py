"""python col/sheet.py OUT.jpg : 100% crops, rows = capital, foot+base, amphora group, fragment, bowl, block, far fragment ; cols = original | reference | new (tune frame 150)."""
import sys, numpy as np, cv2
S = "/tmp/claude-0/s/984077962206/scratchpad/"; fr = np.load(S + "tune_frames.npy")[1]; out = np.load(S + "tune_out.npy").astype(np.float32)[1]
q = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)[:, :, ::-1]; o, n = q(fr), q(out)
ref = cv2.imread("/root/.claude/uploads/3082a556-c737-5329-9031-99a12c29985e/25fcf70b-image.jpg")
C = 240
def crop(im, cx, cy):
    x0, y0 = int(cx - C // 2), int(cy - C // 2); x0 = min(max(0, x0), im.shape[1] - C); y0 = min(max(0, y0), im.shape[0] - C); return im[y0:y0 + C, x0:x0 + C]
rows = [("capital", (545, 760), (381, 455)), ("foot/base", (590, 1230), (400, 1000)), ("amphora", (850, 1700), (620, 1200)), ("fragment", (910, 770), (645, 540)),
        ("bowl", (605, 1515), (427, 1040)), ("far frag", (985, 210), (265, 220))]
img = np.vstack([np.hstack([crop(o, *a), crop(ref, *b), crop(n, *a)]) for _, a, b in rows])
for i, (nm, _, _) in enumerate(rows): cv2.putText(img, nm, (4, i * C + 16), 0, .5, (255, 255, 255), 1)
cv2.imwrite(sys.argv[1], img)
