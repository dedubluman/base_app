"""Final visual QA images from the encoded mp4 (exactly two images):
   1) work/qa/p4_sbs_192.png : REF_1 | pass 4 | pass 3   (frame j=192, decoded from the mp4s)
   2) work/qa/p4_zoom4x_192.png : 4x nearest-neighbour strip, 6 crops (chest/shoulder, left arm edge, right-hand fingers, fin blade, head/lens, column); top row pass 3, bottom row pass 4
usage: qa_images.py [j] [mp4_new] [png_pass3_frame]"""
import sys, subprocess, cv2, numpy as np
from pathlib import Path
W = Path("/home/user/base_app/work"); Q = W / "qa"; Q.mkdir(exist_ok=True)
j = int(sys.argv[1]) if len(sys.argv) > 1 else 192
mp4 = sys.argv[2] if len(sys.argv) > 2 else "/home/user/base_app/output/dive_graded_vertical.mp4"
p3 = cv2.imread(sys.argv[3] if len(sys.argv) > 3 else str(Q / "p3_192_mp4.png"))
out4 = Q / f"p4_{j}_mp4.png"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", f"select=eq(n\\,{j})", "-frames:v", "1", "-vsync", "0", str(out4)], check=True)
p4 = cv2.imread(str(out4)); ref = cv2.imread(str(W / "ref_masks/ref1__img.png"))
H = 960
def fit(im): return cv2.resize(im, (int(round(im.shape[1] * H / im.shape[0])), H), interpolation=cv2.INTER_AREA)
def lab(im, t):
    im = im.copy(); cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1); cv2.putText(im, t, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA); return im
panel = np.concatenate([lab(fit(ref), "REF_1"), lab(fit(p4), "pass 4 (final mp4)"), lab(fit(p3), "pass 3")], 1)
cv2.imwrite(str(Q / f"p4_sbs_{j}.png"), panel)
crops = [(370, 630), (170, 590), (480, 545), (340, 1150), (376, 500), (900, 830)]; S = 80; Z = 4; g = 0.75
def strip(im): return np.concatenate([cv2.resize((255 * ((im[y:y + S, x:x + S] / 255.) ** g)).astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST) for x, y in crops], 1)
cv2.imwrite(str(Q / f"p4_zoom4x_{j}.png"), np.concatenate([strip(p3), strip(p4)], 0))
print("wrote", Q / f"p4_sbs_{j}.png", panel.shape, Q / f"p4_zoom4x_{j}.png")
