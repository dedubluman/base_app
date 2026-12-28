"""measurements on frames decoded from the final file"""
import json, subprocess, sys
import numpy as np, cv2
from pipeline.common import *
from pipeline import tested as T
from . import assemble as AS, cam as CM, grade as GR
import divemap
W, H = 1080, 1920
def decode(want=None):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(AS.DST), "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"], stdout=subprocess.PIPE); j = 0
    while True:
        b = p.stdout.read(W * H * 6)
        if len(b) < W * H * 6: break
        if want is None or j in want: yield j, np.frombuffer(b, np.uint16).reshape(H, W, 3).astype(np.float32) / 65535
        j += 1
if __name__ == "__main__":
    from skimage.color import deltaE_ciede2000 as dE
    print(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,codec_name,profile,width,height,pix_fmt,color_range,color_space,avg_frame_rate,nb_read_frames,duration", "-of", "compact", str(AS.DST)], capture_output=True, text=True).stdout.strip())
    F, x, sp, fr = divemap.build(15.); C = json.loads((WORK / "cam.json").read_text()); ja, jb = int(np.argmin(np.abs(x - 20.45))), int(np.argmin(np.abs(x - 241))); prev = None; same = 0; S = []; keep = {}
    for j, im in decode():
        sm = cv2.resize(im, (270, 480), interpolation=cv2.INTER_AREA); d = 9 if prev is None else float(np.abs(sm - prev).mean() * 255); same += d < .02; prev = sm
        a = GR.rd("crop", fr[j][1]) is not None; i = fr[j][1]; al = cv2.resize(cv2.imread(str(WORK / "crop" / f"{i:04d}_a.png"), 0), (270, 480), interpolation=cv2.INTER_AREA); w = cv2.dilate((al > 5).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0; S.append(T.lab(sm)[w].mean(0))
        if j in (ja, jb): keep[j] = im
    S = np.array(S); from scipy.ndimage import gaussian_filter1d as G; dv = np.abs(np.diff(S, axis=0)).max(0); r = np.abs(S - G(S, 4, axis=0, mode="nearest")).max(0); print("repeated frames", same, "| water mean Lab: largest frame-to-frame change", dv.round(2), "largest deviation from its smooth course", r.round(2))
    for r, j in (("A", ja), ("B", jb)):
        i = 21 if r == "A" else 241; c = dict(C[str(i)])
        if r == "A": q = C["20"]; c = {k: .55 * q[k] + .45 * c[k] for k in c}
        X, Y = CM.xy(c); ref = GR.unborder(cv2.imread(str(REPO / f"input/ref_{r}.jpg"))[..., ::-1].astype(np.float32) / 255); g = GR.at(ref, X, Y).clip(0, 1); o = keep[j]; e = lambda z: cv2.createCLAHE(3).apply((luma(z) * 255).astype(np.uint8)).astype(np.float32)
        M = np.eye(2, 3, dtype=np.float32); cc, M = cv2.findTransformECC(e(o), e(g), M, cv2.MOTION_AFFINE, (3, 100, 1e-5), None, 9); g = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); k = 1080 / c["w"] * 3840 / 1060
        E = dE(T.lab(cv2.GaussianBlur(o, (0, 0), k)), T.lab(cv2.GaussianBlur(g, (0, 0), k))); a = cv2.imread(str(WORK / "crop" / f"{i:04d}_a.png"), 0) / 255.; ker = np.ones((9, 9), np.uint8); him = cv2.erode((a > .9).astype(np.uint8), ker) > 0; wa = cv2.dilate((a > .02).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0; print(r, "out frame", j, "source", round(float(x[j]), 2), "shift", M.round(3).tolist(), "water dE00", round(float(E[wa].mean()), 2), "diver", round(float(E[him].mean()), 2))
