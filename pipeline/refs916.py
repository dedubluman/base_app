"""Reference photos: save the 6 uploads as input/ref_{graded,ungraded}_{1,2,3}.jpg (A, B, C), colour profile -> sRGB once, then find A, B, C in the source by normalised
correlation of high-passed luma with the ungraded photos -> work/anchors.json.     python -m pipeline.refs916 graded_A graded_B graded_C ungraded_A ungraded_B ungraded_C"""
import io, json, sys
import numpy as np, cv2
from PIL import Image, ImageCms
from .common import *
N = 424


def load_srgb(p):
    im = Image.open(p); icc = im.info.get("icc_profile"); name = "none"
    if icc:
        pr = ImageCms.ImageCmsProfile(io.BytesIO(icc)); name = ImageCms.getProfileDescription(pr).strip()
        if "srgb" not in name.lower(): im = ImageCms.profileToProfile(im.convert("RGB"), pr, ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
    return im.convert("RGB"), name


hp = lambda g, s: cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), s)
def ncc(a, b, m): a, b = a[m], b[m]; a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


if __name__ == "__main__":
    P = np.load(WORK / "proxy.npy", mmap_mode="r"); A = {}
    for k, (g, u) in enumerate(zip(sys.argv[1:4], sys.argv[4:7]), 1):
        for kind, p, size in (("graded", g, (1060, 928)), ("ungraded", u, (1920, 1680))):
            im, name = load_srgb(p); print(k, kind, im.size, "profile:", name); assert im.size == size, im.size; im.save(REPO / f"input/ref_{kind}_{k}.jpg", quality=100, subsampling=0)
        q = cv2.resize(np.asarray(load_srgb(u)[0]).astype(np.float32), (480, 420), interpolation=cv2.INTER_AREA) @ np.array([.2126, .7152, .0722], np.float32); h = hp(q, 12); s = []
        for i in range(N):
            f = cv2.resize(P[i], (480, 420), interpolation=cv2.INTER_AREA).astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32); s.append(ncc(h, hp(f, 12), np.s_[8:-8, 8:-8]))
        s = np.array(s); o = np.argsort(-s)[:4]; A[k] = int(o[0]); print("  best frames", [(int(i), round(float(s[i]), 4)) for i in o], "t %.3f" % (o[0] * 1001 / 30000))
    (WORK / "anchors.json").write_text(json.dumps(A)); print(A)
