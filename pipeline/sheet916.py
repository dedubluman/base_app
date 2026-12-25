"""Contact sheets.   python -m pipeline.sheet916 --mask 15,91,.. out.jpg     brightened source, 1 px outline of the final alpha, stick and gear borders
                     python -m pipeline.sheet916 --look 15,91,.. out.jpg     A, B, C beside the graded photos seen through the same crop, then the others
                     python -m pipeline.sheet916 --final 12 out.jpg          frames of the finished mp4"""
import argparse, json, subprocess
import numpy as np, cv2
from .common import *
from . import plan as PL, tested as TS, alpha916 as AL
OW, OH = AL.OW, AL.OH; MP4 = REPO / "output" / "dive_graded_9x16.mp4"
u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); fit = lambda a, h: cv2.resize(a, (int(round(a.shape[1] * h / a.shape[0])), h), interpolation=cv2.INTER_AREA if a.shape[0] > h else cv2.INTER_CUBIC)
def tag(a, s): a = a.copy(); cv2.putText(a, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3); cv2.putText(a, s, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1); return a


def ref_crop(rk):
    """the graded photo seen through the output camera of its anchor frame"""
    X, Y = AL.src_xy(AL.cam(ANCHORS[rk])); y = np.load(WORK / f"pair_{rk}.npz")["y"]; return np.clip(cv2.remap(y, ((X + .5) * TS.W / PL.FW - .5).astype(np.float32), ((Y + .5) * TS.H / PL.FH - .5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)


def mask_tile(i, win, wh):
    """window (x0, y0, x1, y1) of the output frame, brightened; magenta = alpha edge, yellow = gear/skin border inside him"""
    _, rgb, _ = AL.picture(i); a = cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0).astype(np.float32) / 255; g = cv2.imread(str(AL.OUT / f"{i:04d}_g.png"), 0); g = np.zeros((OH, OW), np.float32) if g is None else g.astype(np.float32) / 255; x0, y0, x1, y1 = win; q = (slice(y0, y1), slice(x0, x1))
    f = lambda v: cv2.resize(v[q], wh, interpolation=cv2.INTER_AREA if wh[0] < x1 - x0 else cv2.INTER_CUBIC); im = u8(np.clip(f(rgb), 0, 1) ** .55); b = (f(a) > .5).astype(np.uint8); e = b - cv2.erode(b, np.ones((3, 3), np.uint8)); c = ((f(g) > .5) & (b > 0)).astype(np.uint8); ec = (cv2.morphologyEx(c, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0) & (cv2.erode(b, np.ones((5, 5), np.uint8)) > 0); im[ec] = (255, 220, 0); im[e > 0] = (255, 0, 200); return tag(im, f"f{i} t{i / PL.FPS:.2f}")


def mask(frames, out, zoom, W=1950):
    """whole frames at 243x432, then 486x648 windows at 324x432, packed into rows"""
    T = [mask_tile(i, (0, 0, OW, OH), (243, 432)) for i in frames] + [mask_tile(int(i), (int(x), int(y), int(x) + 486, int(y) + 648), (324, 432)) for i, x, y in zoom]; rows = [[]]
    for t in T:
        if sum(q.shape[1] for q in rows[-1]) + t.shape[1] > W: rows.append([])
        rows[-1].append(t)
    s = np.vstack([np.pad(np.hstack(r), ((0, 0), (0, W - sum(q.shape[1] for q in r)), (0, 0))) for r in rows]); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93]); print(out, s.shape)


def look(frames, out, d, zoom=()):
    g = lambda i: load16(WORK / d / f"{i:04d}.png"); top = []
    for rk, n in ((1, "A"), (2, "B"), (3, "C")): top += [tag(fit(u8(ref_crop(rk)), 580), f"PHOTO {n}"), tag(fit(u8(g(ANCHORS[rk])), 580), f"ours {n}")]
    top = np.hstack(top); h = int(round(top.shape[1] / len(frames) * OH / OW)); low = np.hstack([tag(fit(u8(g(i)), h), f"t{i / PL.FPS:.2f}") for i in frames]); z = [tag(cv2.resize(u8(g(int(i)))[int(y):int(y) + 648, int(x):int(x) + 486], (324, 432), interpolation=cv2.INTER_AREA), f"t{int(i) / PL.FPS:.2f}") for i, x, y in zoom]; rows = [top, low] + [np.hstack(z[k:k + 6]) for k in range(0, len(z), 6)]; W = max(r.shape[1] for r in rows); s = np.vstack([np.pad(a, ((0, 4), (0, W - a.shape[1]), (0, 0))) for a in rows]); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); print(out, s.shape)


def decoded(js):
    """frames of the finished mp4 as RGB uint8"""
    sel = "+".join(f"eq(n\\,{j})" for j in js); b = subprocess.run(["ffmpeg", "-v", "error", "-i", str(MP4), "-vf", f"select={sel},scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout; return np.frombuffer(b, np.uint8).reshape(-1, OH, OW, 3)


def final(n, out):
    N = len(PL.tm()["out"]); js = sorted(set(np.linspace(.015 * N, .985 * N, n).astype(int).tolist())); T = [tag(fit(a, 620), f"{j / 30:.1f}s") for j, a in zip(js, decoded(js))]; s = np.vstack([np.hstack(T[k:k + 6]) for k in range(0, len(T), 6)]); cv2.imwrite(out, s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out, s.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mask"); ap.add_argument("--zoom", default="", help="frame:x:y,.. 1.5x windows"); ap.add_argument("--look"); ap.add_argument("--final", type=int); ap.add_argument("--dir", default="crop"); ap.add_argument("out"); a = ap.parse_args()
    if a.mask: mask([int(v) for v in a.mask.split(",")], a.out, [z.split(":") for z in a.zoom.split(",") if z])
    if a.look: look([int(v) for v in a.look.split(",")], a.out, a.dir, [z.split(":") for z in a.zoom.split(",") if z])
    if a.final: final(a.final, a.out)
