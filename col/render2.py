"""python col/render2.py stats | sheet OUT.jpg SCALE f... | seq OUT.png f0 n | full OUT.mp4
Decodes the ORIGINAL video once (16-bit), grades in float32 (grade2), quantises once in the x264 encode (no dither)."""
import sys, json, time, os; sys.path.insert(0, "/home/user/base_app")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2
from scipy.ndimage import median_filter, gaussian_filter1d
from shades.io import probe, iter_frames, Encoder
from shades.config import Encode
import col.grade2 as G
SRC = Path("/home/user/base_app/inputs/column.mov"); info = probe(SRC); SJ = Path("col/stats2.json")
def load_al(f, size):
    al = {}
    for n in ["column"] + G.ALL_OBJ:
        for d in ("col/refined", "col/masks2_refined"):
            q = f"{d}/{n}/{f:05d}.png"
            if os.path.exists(q):
                m = cv2.imread(q, 0); al[n] = cv2.resize(m, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255; break
    return al
def prepass():
    rows = []
    for i, fr in enumerate(iter_frames(SRC, info, scale_w=270)):
        h, w = fr.shape[:2]; rows.append(G.compute_stats(fr, load_al(i, (w, h))))
    def sm(v):
        v = np.array([np.nan if x is None else x for x in v], float)
        if np.isnan(v).all(): return None
        idx = np.arange(len(v)); ok = ~np.isnan(v); v = np.interp(idx, idx[ok], v[ok])
        return gaussian_filter1d(median_filter(v, 9, mode="nearest"), 5, mode="nearest").tolist()
    S = {"mo": {n: sm([r["mo"].get(n) for r in rows]) for n in G.ALL_OBJ}, "mb": sm([r["mb"] for r in rows])}
    json.dump(S, open(SJ, "w")); print("stats", len(rows))
def stat(S, i): return {"mo": {n: (v[i] if v else None) for n, v in S["mo"].items()}, "mb": S["mb"][i] if S["mb"] else None}
_S = None
def work(a):
    global _S
    i, fr = a
    if _S is None: _S = json.load(open(SJ))
    h, w = fr.shape[:2]; return G.grade(fr, load_al(i, (w, h)), stats=stat(_S, i))
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "stats": prepass()
    elif mode in ("sheet", "seq"):
        S = json.load(open(SJ)); outp = sys.argv[2]
        if mode == "sheet": sc = float(sys.argv[3]); idx = [int(a) for a in sys.argv[4:]]
        else: f0, n = int(sys.argv[3]), int(sys.argv[4]); sc = float(sys.argv[5]) if len(sys.argv) > 5 else .3; idx = list(range(f0, f0 + n))
        sz = (int(1080 * sc), int(1920 * sc)); top, bot = [], []
        for i, fr in enumerate(iter_frames(SRC, info)):
            if i in idx:
                g = G.grade(fr, load_al(i, (1080, 1920)), stats=stat(S, i)); q = lambda x: (cv2.resize(np.clip(x, 0, 1), sz, interpolation=cv2.INTER_AREA) * 255 + .5).astype(np.uint8)[:, :, ::-1]
                top.append(q(fr)); bot.append(q(g))
            if i >= max(idx): break
        cv2.imwrite(outp, np.vstack([np.hstack(top), np.hstack(bot)]))
    elif mode == "full":
        enc = Encoder(SRC, Path(sys.argv[2]), info, Encode(crf=17)); t0 = time.time()
        with Pool(4) as pool:
            for i, g in enumerate(pool.imap(work, enumerate(iter_frames(SRC, info)), chunksize=1)):
                enc.write(g)
                if i % 20 == 0: print(i, round(time.time() - t0), flush=True)
        enc.close(); print("DONE", i + 1)
