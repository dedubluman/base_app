"""python col/render.py stats | test OUT.jpg SCALE f... | full OUT.mp4
Decodes the ORIGINAL video (not the JPEG frames), grades with SAM masks + temporally smoothed object statistics."""
import sys, json, time; sys.path.insert(0, "/home/user/base_app")
from pathlib import Path
import numpy as np, cv2
from scipy.ndimage import median_filter, gaussian_filter1d
from shades.io import probe, iter_frames, Encoder
from shades.config import Encode
from col.grade import grade, compute_stats
from col.common import load_alphas
SRC = Path("/home/user/base_app/inputs/column.mov"); info = probe(SRC); SJ = Path("col/stats.json")
def prepass():
    rows = []
    for i, fr in enumerate(iter_frames(SRC, info, scale_w=270)):
        h, w = fr.shape[:2]; rows.append(compute_stats(fr, load_alphas(i, (w, h))))
    n = len(rows); k = len(rows[0]["mo"])
    def sm(v):
        v = np.array([np.nan if x is None else x for x in v], float)
        if np.isnan(v).all(): return [None] * len(v)
        idx = np.arange(len(v)); ok = ~np.isnan(v); v = np.interp(idx, idx[ok], v[ok])
        return gaussian_filter1d(median_filter(v, 9, mode="nearest"), 5, mode="nearest").tolist()
    mo = [sm([r["mo"][j] for r in rows]) for j in range(k)]; mb = sm([r["mb"] for r in rows])
    json.dump({"mo": mo, "mb": mb, "raw_mo": [[r["mo"][j] for r in rows] for j in range(k)], "raw_mb": [r["mb"] for r in rows]}, open(SJ, "w"))
    print("stats", n)
def stat(S, i): return {"mo": [m[i] if m else None for m in S["mo"]], "mb": S["mb"][i]}
if sys.argv[1] == "stats": prepass()
elif sys.argv[1] == "test":
    S = json.load(open(SJ)); outp, sc, idx = sys.argv[2], float(sys.argv[3]), [int(a) for a in sys.argv[4:]]
    ref = cv2.imread("/root/.claude/uploads/3082a556-c737-5329-9031-99a12c29985e/25fcf70b-image.jpg")
    sz = (int(1080*sc), int(1920*sc)); tiles = [cv2.resize(ref, sz)]; src = []
    for i, fr in enumerate(iter_frames(SRC, info)):
        if i in idx:
            f = cv2.resize(fr, sz, interpolation=cv2.INTER_AREA); g = grade(f, load_alphas(i, sz), stats=stat(S, i))
            tiles.append((g*255+.5).astype(np.uint8)[:, :, ::-1]); src.append((f*255+.5).astype(np.uint8)[:, :, ::-1])
        if i >= max(idx): break
    cv2.imwrite(outp, np.vstack([np.hstack(tiles), np.hstack([tiles[0]*0] + src)]) if "--src" in sys.argv else np.hstack(tiles))
elif sys.argv[1] == "full":
    S = json.load(open(SJ)); enc = Encoder(SRC, Path(sys.argv[2]), info, Encode(crf=17)); t0 = time.time()
    for i, fr in enumerate(iter_frames(SRC, info)):
        g = grade(fr, load_alphas(i, (info.width, info.height)), stats=stat(S, i)); enc.write(g)
        if i % 20 == 0: print(i, round(time.time()-t0), flush=True)
    enc.close(); print("DONE", i+1)
