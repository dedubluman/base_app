"""python col/tune.py [key=pyliteral ...]  : grade 4 test frames (t=0.3,5,10,14.5 s) at full-res and print metrics vs targets."""
import sys, ast, copy, os, time; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2
from shades.io import probe, iter_frames
from pathlib import Path
import col.grade2 as G, col.metrics as M
FR = [9, 150, 299, 435]; SRC = Path("inputs/column.mov"); cache = "/tmp/claude-0/s/984077962206/scratchpad/tune_frames.npy"
if os.path.exists(cache): fr = np.load(cache)
else:
    info = probe(SRC); d = {}
    for i, f in enumerate(iter_frames(SRC, info)):
        if i in FR: d[i] = f
        if i >= max(FR): break
    fr = np.stack([d[i] for i in FR]); np.save(cache, fr)
p = copy.deepcopy(G.PARAMS)
for a in sys.argv[1:]:
    k, v = a.split("=", 1); v = ast.literal_eval(v)
    if "." in k: a1, a2 = k.split("."); p[a1][a2] = v
    else: p[k] = v
def loadal(i):
    al = {}
    for n in ["column"] + G.ALL_OBJ:
        for d in ("col/refined", "col/masks2_refined"):
            q = f"{d}/{n}/{i:05d}.png"
            if os.path.exists(q): al[n] = cv2.imread(q, 0).astype(np.float32) / 255; break
    return al
rows = []; outs = []
for i, f in zip(FR, fr):
    al = loadal(i); t0 = time.time(); g = G.grade(f, al, p); outs.append(g)
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)[:, :, ::-1]
    r, ratio = M.frame_metrics(i, to8(f), to8(g), True); rows.append(r)
S = M.summarise({"frames": rows}); np.save("/tmp/claude-0/s/984077962206/scratchpad/tune_out.npy", np.stack(outs).astype(np.float16))
f1 = lambda d: " ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}=-" for k, v in d.items())
print("WATER  (R_med 22-30, ge16>=90, hue~178, V~130, lap<=2):", f1(S["water"]))
print("LOWF   (80-100):", round(S["lowfreq_range"], 1))
print("CAP    (L~85 a-3 b32 clip<3 lap<=2.5):", f1(S["capital"]))
print("SHAFT  (L26-30 a-20..-23 b8..12 nb<1):", f1(S["shaft"]))
print("BASE   (L38-40 a-28 b4):", f1(S["base"]))
print("FRAG   (L40 p10 35 p90 48 a-4 b16):", f1(S["frag"]))
print("AMPH   (L14-21 a-4..0 b10-12):", f1(S["amph"]))
print("HALO   (|diff|<=3 luma & chroma):", f1(S["halo"])); print("AURA   (band within +-5% of far):", f1(S["aura"]))
for n in G.FAR: 
    if S.get(n, {}).get("L") is not None: print(n, f1(S[n]))
