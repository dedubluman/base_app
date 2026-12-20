"""Stage C: SAM 3.1 'person' masks on EVERY output frame (frames_I, 1080x1920) in overlapping chunks, seeded at the chunk
centre and propagated both ways. Resumable. -> work/maskC_raw/{j:04d}.png + meta"""
import sys, json, shutil; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"; O = W / "maskC_raw"; O.mkdir(exist_ok=True)
CH_, OV = 40, 3
n = len(list(W.glob("frames_I/*.png")))
chunks = []; s = 0
while True:
    e = min(n, s + CH_); chunks.append((s, e))
    if e == n: break
    s = e - OV
prog = O / "progress.json"; done = set(json.load(open(prog))["done"]) if prog.exists() else set()
meta = json.load(open(O / "meta.json")) if (O / "meta.json").exists() else {}
pred = load_predictor(); print(f"[C] {n} frames, {len(chunks)} chunks, done {sorted(done)}", flush=True)
best = {int(k): v["edge"] for k, v in meta.items()}     # frame -> distance-to-chunk-edge of the stored mask (prefer central context)
for ci, (cs, ce) in enumerate(chunks):
    if ci in done: continue
    t0 = time.time(); d = W / "sam_tmp_C"
    if d.exists(): shutil.rmtree(d)
    d.mkdir()
    for i in range(cs, ce):
        im = cv2.imread(str(W / f"frames_I/{i:04d}.png"), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(d / f"{i-cs:05d}.jpg"), np.clip(im / 257. + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    mid = (ce - cs) // 2
    out = run_session(pred, d, [{"frame_index": mid, "text": "person"}], direction="both")
    got = 0
    for fi, objs in out.items():
        j = cs + fi
        if not objs: continue
        # the diver = largest object
        oid = max(objs, key=lambda o: objs[o][0].sum()); m, p = objs[oid]
        edge = min(fi, (ce - cs - 1) - fi)
        if m.sum() > 200 and (j not in best or edge > best[j]):
            cv2.imwrite(str(O / f"{j:04d}.png"), m.astype(np.uint8) * 255); best[j] = edge
            meta[str(j)] = {"edge": edge, "area": int(m.sum()), "prob": p, "nobj": len(objs), "chunk": ci}; got += 1
    done.add(ci); json.dump({"done": sorted(done)}, open(prog, "w")); json.dump(meta, open(O / "meta.json", "w"))
    print(f"[C] chunk {ci+1}/{len(chunks)} frames {cs}-{ce-1}: {got} masks, {time.time()-t0:.0f}s", flush=True)
print("[C] done", flush=True)
