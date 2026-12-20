"""Second SAM pass for the head parts ('hair', 'snorkel mask') on source frames where the first pass found nothing:
same chunked text-VG sessions but with a lowered detector / prompt threshold; a candidate object is accepted only on frames that were empty,
only if its centroid lies in the top 30 % of the skin bbox (head) and its area is plausible.  Resumable (gap_chunk{ci}_{part}.done).
usage: sam_parts_gap.py [chunk_len=10] [first] [last]   (must use the same chunk_len as sam_parts.py)"""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
from sam_parts import chunks, chunk_box, install_cache, run_part, O, W, c0, c1
from scipy import ndimage as ndi
GAP = [("hair", "hair", 0.2, 0.2, (700, 14000)), ("mask", "snorkel mask", 0.1, 0.1, (1200, 14000))]

def empty(name, i):
    z = np.load(O / f"{name}_{i:03d}.npz"); return z["m"].size == 0 or not z["m"].any()

if __name__ == "__main__":
    pred = load_predictor(); CACHE_ = install_cache(pred); stats = {}
    for ci in range(c0, c1 + 1):
        a, b = chunks[ci]; n = b - a; todo = []
        for name, txt, thr, det, ar in GAP:
            if (O / f"gap_chunk{ci}_{name}.done").exists(): continue
            ge = [k for k in range(n) if empty(name, a + k)]
            if ge: todo.append((name, txt, thr, det, ar, ge))
            else: (O / f"gap_chunk{ci}_{name}.done").write_text("none")
        if not todo: continue
        x0, y0, x1, y1 = chunk_box(a, b); d = W / "sam_tmp_PG"
        if d.exists(): shutil.rmtree(d)
        d.mkdir()
        for k in range(n):
            im = cv2.imread(str(W / f"frames_D/{a+k:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
            cv2.imwrite(str(d / f"{k:05d}.jpg"), np.clip(im / 257. + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"[gap] chunk {ci} frames {a}-{b-1}", flush=True)
        for name, txt, thr, det, (amin, amax), ge in todo:
            pred.model.score_threshold_detection = det; t0 = time.time()
            # prompt on a frame where the part WAS found if possible (better chance of consistent detection), else middle
            out, pf = run_part(pred, d, n, txt, thr, 3); got = 0
            for k in ge:
                zs = np.load(O / f"skin_{a+k:03d}.npz"); sk = np.squeeze(zs["m"]).astype(bool)
                sk = sk.any(0) if sk.ndim == 3 else sk
                if not sk.any(): continue
                ys = np.nonzero(sk.any(1))[0]; ytop, yh = ys.min(), ys.max() - ys.min()
                best = None
                for o, (m, p) in out.get(k, {}).items():
                    ar_ = int(m.sum())
                    if not (amin <= ar_ <= amax): continue
                    cy = ndi.center_of_mass(m)[0]
                    if cy > ytop + 0.30 * yh: continue
                    if best is None or ar_ > best[1]: best = (o, ar_, m, p)
                if best is None: continue
                o, ar_, m, p = best; got += 1
                np.savez_compressed(O / f"{name}_{a+k:03d}.npz", m=m[None].astype(np.uint8), p=np.array([p if p is not None else -1], np.float32),
                                    ids=np.array([o], np.int32), box=np.array([x0, y0, x1, y1], np.int32), pf=pf, gap=1)
            (O / f"gap_chunk{ci}_{name}.done").write_text(f"{got}/{len(ge)}")
            print(f"[gap] chunk {ci} '{txt}': {len(ge)} empty frames, recovered {got}, {time.time()-t0:.0f}s", flush=True)
        CACHE_.clear(); gc.collect()
    print("[gap] done", flush=True)
