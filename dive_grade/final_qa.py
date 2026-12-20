"""Final QA: side-by-side panel, regional dE on 3 frames, flicker, geometry/mask checks."""
import sys, json, subprocess; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
import calib as C
from calib import *
def panel():
    j = C.jfor(100); ref = cv2.imread(str(W / "ref_masks/ref1__img.png")); h = 928
    g = cv2.imread(str(W / f"frames_G/{j:04d}.png")); u = (np.clip(frame_i(j) * 255 + .5, 0, 255).astype(np.uint8))[..., ::-1]
    g = cv2.resize(g, (int(OW * h / OH), h), interpolation=cv2.INTER_AREA); u = cv2.resize(u, (int(OW * h / OH), h), interpolation=cv2.INTER_AREA)
    pan = np.hstack([ref, g, u]); cv2.imwrite(str(W / "final_panel.jpg"), pan, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("[qa] panel", pan.shape)
def regions(frames=(20, 50, 100)):
    tg = targets(); tr = targets_ref(); rows = {}
    for k in frames:
        j = C.jfor(k); ad, ac = masks(j); g = cv2.imread(str(W / f"frames_G/{j:04d}.png"))[..., ::-1]
        r = measure(np.ascontiguousarray(g), ad, ac, np.load(CACHE / f"L_{j:04d}.npy").astype(np.float32))
        for nm, v in r.items():
            if v is not None and nm in tg: rows.setdefault(nm, []).append(v)
    print("[qa] region means over frames", [C.jfor(k) for k in frames], " (Lab) vs target -> dE76 (per-frame max)")
    res = {}
    for nm, vs in rows.items():
        m = np.mean(vs, 0); res[nm] = {"mean": np.round(m, 1).tolist(), "target": np.round(tg[nm], 1).tolist(), "dE": round(dE(m, tg[nm]), 1), "dE_vs_measured_ref": round(dE(m, tr[nm]), 1), "dE_frames": [round(dE(v, tg[nm]), 1) for v in vs]}
        print(f"   {nm:13s} {res[nm]['mean']} vs art-target {res[nm]['target']}  dE={res[nm]['dE']} | vs measured REF {np.round(tr[nm],1).tolist()} dE={res[nm]['dE_vs_measured_ref']}  per-frame {res[nm]['dE_frames']}")
    return res
def flicker():
    n = len(meta); mg = np.array([cv2.imread(str(W / f"frames_G/{j:04d}.png"), 0).mean() for j in range(0, n)]); ms = np.array([ (frame_i(j) @ np.array([.2126,.7152,.0722],np.float32)).mean() * 255 for j in range(0, n)])
    f = lambda x: float(np.std(np.diff(x)) / x.mean())
    print(f"[qa] frame-to-frame mean-luma variation (std of diff / mean): graded {f(mg):.5f}  vs source {f(ms):.5f}  -> {'OK' if f(mg) <= f(ms) * 1.0 + 1e-9 else 'WORSE'}")
def geometry():
    P = json.load(open(W / "plan.json")); cx, cy = np.array(P["centre"][0]), np.array(P["centre"][1]); CW, CH = P["CW"], P["CH"]
    m = min((cx - CW / 2).min(), (3840 - cx - CW / 2).min(), (cy - CH / 2).min(), (3360 - cy - CH / 2).min())
    print(f"[qa] min distance crop-window to source frame edge over all frames: {m:.1f}px (>0 => no borders ever exposed); crop {CW}x{CH}")
    inside = []; 
    for j in range(len(meta)):
        d = cv2.imread(str(MD / f"{j:04d}_d.png"), 0) > 127; ys, xs = np.nonzero(d); inside.append((xs.min(), ys.min(), OW - 1 - xs.max(), OH - 1 - ys.max()))
    inside = np.array(inside); print(f"[qa] diver (soft mask>0.5, incl. fins) min margin to frame edges L/T/R/B: {inside.min(0).tolist()} px  -> {'inside at all times' if (inside > 0).all() else 'LEAVES FRAME'}")
if __name__ == "__main__": {"panel": panel, "regions": regions, "flicker": flicker, "geometry": geometry}[sys.argv[1]]()
