"""SAM 3.1 per frame on a view with the seabed flattened: neutral sand colour + gain * (frame - clean plate of that frame).  In the plain contrast stretch his shaded arms and hazy shins have the colour of the
sand and SAM guesses differently from frame to frame; here the seabed's texture, the plant and the blue gradient are gone and he stands on an even ground.  SAM alone decides (text + box, refinement, skin-seeded
refinement; one crop); no threshold on colour, nothing from other frames' masks.   -> work/samf/NNNN.npz (three 288 x 288 answers + crop box)
   python -m pipeline.sam_flat --worker k --of n --threads t [--frames a,b] [--force]"""
import argparse, time
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, edge as ED
OUT = WORK / "samf"; SAND, GAIN = np.array([70, 105, 115], np.float32), 4.2
g = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)


def view(i):
    """whole ROI -> uint8 RGB"""
    I = load16(WORK / "roi" / f"{i:04d}.png").astype(np.float32); P, k = ED.plate_rgb(i); k = (cv2.erode(k.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).astype(np.float32); h = lambda a: cv2.resize(a, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
    kk = h(k); n = g(kk, 6) + 1e-4 * g(kk, 40) + 1e-9; fill = np.dstack([(g(h(P[..., c] * k), 6) + 1e-4 * g(h(P[..., c] * k), 40)) / n for c in range(3)]); fill = cv2.resize(fill, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_LINEAR); a = g(k, 2)[..., None]; P = P * a + fill * (1 - a)
    return np.clip(SAND + GAIN * 255 * g(I - P, 1.2) + .5, 0, 255).astype(np.uint8)


def skin(S, thr=.25):
    if "skin" not in S.text:
        import torch
        with torch.inference_mode(): S.text["skin"] = S.m.backbone.forward_text(["skin"], device="cpu")
    import torch
    with torch.inference_mode(): p, m = S._ground(S.text["skin"], 1)
    k = torch.nonzero(p[0] > thr).ravel().tolist(); return torch.stack([m[0][q].sigmoid() for q in k]).amax(0).numpy() if k else np.zeros((288, 288), np.float32)


def answers(S, SF, v, b, i, margin):
    r = PL.roi(i); cb = SF.crop_box(b, i, margin); im = v[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]; S.image(im); W, H = cb[2] - cb[0], cb[3] - cb[1]
    nb = [float(np.clip(q, 0, 1)) for q in ((b[0] - cb[0]) / W, (b[1] - cb[1]) / H, (b[2] - cb[0]) / W, (b[3] - cb[1]) / H)]; lg, sc, _, _ = S.person(nb)
    if lg is None: return None
    p = SF.sig(lg); lr, iou, _ = S.refine(lg, SF.core_points(p), []); q = SF.sig(lr); sk = skin(S); avg = .5 * (p + q); lost = cv2.morphologyEx(((sk > .5) & (avg < .5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); u = np.maximum(avg, sk * (sk > .5))
    lu, _, _ = S.refine(np.log(np.clip(u, 1e-4, 1 - 1e-4) / np.clip(1 - u, 1e-4, 1)), SF.core_points(u) + SF.core_points(lost.astype(np.float32), 2), []); return cb, sc, [(a * 255 + .5).astype(np.uint8) for a in (p, q, SF.sig(lu))]


def soft(i):
    """the answers as soft masks on the ROI grid"""
    z = np.load(OUT / f"{i:04d}.npz"); return [MK.to_roi(z[f"m{c}{k}"], z[f"cb{c}"], i) for c in range(2) for k in range(3) if f"m{c}{k}" in z]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--of", type=int, default=1); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--frames"); ap.add_argument("--margin", type=float, default=.12); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    import torch; from . import sam_frames as SF
    torch.set_num_threads(a.threads); cv2.setNumThreads(1); torch.set_flush_denormal(True); OUT.mkdir(exist_ok=True); F = ([int(v) for v in a.frames.split(",")] if a.frames else PL.used())[a.worker::a.of]; S = SF.Sam(); t0 = time.time(); d = 0
    for c, i in enumerate(F):
        p = OUT / f"{i:04d}.npz"
        if p.exists() and not a.force: continue
        r = PL.roi(i); ys, xs = np.nonzero(MK.sam_mask(i) > .5); b = np.array([xs.min() + r[0] - 15, ys.min() + r[1] - 15, xs.max() + r[0] + 15, ys.max() + r[1] + 15], float); v = view(i); o = {}
        for n, mg in enumerate((a.margin,)):
            q = answers(S, SF, v, b, i, mg)
            if q: o[f"cb{n}"] = np.array(q[0], np.int32); o[f"s{n}"] = q[1]; o.update({f"m{n}{k}": m for k, m in enumerate(q[2])})
        np.savez_compressed(OUT / f"tmp{a.worker}.npz", **o); (OUT / f"tmp{a.worker}.npz").rename(p); d += 1
        if d in (1, 4) or d % 20 == 0: print(f"[flat{a.worker}] {c + 1}/{len(F)} f{i} {(time.time() - t0) / d:.1f}s/frame ETA {(time.time() - t0) / d * (len(F) - c - 1) / 60:.0f} min", flush=True)
    print(f"[flat{a.worker}] done", flush=True)
