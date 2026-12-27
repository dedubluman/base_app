"""3a. SAM 3.1, one backbone pass for every used picture (CPU, float32). Crop = square around the expected box, side 1.4 x its longer side.
Stored per picture: the interactive decoder's features (float16) and the detector's answers to "moray eel" (+ box), "eel", "fish", "eye".
The click prompts are solved afterwards from these features (masks.py), so they can be repeated without another backbone pass.
python -m eel.sam_eel k n [--threads t]"""
import argparse, time, os
import torch
from .base import *
from . import carry as CR
from pipeline.sam_frames import Sam, sig
WORDS = ["moray eel", "eel", "fish", "eye"]


class EelSam(Sam):
    def __init__(self):
        super().__init__()
        with torch.inference_mode(): self.words = {w: self.m.backbone.forward_text([w], device="cpu") for w in WORDS}
    def answers(self, word, box=None, top=3, thr=.05):
        """best answers of the detector: scores, 288 x 288 logits"""
        p, m = self._ground(self.words[word], 1, box); p, m = p[0], m[0]; k = torch.argsort(p, descending=True)[:top]; k = k[p[k] > thr]; return p[k].numpy(), m[k].numpy()


def crop_of(box):
    """integer square (x0, y0, side) in source px"""
    if CLIP == 2: s = int(round(1.16 * (box[2] - box[0]) / 2)) * 2; return int(np.clip(round((box[0] + box[2] - s) / 2), 0, W - s)), int(np.clip(round((box[1] + box[3] - s) / 2), 0, H - s)), s      # wide eel: the crop stays inside the picture
    s = int(round(1.4 * max(box[2] - box[0], box[3] - box[1]) / 2)) * 2; return int(round((box[0] + box[2]) / 2 - s / 2)), int(round((box[1] + box[3]) / 2 - s / 2)), s
def boxes():
    if CLIP == 2: return {n: M.expect(n / FPS)[0] for n in used()}
    return {int(r[0]): r[1:] for c in CR.chains() for r in np.load(WORK / f"prebox_{c}.npy")}


def order():
    """test pictures first, then all chains side by side outwards from the anchors, so that the mask solver can follow right behind"""
    from itertools import zip_longest
    from .prep import test_pictures
    o = test_pictures() + [n for r in zip_longest(*CR.chains().values()) for n in r if n is not None]; return list(dict.fromkeys(o))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
    torch.set_num_threads(a.threads); cv2.setNumThreads(1); torch.set_flush_denormal(True); SAMD.mkdir(exist_ok=True); B = boxes(); todo = [i for i in order()[a.k::a.n] if not (SAMD / f"{i:04d}.npz").exists()]
    t0 = time.time(); S = EelSam(); print(f"[sam{a.k}] loaded {time.time() - t0:.0f}s, {len(todo)} pictures", flush=True); t0 = time.time()
    for c, i in enumerate(todo):
        x0, y0, s = crop_of(B[i]); b = ((B[i] - [x0, y0, x0, y0]) / s).tolist(); S.image(np.rint(den(i)[y0:y0 + s, x0:x0 + s] * 255).astype(np.uint8)); o = dict(crop=np.array([x0, y0, s]), pix=S.pix.numpy().astype(np.float16), h0=S.hr[0].numpy().astype(np.float16), h1=S.hr[1].numpy().astype(np.float16))
        def ask(w, bx): p, m = S.answers(w, bx); k = f"{w}|{'box' if bx else 'text'}"; o[k + "|p"], o[k + "|m"] = p.astype(np.float32), m.astype(np.float16); return k
        b = np.clip(b, 0, 1).tolist(); q = np.zeros((288, 288), bool); q[int(b[1] * 288):int(b[3] * 288), int(b[0] * 288):int(b[2] * 288)] = 1      # clip 2 has no carried outline: only the box
        ref = q if CLIP == 2 else cv2.resize(CR.pre(i)[y0 // 2:(y0 + s) // 2, x0 // 2:(x0 + s) // 2], (288, 288)) > 0; fit = lambda k: max([float(p) * CR.iou(m > 0, ref) for p, m in zip(o[k + "|p"], o[k + "|m"])], default=0); good = fit(ask("moray eel", b))
        for w, bx in (("eel", b), ("fish", b), ("moray eel", None)):                            # fallbacks: only if the first answer is unsure or far from the expected shape
            if good < (.4 if CLIP == 2 else .7): good = max(good, fit(ask(w, bx)))
        ask("eye", None); np.savez(SAMD / f"tmp{a.k}.npz", **o); (SAMD / f"tmp{a.k}.npz").rename(SAMD / f"{i:04d}.npz"); d = (time.time() - t0) / (c + 1)
        if c in (0, 2, 11) or c % 25 == 0: print(f"[sam{a.k}] {c + 1}/{len(todo)} f{i} crop {s} eel {o['moray eel|box|p'][:1]} fit {good:.2f} eye {o['eye|text|p'][:2]} {d:.1f} s/picture ETA {d * (len(todo) - c - 1) / 60:.0f} min", flush=True)
    print(f"[sam{a.k}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main()
