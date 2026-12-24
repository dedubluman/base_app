"""SAM 3.1 per-frame diver segmentation (CPU, float32): every used frame gets its own backbone pass on a diver-centred crop.
  1. detector: text "person" + positive box
  2. interactive decoder on the same features: detector mask as mask prompt + positive points + NEGATIVE points on the diver's
     shadow (dark blob outside the mask), on the mirrored reflection / surface above him and on the loose fin
  3. part prompts (text), one batch
Saves 288x288 soft masks + crop box per frame -> work/sam/NNNN.npz.  Weights are memory-mapped, so two workers share them.
    python -m pipeline.sam_frames --worker k --of n --threads 2 [--frames a,b,c] [--force]"""
import argparse, json, sys, time
import numpy as np, cv2, torch
import torch.nn.functional as F
from .common import *
from . import plan as PL, look as LK
from .sam_cpu_fp32 import build
OUT = WORK / "sam"
PARTS = ["skin", "shorts", "fin", "snorkel mask", "snorkel", "hair", "wristwatch"]
# prompts that work on this footage: "flipper" finds the hazy fins that "fin" misses before t 26; "bracelet" finds the wrist band ("wristwatch" scores 0)
PROMPT = dict(early=["skin", "shorts", "flipper", "snorkel mask", "snorkel", "hair", "bracelet"], late=["skin", "shorts", "fin", "snorkel mask", "snorkel", "hair", "bracelet"])
ABSENT = (16.3, 25.6)                                       # he may be out of frame here: text-only presence check, no box prompt if absent
LOOSE_FIN = (1033, 2700, 1195, 2790)                       # lying on the sand (source px, reference 2)


class Sam:
    def __init__(self):
        root = build(REPO / "sam3" / "sam3", WORK / "cache"); sys.path.insert(0, str(root))
        import sam3.model_builder as mb
        from sam3.model.data_misc import FindStage
        from sam3.sam.mask_decoder import MaskDecoder
        from sam3.sam.prompt_encoder import PromptEncoder
        from sam3.sam.transformer import TwoWayTransformer
        from copy import deepcopy
        self.FS = FindStage
        m = mb.build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cpu", bpe_path=str(root / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"))
        ck = torch.load(REPO / "checkpoints/sam3.1/sam3.1_multiplex.pt", map_location="cpu", weights_only=True, mmap=True); ck = ck.get("model", ck)
        miss, _ = m.load_state_dict({k[9:]: v for k, v in ck.items() if k.startswith("detector.")}, strict=False, assign=True)
        assert all(".convs.3." in k for k in miss), miss
        self.m = m.eval(); vb = m.backbone.vision_backbone
        sub = lambda p: {k[len(p):]: v for k, v in ck.items() if k.startswith(p)}
        self.iconvs = deepcopy(torch.nn.ModuleList(list(vb.convs)[:3])); self.iconvs.load_state_dict(sub("detector.backbone.vision_backbone.interactive_convs."), assign=True)
        self.pe = PromptEncoder(embed_dim=256, image_embedding_size=(72, 72), input_image_size=(1008, 1008), mask_in_chans=16); self.pe.load_state_dict(sub("tracker.model.interactive_sam_prompt_encoder."), assign=True)
        self.dec = MaskDecoder(num_multimask_outputs=3, transformer=TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8), transformer_dim=256, iou_head_depth=3, iou_head_hidden_dim=256,
                               use_high_res_features=True, iou_prediction_use_sigmoid=False, pred_obj_scores=True, pred_obj_scores_mlp=True, use_multimask_token_for_obj_ptr=True,
                               dynamic_multimask_via_stability=True, dynamic_multimask_stability_delta=.05, dynamic_multimask_stability_thresh=.98)
        self.dec.load_state_dict(sub("tracker.model.interactive_sam_mask_decoder."), assign=True); self.pe.eval(); self.dec.eval(); self.iconvs.eval()
        self.nomem = ck["tracker.model.interactivity_no_mem_embed"].reshape(1, 256, 1, 1)
        self.trunk = None; vb.trunk.register_forward_hook(lambda mod, inp, out: setattr(self, "trunk", out))
        with torch.inference_mode():
            self.text = {"person": self.m.backbone.forward_text(["person"], device="cpu")}
            self.text_parts = {k: self.m.backbone.forward_text(v, device="cpu") for k, v in PROMPT.items()}

    @torch.inference_mode()
    def image(self, im):
        """im: uint8 HxWx3 RGB crop, squashed to the native 1008x1008"""
        h, w = im.shape[:2]; x = cv2.resize(im, (1008, 1008), interpolation=cv2.INTER_AREA if min(h, w) > 1008 else cv2.INTER_CUBIC)
        x = torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)[None]
        self.bb = self.m.backbone.forward_image(x)
        t = self.trunk[-1] if isinstance(self.trunk, (list, tuple)) else self.trunk; t = getattr(t, "tensors", t)
        f = [c(t) for c in self.iconvs]; self.hr = [self.dec.conv_s0(f[0]), self.dec.conv_s1(f[1])]; self.pix = f[2] + self.nomem

    @torch.inference_mode()
    def _ground(self, text_out, n, box=None):
        bo = dict(self.bb); bo.update(text_out); gp = self.m._get_dummy_prompt(num_prompts=n)
        if box is not None:
            x0, y0, x1, y1 = box; gp.append_boxes(torch.tensor([[[(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]]], dtype=torch.float32), torch.ones(1, 1, dtype=torch.bool))
        fs = self.FS(img_ids=torch.zeros(n, dtype=torch.long), text_ids=torch.arange(n), input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
        o = self.m.forward_grounding(backbone_out=bo, find_input=fs, geometric_prompt=gp, find_target=None)
        p = (o["pred_logits"].sigmoid() * o["presence_logit_dec"].sigmoid().reshape(n, 1, 1)).squeeze(-1)
        return p, o["pred_masks"]                             # (n, Q), (n, Q, 288, 288) logits

    def presence(self):
        """text-only score of the best "person" (no box, so it cannot be hallucinated from the prompt)"""
        return float(self._ground(self.text["person"], 1)[0].max())

    def person(self, box):
        """text + box and text only (in haze the box prompt can collapse into a ~0.5 blob); the crisper mask that fits the expected box wins"""
        x0, y0, x1, y1 = box; gx, gy = .12 * (x1 - x0), .12 * (y1 - y0); a = [int(round(np.clip(v, 0, 1) * 288)) for v in (x0 - gx, y0 - gy, x1 + gx, y1 + gy)]; C = []; top = 0.
        for kind, bx in (("text", None), ("box", box)):
            p, m = self._ground(self.text["person"], 1, bx); p, m = p[0], m[0]; top = max(top, float(p.max()))
            for k in torch.nonzero(p > .3).ravel().tolist():
                q = m[k].numpy(); b = q > 0; A = b.sum()
                if A < 60: continue
                inside = b[a[1]:a[3], a[0]:a[2]].sum() / A; ys, xs = np.nonzero(b); w = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / 288; I = max(min(w[2], x1) - max(w[0], x0), 0) * max(min(w[3], y1) - max(w[1], y0), 0); iou = I / max((w[2] - w[0]) * (w[3] - w[1]) + (x1 - x0) * (y1 - y0) - I, 1e-6)
                soft = (np.abs(q) < 1.7).sum() / A; C.append((float(p[k]) * iou * inside / (1 + .7 * soft), q, float(p[k]), kind))
        if not C: return None, top, 0, ""
        c = max(C, key=lambda c: c[0]); return c[1], c[2], len(C), c[3]

    @torch.inference_mode()
    def refine(self, logits, pos, neg, box=None):
        pts = [q for q in pos + neg]; lab = [1] * len(pos) + [0] * len(neg)
        if box is not None: pts += [box[:2], box[2:]]; lab += [2, 3]
        c = torch.tensor([[[x * 1008, y * 1008] for x, y in pts]], dtype=torch.float32); l = torch.tensor([lab], dtype=torch.int32)
        mp = None if logits is None else torch.from_numpy(np.clip(logits, -10, 10)).float()[None, None]
        sp, de = self.pe(points=(c, l), boxes=None, masks=mp)
        m, iou, _, obj = self.dec(image_embeddings=self.pix, image_pe=self.pe.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False, repeat_image=False, high_res_features=self.hr)
        return m[0, 0].numpy(), float(iou[0, 0]), float(obj[0, 0])

    def parts(self, i, thr=.25):
        p, m = self._ground(self.text_parts["early" if i < 26 * PL.FPS else "late"], len(PARTS)); out = {}
        for k, name in enumerate(PARTS):
            keep = torch.nonzero(p[k] > thr).ravel().tolist()
            out[name] = (torch.stack([m[k][q].sigmoid() for q in keep]).amax(0).numpy() if keep else np.zeros((288, 288), np.float32), [round(float(p[k][q]), 2) for q in keep])
        return out


def stretch(c):
    """fixed-shape percentile stretch of the hazy crop (float RGB) -> uint8"""
    lo = np.percentile(c[::4, ::4].reshape(-1, 3), .5, axis=0); hi = np.percentile(c[::4, ::4].reshape(-1, 3), 99.7, axis=0); lo = .7 * lo
    return np.clip((c - lo) / np.maximum(hi - lo, .15) * 255 + .5, 0, 255).astype(np.uint8)


LO = None


def view(c, cb, i, graded):
    """what SAM sees: on the hazy sand the background look (contrast restored), later the plain percentile stretch"""
    global LO
    if not graded: return stretch(c)
    LO = LO or LK.Look(); X, Y = np.meshgrid(np.arange(cb[0], cb[2], dtype=np.float32), np.arange(cb[1], cb[3], dtype=np.float32)); return (np.clip(LO.base(c, X, Y, i)[0], 0, 1) * 255 + .5).astype(np.uint8)


def crop_box(b, i, margin=.15, amax=2.0):
    """diver box -> crop with 15 % margin, aspect limited to 2:1, inside the ROI"""
    r = PL.roi(i); x0, y0, x1, y1 = b; w, h = max(x1 - x0, 60), max(y1 - y0, 60); cw, ch = w * (1 + 2 * margin), h * (1 + 2 * margin)
    cw, ch = max(cw, ch / amax, 320), max(ch, cw / amax, 320); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, Y0, X1, Y1 = max(cx - cw / 2, r[0]), max(cy - ch / 2, r[1]), min(cx + cw / 2, r[2]), min(cy + ch / 2, r[3])
    return int(X0), int(Y0), int(np.ceil(X1)), int(np.ceil(Y1))


def neg_points(im, prob, cb, i, line):
    """negative clicks (normalised crop coords): darkest blobs outside the mask in the lower half (shadow), reflection / surface above him, loose fin"""
    H, W = im.shape[:2]; s = 288; y = cv2.resize(im.astype(np.float32).mean(2), (s, s), interpolation=cv2.INTER_AREA); m = (prob > .5).astype(np.uint8); neg = []
    if m.any() and i < 10 * PL.FPS:
        yb = cv2.GaussianBlur(y, (0, 0), 4); out = cv2.dilate(m, np.ones((17, 17), np.uint8)) == 0; ys, xs = np.nonzero(m); ok = out.copy(); ok[:int(np.median(ys))] = False; bg = np.median(y[out])
        for _ in range(3):
            v = np.where(ok, yb, 1e9); q = np.unravel_index(int(v.argmin()), v.shape)
            if v[q] > bg - 18: break
            neg.append(((q[1] + .5) / s, (q[0] + .5) / s)); okc = ok.astype(np.uint8); cv2.circle(okc, (int(q[1]), int(q[0])), 28, 0, -1); ok = okc > 0
    if i > 26.5 * PL.FPS and m.any():
        xs = np.nonzero(m)[1]; top = np.nonzero(m)[0].min() / s; ly = (line - cb[1]) / (cb[3] - cb[1])
        for fx in (np.median(xs) / s - .12, np.median(xs) / s, np.median(xs) / s + .12):
            yy = min(ly, top) - .05
            if yy > .01: neg.append((float(np.clip(fx, .02, .98)), float(yy)))
    fx, fy = (LOOSE_FIN[0] + LOOSE_FIN[2]) / 2, (LOOSE_FIN[1] + LOOSE_FIN[3]) / 2
    if i < 14 * PL.FPS and cb[0] < fx < cb[2] and cb[1] < fy < cb[3]: neg.append(((fx - cb[0]) / (cb[2] - cb[0]), (fy - cb[1]) / (cb[3] - cb[1])))
    return neg


def core_points(prob, n=3):
    """positive clicks: most interior points of the mask"""
    d = cv2.distanceTransform((prob > .5).astype(np.uint8), cv2.DIST_L2, 5); pts = []
    for _ in range(n):
        q = np.unravel_index(int(d.argmax()), d.shape)
        if d[q] < 1.5: break
        pts.append(((q[1] + .5) / 288, (q[0] + .5) / 288)); cv2.circle(d, (int(q[1]), int(q[0])), int(max(2.2 * d[q], 14)), 0, -1)
    return pts


sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def bbox_src(prob, cb):
    ys, xs = np.nonzero(prob > .5); sx, sy = (cb[2] - cb[0]) / 288, (cb[3] - cb[1]) / 288
    return np.array([cb[0] + xs.min() * sx, cb[1] + ys.min() * sy, cb[0] + (xs.max() + 1) * sx, cb[1] + (ys.max() + 1) * sy])


GRADED = 25.6                                               # before this time (s) SAM sees the graded view (contrast restored); near the surface both are equal
SMALL, LARGE = 520, 860                                     # box size (px): 50 % margin while he is small and hazy (measured: soft-edge share 1.7 -> 0.6 at t 0.3, 1.4 -> 0.2 at t 14.7), 15 % when large


def run_frame(S, i, b, line, with_parts=True, margin=None, graded=None, known=False):
    """b = expected diver box (source px). The crop is enlarged and rerun once if the mask touches a crop side that is not the frame border."""
    margin = float(np.interp(max(b[2] - b[0], b[3] - b[1]), [SMALL, LARGE], [.5, .15])) if margin is None else margin; graded = i < GRADED * PL.FPS if graded is None else graded
    r = PL.roi(i); roi = load16(WORK / "roi" / f"{i:04d}.png")
    for att in range(3):
        cb = crop_box(b, i, margin); im = view(roi[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]], cb, i, graded); S.image(im)
        nb = [(b[0] - cb[0]) / (cb[2] - cb[0]), (b[1] - cb[1]) / (cb[3] - cb[1]), (b[2] - cb[0]) / (cb[2] - cb[0]), (b[3] - cb[1]) / (cb[3] - cb[1])]; nb = [float(np.clip(v, 0, 1)) for v in nb]
        if att == 0 and not known and ABSENT[0] <= i / PL.FPS <= ABSENT[1]:
            pr = S.presence()
            if pr < .35: return dict(cb=np.array(cb, np.int32), score=pr, n=0)
        lg, sc, n, kind = S.person(nb)
        if lg is None or att == 2: break
        q = bbox_src(sig(lg), cb); pad = 4
        cut = [q[0] < cb[0] + pad and cb[0] > r[0], q[1] < cb[1] + pad and cb[1] > r[1], q[2] > cb[2] - pad and cb[2] < r[2], q[3] > cb[3] - pad and cb[3] < r[3]]
        if not any(cut): break
        g = .35 * np.array([q[2] - q[0], q[3] - q[1]] * 2); b = np.array([q[k] + ((-1 if k < 2 else 1) * g[k] if cut[k] else 0) for k in range(4)])
    out = dict(cb=np.array(cb, np.int32), score=sc, n=n, kind=kind)
    if lg is not None:
        p = sig(lg); neg = neg_points(im, p, cb, i, line); lr, iou, obj = S.refine(lg, core_points(p), neg)
        out.update(det=(p * 255 + .5).astype(np.uint8), ref=(sig(lr) * 255 + .5).astype(np.uint8), iou=iou, neg=np.array(neg, np.float32).reshape(-1, 2))
        if with_parts:
            pt = S.parts(i)
            for k, (name, (pm, sc2)) in enumerate(pt.items()): out[f"p{k}"] = (pm * 255 + .5).astype(np.uint8); out[f"s{k}"] = np.array(sc2, np.float32)
            sk, avg = pt["skin"][0], .5 * (p + sig(lr)); lost = cv2.morphologyEx(((sk > .5) & (avg < .5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); u = np.maximum(avg, sk * (sk > .5))      # skin the person mask lost (lower legs in the haze)
            pos = core_points(u) + core_points(lost.astype(np.float32), 2); lu, iu, _ = S.refine(np.log(np.clip(u, 1e-4, 1 - 1e-4) / np.clip(1 - u, 1e-4, 1)), pos, neg); out.update(un=(sig(lu) * 255 + .5).astype(np.uint8), iou_un=iu)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--of", type=int, default=1); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--frames"); ap.add_argument("--force", action="store_true"); ap.add_argument("--boxes", help="json {frame: expected box}: measured boxes for frames whose track drifted"); a = ap.parse_args()
    torch.set_num_threads(a.threads); cv2.setNumThreads(1); OUT.mkdir(exist_ok=True); torch.set_flush_denormal(True)
    BX = {int(k): np.array(v, float) for k, v in json.loads(open(a.boxes).read()).items()} if a.boxes else {}
    fr = sorted(BX) if BX else [int(x) for x in a.frames.split(",")] if a.frames else np.array_split(np.array(PL.used()), a.of)[a.worker].tolist()
    line = json.loads((WORK / "line.json").read_text()) if (WORK / "line.json").exists() else {}
    t0 = time.time(); S = Sam(); print(f"[sam{a.worker}] loaded {time.time() - t0:.0f}s, {len(fr)} frames", flush=True); t0 = time.time(); prev = None; done = 0
    for c, i in enumerate(fr):
        p = OUT / f"{i:04d}.npz"
        if p.exists() and not a.force:
            z = np.load(p); prev = (i, bbox_src(z["det"] / 255., z["cb"])) if "det" in z and (z["det"] > 127).sum() > 40 else None; continue
        g = PL.box_at(i)                                        # expected box: user's box track, corrected by the previous frame's measured offset
        if prev is not None and i - prev[0] <= 6: g = .3 * g + .7 * (prev[1] + (g - PL.box_at(prev[0])))
        g = np.array([g[0], g[1], g[2], min(g[3], PL.FH)])
        if g[3] - g[1] < 80: g[1] = PL.FH - 80
        if prev is not None: g = g + np.array([-1, -1, 1, 1]) * .04 * max(g[2] - g[0], g[3] - g[1]); g[3] = min(g[3], PL.FH)
        o = run_frame(S, i, BX.get(i, g), float(line.get(str(i), 0)) * PL.FH, known=i in BX); np.savez_compressed(OUT / f"tmp{a.worker}.npz", **o); (OUT / f"tmp{a.worker}.npz").rename(p); done += 1
        prev = (i, bbox_src(o["det"] / 255., o["cb"])) if "det" in o and (o["det"] > 127).sum() > 40 else None
        if done in (1, 3) or done % 25 == 0: print(f"[sam{a.worker}] {c + 1}/{len(fr)} f{i} score {o['score']:.2f} iou {o.get('iou', 0):.2f} {(time.time() - t0) / done:.1f}s/frame ETA {(time.time() - t0) / done * (len(fr) - c - 1) / 60:.0f} min", flush=True)
    print(f"[sam{a.worker}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
