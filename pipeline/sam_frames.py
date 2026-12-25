"""SAM 3.1 per-picture segmentation (CPU, float32): every used picture gets its own backbone pass, nothing is copied from a neighbour.
Diver (--what diver), crop = his box + 15 % down to the bottom edge, seen through a fixed gamma of 0.55 (he is nearly black):
  1. detector: text "person" + positive box
  2. interactive decoder on the same features: detector mask as mask prompt + positive points + NEGATIVE points on foam, ripples, rock and on
     water seen through him (between chin, fist and snorkel; between belly, shorts and the hand on the stick)
  3. part prompts (text) in one batch, the selfie stick among them, "pole" as its fallback
Seabed (--what bed), crop = the planned 9:16 crop with its margin: text "rock", "seagrass", "seabed".
Saves 288x288 soft masks + crop box per picture -> work/sam/NNNN.npz, work/bed/NNNN.npz.  Weights are memory-mapped, workers share them.
    python -m pipeline.sam_frames --what diver --worker k --of n --threads 2 [--frames a,b,c] [--force]"""
import argparse, json, sys, time
import numpy as np, cv2, torch
import torch.nn.functional as F
from .common import *
from . import plan as PL, tested as TS
from .sam_cpu_fp32 import build
OUT = WORK / "sam"
PARTS = ["skin", "shorts", "flipper", "snorkel mask", "snorkel", "hair", "bracelet", "selfie stick"]        # "bracelet" finds the watch
BED = ["rock", "seagrass", "seabed", "sea floor", "ocean floor"]                     # the last two find the hazy reef where the first three stay silent
FLIPPER_END = .78; GAMMA = .55; BED_FROM = 16.2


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
            self.text_parts = self.m.backbone.forward_text(PARTS, device="cpu"); self.text_pole = self.m.backbone.forward_text(["pole"], device="cpu"); self.text_bed = self.m.backbone.forward_text(BED, device="cpu")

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
        for kind, bx in (("box", box), ("text", None)):
            if C and max(c[2] for c in C) > .85 and max(c[4] for c in C) > .6: break                      # the box pass is sure and fits the expected box
            p, m = self._ground(self.text["person"], 1, bx); p, m = p[0], m[0]; top = max(top, float(p.max()))
            for k in torch.nonzero(p > .3).ravel().tolist():
                q = m[k].numpy(); b = q > 0; A = b.sum()
                if A < 60: continue
                inside = b[a[1]:a[3], a[0]:a[2]].sum() / A; ys, xs = np.nonzero(b); w = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / 288; I = max(min(w[2], x1) - max(w[0], x0), 0) * max(min(w[3], y1) - max(w[1], y0), 0); iou = I / max((w[2] - w[0]) * (w[3] - w[1]) + (x1 - x0) * (y1 - y0) - I, 1e-6)
                soft = (np.abs(q) < 1.7).sum() / A; C.append((float(p[k]) * iou * inside / (1 + .7 * soft), q, float(p[k]), kind, iou))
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

    def parts(self, text, names, thr=.25):
        p, m = self._ground(text, len(names)); out = {}
        for k, name in enumerate(names):
            keep = torch.nonzero(p[k] > thr).ravel().tolist()
            out[name] = (torch.stack([m[k][q].sigmoid() for q in keep]).amax(0).numpy() if keep else np.zeros((288, 288), np.float32), [round(float(p[k][q]), 2) for q in keep])
        return out


sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def view(c): return (np.clip(c, 0, 1) ** GAMMA * 255 + .5).astype(np.uint8)


def crop_box(b, i, margin=.15):
    """his box + margin on the sides and the top, always down to the bottom edge so that the whole stick is in it"""
    r = PL.roi(i); w = b[2] - b[0]; m = margin * w; return int(max(b[0] - m, r[0])), int(max(b[1] - m, 0)), int(np.ceil(min(b[2] + m, r[2]))), PL.FH


def bbox_src(prob, cb, thr=.5):
    ys, xs = np.nonzero(prob > thr); sx, sy = (cb[2] - cb[0]) / 288, (cb[3] - cb[1]) / 288
    return np.array([cb[0] + xs.min() * sx, cb[1] + ys.min() * sy, cb[0] + (xs.max() + 1) * sx, cb[1] + (ys.max() + 1) * sy])


def core_points(prob, n=3):
    """positive clicks: most interior points of the mask"""
    d = cv2.distanceTransform(np.pad((prob > .5).astype(np.uint8), 1, mode="edge"), cv2.DIST_L2, 5)[1:-1, 1:-1].copy(); pts = []
    for _ in range(n):
        q = np.unravel_index(int(d.argmax()), d.shape)
        if d[q] < 1.5: break
        pts.append(((q[1] + .5) / 288, (q[0] + .5) / 288)); cv2.circle(d, (int(q[1]), int(q[0])), int(max(2.2 * d[q], 14)), 0, -1)
    return pts


def water_like(c, prob, bright=.62):
    """288x288 maps of the crop: local water colour (Lab, diffused from outside the mask) and how far every pixel is from it"""
    L = cv2.resize(TS.lab(c), (288, 288), interpolation=cv2.INTER_AREA); o = (cv2.dilate((prob > .3).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0).astype(np.float32); P = np.zeros_like(L); done = np.zeros((288, 288), bool)
    for s in (4, 10, 24, 60): n = cv2.GaussianBlur(o, (0, 0), s); q = ~done & (n > .08); P[q] = (cv2.GaussianBlur(L * o[..., None], (0, 0), s) / np.maximum(n, 1e-4)[..., None])[q]; done |= q
    return L, P, np.linalg.norm((L - P) * np.array([1, 1, 1.], np.float32), axis=2)


JOIN = dict(zip(PARTS, (.45, .45, .5, .36, .3, .45, .25, .4)))                    # score from which a part counts as him (the person mask often leaves out head, watch and fins)


def union(prob, pt, thr=.5, gap=5):
    """person mask joined with the confident parts that touch it (288x288 bool)"""
    u = prob > thr; q = np.zeros_like(u)
    for n in PARTS:
        m, sc = pt[n]
        if len(sc) and max(sc) >= JOIN[n]: q |= m > .5
    for _ in range(4):
        c, lab, st, _2 = cv2.connectedComponentsWithStats((q & ~u).astype(np.uint8)); near = cv2.dilate(u.astype(np.uint8), np.ones((2 * gap + 1,) * 2, np.uint8)) > 0; new = u.copy()
        for k in range(1, c):
            if st[k, 4] >= 12 and (near & (lab == k)).any(): new |= lab == k
        if (new == u).all(): break
        u = new
    return u


def neg_points(c, un, stick, i, bed=None, n=6):
    """negative clicks (normalised crop coords): water seen through the mask (its colour equals the water around him, the stick's highlight excepted), foam and
    dark ripples near him, rock and reef that touch him.  un = union mask, so nothing of him gets a negative click"""
    L, P, d = water_like(c, un.astype(np.float32)); t = i / PL.FPS; neg = []; near = cv2.dilate(un.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0; st = cv2.dilate((stick > .4).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    def add(q, k, rmin):
        z = cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5).copy()
        for _ in range(k):
            j = np.unravel_index(int(z.argmax()), z.shape)
            if z[j] < rmin or len(neg) >= n: break
            neg.append(((j[1] + .5) / 288, (j[0] + .5) / 288)); cv2.circle(z, (int(j[1]), int(j[0])), int(max(3 * z[j], 12)), 0, -1)
    add((cv2.erode(un.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (d < 9) & (P[..., 0] > 20) & ~st, 3, 1.0)                              # holes
    out = ~(cv2.dilate(un.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & near & ~st
    if t < 6.7: add(out & (L[..., 0] > P[..., 0] + 7), 2, 1.5)                                                                                   # foam
    if .9 < t < 3:                                                                                                                                # dark ripples that do not touch him
        dk = (L[..., 0] < .55 * P[..., 0]) & ~un; k, lab = cv2.connectedComponents(dk.astype(np.uint8)); tch = np.unique(lab[(cv2.dilate(un.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dk]); add(out & dk & ~np.isin(lab, tch), 1, 1.5)
    if bed is not None: add(out & (bed > .6), 3, 3)
    return neg


def run_words(S, thr=(.2, .2, .2, .25, .25)):
    """seabed words on the current features -> dict(p0..p4 = answers of each word that stay below the top third of the crop, p5 = an answer that also
    fills the top (camera pointing down), kept only if both floor words are sure and agree on it, s0..s4 = scores)"""
    p, m = S._ground(S.text_bed, len(BED)); m = m.sigmoid().numpy(); p = p.numpy(); o = {}; top = {}
    for k in range(len(BED)):
        u = np.zeros((288, 288), np.float32); q = np.flatnonzero(p[k] > thr[k]); o[f"s{k}"] = np.sort(p[k][q])[::-1].astype(np.float32)
        for j in q:
            if (m[k, j][:96] > .5).mean() < .06: u = np.maximum(u, m[k, j])
            elif p[k, j] > top.get(k, (0,))[0]: top[k] = (float(p[k, j]), m[k, j])
        o[f"p{k}"] = (u * 255 + .5).astype(np.uint8)
    h = np.zeros((288, 288), np.float32)
    if 3 in top and 4 in top and min(top[3][0], top[4][0]) > .35:
        a, b = top[3][1] > .5, top[4][1] > .5
        if (a & b).sum() > .8 * max((a | b).sum(), 1): h = np.maximum(top[3][1], top[4][1])
    o["p5"] = (h * 255 + .5).astype(np.uint8); return o


def run_frame(S, i, b, known=False, clicks=None, margin=.15):
    """b = expected diver box without the stick (source px). The crop is enlarged and rerun once if the mask touches a side that is not the frame border.
    clicks = (points on him, points beside him) in source px for a picture that failed the QA (sam_fix.py)"""
    r = PL.roi(i); roi = load16(WORK / "roi" / f"{i:04d}.png"); t = i / PL.FPS; b = np.array(b, float); x, _, w, _ = PL.crop_guess(i)
    for att in range(2):
        cb = crop_box(b, i, margin if att == 0 else max(.3, margin))
        if t >= BED_FROM: cb = (int(max(min(cb[0], x - 60), r[0])), cb[1], int(min(max(cb[2], x + w + 60), r[2])), cb[3])                            # the seabed prompts share this backbone pass
        c = roi[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]; S.image(view(c))
        nb = [float(np.clip(v, 0, 1)) for v in ((b[0] - cb[0]) / (cb[2] - cb[0]), (b[1] - cb[1]) / (cb[3] - cb[1]), (b[2] - cb[0]) / (cb[2] - cb[0]), (b[3] - cb[1]) / (cb[3] - cb[1]))]
        lg, sc, n, kind = S.person(nb)
        if lg is None or att: break
        q = bbox_src(sig(lg), cb); cut = (q[0] < cb[0] + 6 and cb[0] > r[0]) or (q[2] > cb[2] - 6 and cb[2] < r[2])
        if not cut: break
        b = np.array([min(b[0], q[0]), b[1], max(b[2], q[2]), b[3]])
    out = dict(cb=np.array(cb, np.int32), score=sc, n=n, kind=kind); bed = None
    if t >= BED_FROM:
        o = dict(cb=out["cb"], **run_words(S)); bed = np.maximum.reduce([o[f"p{k}"] for k in range(6)]).astype(np.float32) / 255
        (WORK / "bed").mkdir(exist_ok=True); np.savez_compressed(WORK / "bed" / f"{i:04d}.npz", **o)
    if lg is None: return out
    names = [q for q in PARTS if q != "flipper" or t <= FLIPPER_END]; pt = S.parts({k: (v[:, [PARTS.index(q) for q in names]] if k.startswith("language_features") or k == "language_embeds" else v[[PARTS.index(q) for q in names]]) for k, v in S.text_parts.items()}, names); pt.setdefault("flipper", (np.zeros((288, 288), np.float32), []))
    if max(pt["selfie stick"][1], default=0) < .4:
        q = S.parts(S.text_pole, ["pole"])["pole"]
        if max(q[1], default=0) > max(pt["selfie stick"][1], default=0): pt["selfie stick"] = q
    on, off = [[((x - cb[0]) / (cb[2] - cb[0]), (y - cb[1]) / (cb[3] - cb[1])) for x, y in q if cb[0] < x < cb[2] and cb[1] < y < cb[3]] for q in clicks or ([], [])]
    for k, (m, sc_) in list(pt.items()):                                                                                                         # a part that claims a spot beside him answers again
        q = [c_ for c_ in off if m[int(c_[1] * 288), int(c_[0] * 288)] > .4]
        if q and max(sc_, default=0) >= JOIN[k]: pt[k] = (np.minimum(m, sig(S.refine(np.log(np.clip(m, 1e-4, 1 - 1e-4) / np.clip(1 - m, 1e-4, 1)), core_points(m, 2), q)[0])), sc_)
    p = sig(lg); un = union(p, pt); st = pt["selfie stick"][0]; body = un & ~((st > .5) & (p < .5)); neg = neg_points(c, un, st, i, bed) + off; lr, iou, obj = S.refine(lg, core_points(body.astype(np.float32), 4) + on, neg)
    out.update(det=(p * 255 + .5).astype(np.uint8), ref=(sig(lr) * 255 + .5).astype(np.uint8), iou=iou, neg=np.array(neg, np.float32).reshape(-1, 2))
    for k, name in enumerate(PARTS): out[f"p{k}"] = (pt[name][0] * 255 + .5).astype(np.uint8); out[f"s{k}"] = np.array(pt[name][1], np.float32)
    u = np.where(body, np.maximum(p, .9), np.minimum(p, .45)); lost = cv2.morphologyEx((body & (sig(lr) < .5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32); pos = core_points(body.astype(np.float32)) + core_points(lost, 3) + on
    lu, iu, _ = S.refine(np.log(np.clip(u, 1e-4, 1 - 1e-4) / np.clip(1 - u, 1e-4, 1)), pos, neg); out.update(un=(sig(lu) * 255 + .5).astype(np.uint8), iou_un=iu); return out


def run_bed(S, i):
    x, _, w, _ = PL.crop_guess(i); r = PL.roi(i); cb = (int(max(x - 230, r[0])), 0, int(min(x + w + 230, r[2])), PL.FH); S.image(view(load16(WORK / "roi" / f"{i:04d}.png")[:, cb[0] - r[0]:cb[2] - r[0]]))
    return dict(cb=np.array(cb, np.int32), **run_words(S))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--what", default="diver"); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--of", type=int, default=1); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--frames"); ap.add_argument("--force", action="store_true"); ap.add_argument("--boxes", help="json {frame: expected box}"); a = ap.parse_args()
    od = WORK / ("sam" if a.what == "diver" else "bed"); torch.set_num_threads(a.threads); cv2.setNumThreads(1); od.mkdir(exist_ok=True); torch.set_flush_denormal(True)
    BX = {int(k): np.array(v, float) for k, v in json.loads(open(a.boxes).read()).items()} if a.boxes else {}
    U = [i for i in PL.used() if (i / PL.FPS < PL.GONE + .1) == (a.what == "diver")]                       # the seabed of the diver pictures comes from the same pass
    fr = [int(x) for x in a.frames.split(",")] if a.frames else U[a.worker::a.of]
    t0 = time.time(); S = Sam(); print(f"[sam{a.worker}] loaded {time.time() - t0:.0f}s, {len(fr)} pictures", flush=True); t0 = time.time(); done = 0; todo = [i for i in fr if a.force or not (od / f"{i:04d}.npz").exists()]
    for c, i in enumerate(todo):
        while not (WORK / "roi" / f"{i:04d}.png").exists(): time.sleep(3)
        o = run_bed(S, i) if a.what == "bed" else run_frame(S, i, BX.get(i, PL.box_at(i)), i in BX); np.savez_compressed(od / f"tmp{a.worker}.npz", **o); (od / f"tmp{a.worker}.npz").rename(od / f"{i:04d}.npz"); done += 1
        if done in (1, 3) or done % 25 == 0: print(f"[sam{a.worker}] {c + 1}/{len(todo)} f{i} score {o.get('score', 0):.2f} iou {o.get('iou', 0):.2f} {(time.time() - t0) / done:.1f}s/picture ETA {(time.time() - t0) / done * (len(todo) - c - 1) / 60:.0f} min", flush=True)
    print(f"[sam{a.worker}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
