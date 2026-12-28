"""SAM 3.1 on every used picture (CPU, float32), nothing copied from a neighbour. Class Sam comes from pipeline/sam_frames.py.
1. crop = expected box + 15 %, down to the bottom edge, gamma .55: text "person" (+ box), part prompts, then points
2. close-ups of ~640 px that cover his whole outline (hands, fist, head + snorkel, feet, fins): one SAM cell = 2.2 px there
python -m dive.sam k n threads [frames]"""
import sys, json, time, os
import numpy as np, cv2, torch
from pipeline.common import *
from pipeline import tested as TS
from pipeline.sam_cpu_fp32 import build
FPS = 15.; GAMMA = .55; SIDE = 680
PARTS = ["skin", "white shorts", "flipper", "swim fin", "snorkel mask", "snorkel", "hair", "watch", "strap", "black pole", "hand"]
CLOSE = ["person", "skin", "swim shorts", "flipper", "diving mask", "snorkel", "hair", "wristwatch", "selfie stick"]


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
            self.text_parts = self.m.backbone.forward_text(PARTS, device="cpu"); self.text_pole = self.m.backbone.forward_text(["pole"], device="cpu"); self.text_close = self.m.backbone.forward_text(CLOSE, device="cpu")

    @torch.inference_mode()
    def image(self, im, text=True):
        """im: uint8 HxWx3 RGB crop, squashed to the native 1008x1008"""
        h, w = im.shape[:2]; x = cv2.resize(im, (1008, 1008), interpolation=cv2.INTER_AREA if min(h, w) > 1008 else cv2.INTER_CUBIC)
        x = torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)[None]
        self.bb = self.m.backbone.forward_image(x) if text else self.m.backbone.vision_backbone.trunk(x)      # close-ups only need the trunk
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
            keep = torch.nonzero(p[k] > max(thr, .65 * float(p[k].max()))).ravel().tolist()        # weak second answers are not joined
            if name == "snorkel" and len(keep) > 1: keep = [min(keep, key=lambda q: (float((m[k][q] > 0).sum()) if (m[k][q] > 0).sum() > 150 else 9e9))]        # one answer is the snorkel, the other the whole head
            out[name] = (torch.stack([m[k][q].sigmoid() for q in keep]).amax(0).numpy() if keep else np.zeros((288, 288), np.float32), [round(float(p[k][q]), 2) for q in keep])
        return out


sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def view(c): return (np.clip(c, 0, 1) ** GAMMA * 255 + .5).astype(np.uint8)
BOX = np.array([[float(v) for v in l.replace(",", " ").split()] for l in """.8 1332,112,2824,1972|1. 1376,220,2896,1932|1.4 1436,356,2984,1976|1.73 1468,400,3008,1940|2. 1284,448,2948,1936|2.53 1212,556,2800,2204|3. 1392,560,2756,2096|3.47 1408,520,2884,2080|4. 1468,540,3036,2024|4.53 1464,564,2984,2192|5. 1376,584,2880,2140|5.47 1376,588,2792,2188|6. 1516,548,2880,2100|6.53 1648,560,2932,2148|7. 1696,608,2908,2128|8. 1536,664,2652,2304|8.53 1484,652,2652,2376|9.07 1444,700,2616,2484|9.6 1344,744,2560,2760|10.13 1296,720,2760,2568|10.67 1312,780,2412,2552|11.2 1308,816,2412,2836|11.73 1384,856,2636,2792|12.27 1284,904,2508,3008|12.8 1272,952,2448,2744|13.33 1288,916,2412,2812|13.87 1300,916,2400,2908|14.4 1308,976,2404,2808|14.93 1036,968,2448,2964|15.47 932,904,2476,2904|16. 1088,836,2344,2948|16.53 1028,772,2400,2968|17.07 812,632,2400,2732|17.2 680,524,2392,2716""".split("|")])
def box_at(i): return np.array([np.interp(i / FPS, BOX[:, 0], BOX[:, k]) for k in (1, 2, 3, 4)])


def core_points(prob, n=3, rmin=1.5):
    d = cv2.distanceTransform(np.pad((prob > .5).astype(np.uint8), 1, mode="edge"), cv2.DIST_L2, 5)[1:-1, 1:-1].copy(); pts = []
    for _ in range(n):
        q = np.unravel_index(int(d.argmax()), d.shape)
        if d[q] < rmin: break
        pts.append(((q[1] + .5) / 288, (q[0] + .5) / 288)); cv2.circle(d, (int(q[1]), int(q[0])), int(max(2.2 * d[q], 14)), 0, -1)
    return pts


def water(lab, un, grow=7):
    """local water Lab diffused from outside the mask -> distance of every pixel to it"""
    o = (cv2.dilate(un.astype(np.uint8), np.ones((grow, grow), np.uint8)) == 0).astype(np.float32); P = np.zeros_like(lab); done = np.zeros(o.shape, bool)
    for s in (4, 10, 24, 60, 140): n = cv2.GaussianBlur(o, (0, 0), s); q = ~done & (n > .08); P[q] = (cv2.GaussianBlur(lab * o[..., None], (0, 0), s) / np.maximum(n, 1e-4)[..., None])[q]; done |= q
    return P, np.linalg.norm(lab - P, axis=2)


def negs(lab, un, n=4):
    """negative clicks: colour of the water inside the mask (gaps), and the water / ripples just outside"""
    P, d = water(lab, un); neg = []
    def add(q, k, r):
        z = cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5).copy()
        for _ in range(k):
            j = np.unravel_index(int(z.argmax()), z.shape)
            if z[j] < r or len(neg) >= n: break
            neg.append(((j[1] + .5) / 288, (j[0] + .5) / 288)); cv2.circle(z, (int(j[1]), int(j[0])), int(max(3 * z[j], 14)), 0, -1)
    u8 = un.astype(np.uint8); add(~un & (cv2.dilate(u8, np.ones((61, 61), np.uint8)) > 0) & (cv2.dilate(u8, np.ones((7, 7), np.uint8)) == 0), n, 2.)
    return neg


logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1))
u8 = lambda p: (np.clip(p, 0, 1) * 255 + .5).astype(np.uint8)
JOIN = dict(zip(PARTS, (.45, .35, .45, .45, .4, .36, .4, .25, .27, .35, .5)))


def union(p, pt, gap=5):
    u = p > .5; q = np.zeros_like(u)
    for n, (m, sc) in pt.items():
        if len(sc) and max(sc) >= JOIN[n]: q |= m > .5
    for _ in range(4):
        c, lab, st, _2 = cv2.connectedComponentsWithStats((q & ~u).astype(np.uint8)); near = cv2.dilate(u.astype(np.uint8), np.ones((2 * gap + 1,) * 2, np.uint8)) > 0; new = u.copy()
        for k in range(1, c):
            if st[k, 4] >= 12 and (near & (lab == k)).any(): new |= lab == k
        if (new == u).all(): break
        u = new
    return u


def person(S, nb):
    x0, y0, x1, y1 = nb; C = []
    for bx in (nb, None):
        p, m = S._ground(S.text["person"], 1, bx); p, m = p[0], m[0]
        for k in torch.nonzero(p > .3).ravel().tolist():
            q = m[k].numpy(); b = q > 0; A = b.sum()
            if A < 60: continue
            ys, xs = np.nonzero(b); w = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / 288; I = max(min(w[2], x1) - max(w[0], x0), 0) * max(min(w[3], y1) - max(w[1], y0), 0); iou = I / max((w[2] - w[0]) * (w[3] - w[1]) + (x1 - x0) * (y1 - y0) - I, 1e-6)
            C.append((float(p[k]) * iou / (1 + .7 * (np.abs(q) < 1.7).sum() / A), q, float(p[k])))
        if C and max(c[2] for c in C) > .8 and max(c[0] for c in C) > .5: break
    if not C: return None, 0.
    c = max(C, key=lambda c: c[0]); return c[1], c[2]


def windows(un, stick, cb, W, H, fine=None, side=SIDE, kmax=4):
    """greedy cover of his outline (stick below the ring left out) by squares"""
    b = (cv2.morphologyEx(un.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & ~(cv2.dilate(stick.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ys, xs = np.nonzero(b); X = cb[0] + (xs + .5) * (cb[2] - cb[0]) / 288; Y = cb[1] + (ys + .5) * (cb[3] - cb[1]) / 288; left = np.ones(len(X), bool); out = []; r = side * .41; V = np.ones(len(X)) if fine is None else 1 + 2. * fine[ys, xs]        # hands, head and fins count three times
    while left.sum() > .015 * len(X) + 4 and len(out) < kmax:
        c = np.linspace(0, left.sum() - 1, min(left.sum(), 260)).astype(int); P = np.stack([X[left][c], Y[left][c]], 1); best = None
        for dx in (-.35, 0, .35):
            for dy in (-.35, 0, .35):
                cx, cy = np.clip(P[:, 0] + dx * side, side / 2, W - side / 2), np.clip(P[:, 1] + dy * side, side / 2, H - side / 2)
                n = ((np.abs(X[None, left] - cx[:, None]) < r) & (np.abs(Y[None, left] - cy[:, None]) < r)) @ V[left]; j = int(n.argmax())
                if best is None or n[j] > best[0]: best = (n[j], cx[j], cy[j])
        _, cx, cy = best; x, y = int(cx - side / 2), int(cy - side / 2); out.append((x, y, x + side, y + side)); left &= ~((np.abs(X - cx) < r) & (np.abs(Y - cy) < r))
    return out


def coarse(S, im, i, b=None, clicks=((), ())):
    H, W = im.shape[:2]; b = box_at(i) if b is None else np.array(b, float); m = .15 * (b[2] - b[0])
    cb = (int(max(b[0] - m, 0)), int(max(b[1] - m, 0)), int(min(max(b[2] + m, 3140), W)), H); c = im[cb[1]:cb[3], cb[0]:cb[2]]; S.image(view(c)); sx, sy = cb[2] - cb[0], cb[3] - cb[1]
    nb = [float(np.clip(v, 0, 1)) for v in ((b[0] - cb[0]) / sx, (b[1] - cb[1]) / sy, (b[2] - cb[0]) / sx, (b[3] - cb[1]) / sy)]; lg, sc = person(S, nb); pt = S.parts(S.text_parts, PARTS)
    if max(pt["black pole"][1], default=0) < .4:
        q = S.parts(S.text_pole, ["pole"])["pole"]
        if max(q[1], default=0) > max(pt["black pole"][1], default=0): pt["black pole"] = q
    p = sig(lg) if lg is not None else np.zeros((288, 288), np.float32); un = union(p, pt); lab = cv2.resize(TS.lab(c), (288, 288), interpolation=cv2.INTER_AREA); N = lambda L: [((x - cb[0]) / sx, (y - cb[1]) / sy) for x, y in L if cb[0] < x < cb[2] and cb[1] < y < cb[3]]
    neg = negs(lab, un) + N(clicks[1]); st = pt["black pole"][0] > .5; body = un & ~(st & (p < .5)); u = np.where(un, np.maximum(p, .9), np.minimum(p, .45))
    lr, iou, _ = S.refine(logit(u), core_points(body.astype(np.float32), 4) + N(clicks[0]), neg); o = dict(cb=np.array(cb, np.int32), score=sc, det=u8(p), un=u8(un.astype(np.float32)), ref=u8(sig(lr)), iou=iou)
    for k, n in enumerate(PARTS): o[f"p{k}"] = u8(pt[n][0]); o[f"s{k}"] = np.array(pt[n][1], np.float32)
    cur = np.where(st, np.maximum(un, sig(lr)), .5 * un + .5 * sig(lr)); return o, cur, un, st


def close(S, im, cur, cb, wb, clicks=((), ())):
    c = im[wb[1]:wb[3], wb[0]:wb[2]]; S.image(view(c), text=False); sx, sy = (cb[2] - cb[0]) / 288, (cb[3] - cb[1]) / 288; s = wb[2] - wb[0]; g = (np.arange(288) + .5) / 288 * s
    p = cv2.remap(cur.astype(np.float32), np.tile(((wb[0] + g - cb[0]) / sx - .5).astype(np.float32), (288, 1)), np.tile(((wb[1] + g - cb[1]) / sy - .5).astype(np.float32)[:, None], (1, 288)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lab = cv2.resize(TS.lab(c), (288, 288), interpolation=cv2.INTER_AREA); N = lambda L: [((x - wb[0]) / s, (y - wb[1]) / s) for x, y in L if wb[0] < x < wb[2] and wb[1] < y < wb[3]]
    P, Q = core_points(p, 4) + N(clicks[0]), negs(lab, p > .5, 5) + N(clicks[1]); o = dict(cb=np.array(wb, np.int32), prior=u8(p))
    if P:
        z, a, _ = S.refine(logit(p), P, Q); o["m"] = u8(sig(z)); o["mi"] = a
        z, a, _ = S.refine(z, P, Q); o["m2"] = u8(sig(z)); o["m2i"] = a
    o["s0"] = np.zeros(0, np.float32); return o


def picture(S, im, i, b=None, clicks=((), ())):
    H, W = im.shape[:2]; o, cur, un, st = coarse(S, im, i, b, clicks); fine = cv2.dilate(np.maximum.reduce([o[f"p{PARTS.index(n)}"] for n in ("flipper", "swim fin", "snorkel mask", "snorkel", "hair", "watch", "hand")]), np.ones((9, 9), np.uint8)) > 127; w = windows((cur > .5) | un, st, o["cb"], W, H, fine); o["n"] = len(w); o["v"] = 2
    for k, wb in enumerate(w):
        for a, v in close(S, im, cur, o["cb"], wb, clicks).items(): o[f"w{k}_{a}"] = v
    return o


def src(i, den=True):
    f = WORK / "den" / f"{i:04d}.png"
    return load16(f if den and f.exists() else WORK / "raw" / f"{i:04d}.png")


if __name__ == "__main__" and "parts" in sys.argv:          # re-ask only the parts of finished pictures
    torch.set_num_threads(4); torch.set_flush_denormal(True); S = Sam()
    for i in ([p_.stem for p_ in sorted((WORK / "sam").glob("*.npz")) if p_.stem[:3] != "tmp" and "v" not in np.load(p_).files] if sys.argv[4] == "old" else sys.argv[4].split(",")):
        f = WORK / "sam" / f"{i}.npz"; o = {k: v for k, v in np.load(f).items() if not (k[0] in "ps" and k[1:].isdigit())}; im = load16(WORK / "still.png") if i == "still" else src(int(i)); cb = o["cb"]; S.image(view(im[cb[1]:cb[3], cb[0]:cb[2]])); pt = S.parts(S.text_parts, PARTS)
        for k, n in enumerate(PARTS): o[f"p{k}"] = u8(pt[n][0]); o[f"s{k}"] = np.array(pt[n][1], np.float32)
        o["v"] = 2; np.savez_compressed(f, **o); print(i, {n: (q[1], int((q[0] > .5).sum())) for n, q in pt.items()}, flush=True)
    raise SystemExit
if __name__ == "__main__":
    k, n, th = map(int, sys.argv[1:4]); torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); (WORK / "sam").mkdir(exist_ok=True); C = json.loads((WORK / "clicks.json").read_text()) if (WORK / "clicks.json").exists() else {}
    F = [v if v == "still" else int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else json.loads((WORK / "used.json").read_text()); force = "force" in sys.argv; F = [i for i in F if force or not (WORK / "sam" / f"{i}.npz").exists()][k::n]
    t0 = time.time(); S = Sam(); print("loaded", round(time.time() - t0), len(F), flush=True); t0 = time.time()
    for c, i in enumerate(F):
        im = load16(WORK / "still.png") if i == "still" else src(i); o = picture(S, im, 21 if i == "still" else i, clicks=C.get(str(i), ((), ()))); f = WORK / "sam" / f"tmp{k}.npz"; np.savez_compressed(f, **o); os.replace(f, WORK / "sam" / f"{i}.npz"); e = (time.time() - t0) / (c + 1)
        if c < 3 or c % 10 == 0: print(k, i, "score", round(o["score"], 2), "iou", round(o["iou"], 2), "close-ups", o["n"], [round(float(o.get(f"w{q}_m2i", 0)), 2) for q in range(o["n"])], f"{e:.0f}s each, ETA {e * (len(F) - c - 1) / 60:.0f} min", flush=True)
    print(k, "done", flush=True)
