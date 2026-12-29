"""SAM 3.1 on every used picture (CPU, float32). Class Sam adapted from dive/sam.py. Nothing is copied from a neighbour.
python -m shell.sam k n threads [frames] [force]   -> work/sam/IIII.npz"""
import sys, json, time, os
import torch
from shell.base import *
from shell.sam_cpu_fp32 import build
GAMMA = .55
_lin = torch._C._nn.linear
def _linear(x, w, b=None): return _lin(x.reshape(-1, x.shape[-1]), w, b).reshape(*x.shape[:-1], w.shape[0])      # folded: matmul copies the weight 5184x for (seq, batch, C) inputs
torch.nn.functional.linear = _linear
TEXT1 = ["seashell", "rock"]
TEXT2 = ["seashell", "shell opening", "smooth inner surface of a shell", "brown edge", "rough crust"]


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
        for q in (self.m, self.iconvs, self.pe, self.dec): q.requires_grad_(False)          # otherwise matmul expands every weight 5184x (3x slower)
        self.trunk = None; vb.trunk.register_forward_hook(lambda mod, inp, out: setattr(self, "trunk", out))
        with torch.inference_mode():
            self.text1 = m.backbone.forward_text(TEXT1, device="cpu"); self.text2 = m.backbone.forward_text(TEXT2, device="cpu")

    @torch.inference_mode()
    def image(self, im, text=True):
        """im: uint8 HxWx3 RGB crop, squashed to the native 1008x1008"""
        h, w = im.shape[:2]; x = cv2.resize(im, (1008, 1008), interpolation=cv2.INTER_AREA if min(h, w) > 1008 else cv2.INTER_CUBIC)
        x = torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)[None]
        with torch.autocast("cpu", dtype=torch.bfloat16):      # AMX: 4x faster, mask IoU to float32 = .9993
            self.bb = self.m.backbone.forward_image(x) if text else self.m.backbone.vision_backbone.trunk(x)      # close-ups only need the trunk
        fl = lambda v: v.float() if torch.is_tensor(v) and v.is_floating_point() else [fl(q) for q in v] if isinstance(v, (list, tuple)) else {k: fl(q) for k, q in v.items()} if isinstance(v, dict) else v
        self.bb = fl(self.bb); t = self.trunk[-1] if isinstance(self.trunk, (list, tuple)) else self.trunk; t = getattr(t, "tensors", t).float()
        f = [c(t) for c in self.iconvs]; self.hr = [self.dec.conv_s0(f[0]), self.dec.conv_s1(f[1])]; self.pix = f[2] + self.nomem

    @torch.inference_mode()
    def _ground(self, text_out, n, box=None):
        bo = dict(self.bb); bo.update(text_out); gp = self.m._get_dummy_prompt(num_prompts=n)
        if box is not None:
            x0, y0, x1, y1 = box; gp.append_boxes(torch.tensor([[[(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]]], dtype=torch.float32), torch.ones(1, 1, dtype=torch.bool))
        fs = self.FS(img_ids=torch.zeros(n, dtype=torch.long), text_ids=torch.arange(n), input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
        with torch.autocast("cpu", dtype=torch.bfloat16): o = self.m.forward_grounding(backbone_out=bo, find_input=fs, geometric_prompt=gp, find_target=None)
        o = {k: o[k].float() for k in ("pred_logits", "presence_logit_dec", "pred_masks")}; p = (o["pred_logits"].sigmoid() * o["presence_logit_dec"].sigmoid().reshape(n, 1, 1)).squeeze(-1)
        return p, o["pred_masks"]                             # (n, Q), (n, Q, 288, 288) logits

    @torch.inference_mode()
    def refine(self, logits, pos, neg, box=None, multi=False):
        pts = [q for q in pos + neg]; lab = [1] * len(pos) + [0] * len(neg)
        if box is not None: pts += [box[:2], box[2:]]; lab += [2, 3]
        c = torch.tensor([[[x * 1008, y * 1008] for x, y in pts]], dtype=torch.float32); l = torch.tensor([lab], dtype=torch.int32)
        mp = None if logits is None else torch.from_numpy(np.clip(logits, -10, 10)).float()[None, None]
        sp, de = self.pe(points=(c, l), boxes=None, masks=mp)
        m, iou, _, obj = self.dec(image_embeddings=self.pix, image_pe=self.pe.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=multi, repeat_image=False, high_res_features=self.hr)
        if multi: return m[0].numpy(), iou[0].numpy(), float(obj[0, 0])
        return m[0, 0].numpy(), float(iou[0, 0]), float(obj[0, 0])


view = lambda c: (np.clip(c, 0, 1) ** GAMMA * 255 + .5).astype(np.uint8)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
q8 = lambda z: np.clip(np.rint(z * 8), -127, 127).astype(np.int8)          # logits, 1/8 steps
E3, E7 = np.ones((3, 3), np.uint8), np.ones((7, 7), np.uint8)
_r = np.r_[0, np.cumsum(np.load(WORK / "motion.npy")[:, 2])]


def deep(m, n, rmin=1.5, sep=2.5):
    """n click points deep inside a 288 mask (normalised coordinates)"""
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1].copy(); P = []
    for _ in range(n):
        y, x = np.unravel_index(int(d.argmax()), d.shape)
        if d[y, x] < rmin: break
        P.append(((x + .5) / 288, (y + .5) / 288)); cv2.circle(d, (int(x), int(y)), int(max(sep * d[y, x], 10)), 0, -1)
    return P


def pick(p, m, ok, min_p=.05):
    """best instance that satisfies ok(mask) -> logits, score"""
    for q in torch.argsort(-p).tolist()[:12]:
        if float(p[q]) < min_p: break
        z = m[q].numpy()
        if (z > 0).sum() > 12 and ok(z > 0): return z, float(p[q])
    return None, 0.


def picture(S, i, scale=1.3, clicks=None):
    """clicks: {"pos": [...], "neg": [...]} for the shell, in source px"""
    x = den(i); ox, oy = origin(i); cx, cy, bw, bh = track()[i]; cx, cy = cx - ox, cy - oy; o = {}; clicks = clicks or {}
    # pass 1: 1792 px window: rough shell and the host rock
    y0 = int(np.clip(cy - CW / 2, 0, CH - CW)); S.image(view(x[y0:y0 + CW])); u = CW / 288; bx, by = int(cx / u), int((cy - y0) / u); p, m = S._ground(S.text1, 2); near = np.zeros((288, 288), np.uint8); cv2.circle(near, (bx, by), int(max(.5 * max(bw, bh) / u, 4)), 1, -1)
    A = bw * bh / u / u; sh, s1 = pick(p[0], m[0], lambda q: (q & (near > 0)).sum() > .15 * q.sum() and .5 * A < q.sum() < 5 * A)
    if sh is None: mm, iou, _ = S.refine(None, [(cx / CW, (cy - y0) / CW)], [], multi=True); a = [abs(np.log(max((q > 0).sum(), 1) / (1.6 * A))) for q in mm]; sh = mm[int(np.argmin(a))]
    # largest connected part
    n, lab, st, _2 = cv2.connectedComponentsWithStats((sh > 0).astype(np.uint8)); shb = lab == (1 + st[1:, 4].argmax()) if n > 1 else near > 0; ys, xs = np.nonzero(shb); b = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) * u + [0, y0, 0, y0]
    k = int(np.clip(.25 * np.sqrt(shb.sum()), 4, 14)); ring = (cv2.dilate(shb.astype(np.uint8), np.ones((2 * k + 1,) * 2, np.uint8)) > 0) & ~(cv2.dilate(shb.astype(np.uint8), E3) > 0)
    rk, s2 = pick(p[1], m[1], lambda q: (q & ring).sum() > .55 * ring.sum() and q.sum() > 2.5 * shb.sum()); lab1 = cv2.cvtColor(cv2.resize(x[y0:y0 + CW], (288, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
    if rk is None: P = deep(ring, 4, 1.); mm, iou, _ = S.refine(None, P, [], multi=True); c = [((q > 0) & ring).sum() / ring.sum() * ((q > 0).sum() > 2.5 * shb.sum()) * ((q > 0).mean() < .6) for q in mm]; rk = mm[int(np.argmax(c))]; s2 = -float(max(c))
    far = ~(cv2.dilate((rk > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate((rk > 0).astype(np.uint8), np.ones((45, 45), np.uint8)) > 0); r2, ri, _ = S.refine(rk, deep((rk > 0) & ~shb, 4, 2.), deep(far, 4, 2.)); a, c = r2 > 0, rk > 0; ag = float((a & c).sum() / max((a | c).sum(), 1))
    o.update(rock=q8(rk), rock2=q8(r2), y0=y0, rough=q8(sh), info1=np.array([s1, s2, ri, ag]))
    # pass 2: close-up
    sd = int(round(scale * max(b[2] - b[0], b[3] - b[1]))); X0 = int(np.clip((b[0] + b[2] - sd) / 2, 0, max(CW - sd, 0))); Y0 = int(np.clip((b[1] + b[3] - sd) / 2, 0, max(CH - sd, 0))); cl = x[Y0:Y0 + sd, X0:X0 + sd]; hh, ww = cl.shape[:2]; S.image(view(cl)); p, m = S._ground(S.text2, len(TEXT2)); C = lambda L: [((a - ox - X0) / ww, (b_ - oy - Y0) / hh) for a, b_ in L]
    g = (np.arange(288) + .5) / 288; pr = cv2.remap(sh.astype(np.float32), np.tile(((X0 + g * ww) / u - .5).astype(np.float32), (288, 1)), np.tile(((Y0 + g * hh - y0) / u - .5).astype(np.float32)[:, None], (1, 288)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0
    iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1); t0, c0 = pick(p[0], m[0], lambda q: iou(q, pr) > .5); base = t0 if t0 is not None else np.where(pr, 4., -4.)
    un = base > 0; dl = cv2.dilate(un.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0; Lb = cv2.cvtColor(cv2.resize(cl, (288, 288), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
    pos = deep(un, 4) + C(clicks.get("pos", [])); neg = deep(~dl, 5) + C(clicks.get("neg", [])); z, i2, _ = S.refine(base, pos, neg); sb = (z > 0) if iou(z > 0, un) > .8 else un
    # bowl
    c = ((cx - X0) / ww * 288, (cy - Y0) / hh * 288); aS = sb.sum(); inb = lambda q: q[int(np.clip(c[1], 0, 287)), int(np.clip(c[0], 0, 287))] and .12 * aS < q.sum() < .62 * aS and (q & sb).sum() > .9 * q.sum(); B = [pick(p[k], m[k], inb, .1) for k in (1, 2)]
    bz, bs = max(B, key=lambda v: v[1])
    if bz is None:
        mm, io, _ = S.refine(None, [(c[0] / 288, c[1] / 288)], deep(~dl, 2), multi=True); q = [(k, abs(np.log(max((v > 0).sum(), 1) / (.38 * aS)))) for k, v in enumerate(mm)]; k = min(q, key=lambda v: v[1])[0]; bz, bs = mm[k], -float(io[k])
    bb = bz > 0; mo = cv2.moments(bb.astype(np.uint8), True); bc = np.array([mo["m10"], mo["m01"]]) / max(mo["m00"], 1)
    # canal axis: farthest shell point from the bowl, near the direction expected from the measured roll; then the aperture click
    ys, xs = np.nonzero(sb); d = np.stack([xs, ys], 1) - bc; an = np.degrees(np.arctan2(d[:, 1], d[:, 0])); ea = 101. + _r[i] - _r[229]; dv = (an - ea + 180) % 360 - 180; R = np.hypot(d[:, 0], d[:, 1]) * np.exp(-(dv / 60) ** 2); far = d[R > .93 * R.max()].mean(0); th = np.radians(15); ap = bc + .62 * (np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ far)
    free = sb & ~(cv2.dilate(bb.astype(np.uint8), E3) > 0); yy, xx = np.mgrid[:288, :288]; ls = .3 * np.hypot(*far); cand = cv2.GaussianBlur(Lb[..., 0], (0, 0), 2) * np.exp(-((xx - ap[0]) ** 2 + (yy - ap[1]) ** 2) / (2 * ls * ls)) * (cv2.erode(free.astype(np.uint8), E3) > 0); ay, ax = np.unravel_index(int(cand.argmax()), cand.shape); tip = bc + .86 * far
    opp = sb & (cv2.dilate(bb.astype(np.uint8), E7) == 0) & (((xx - bc[0]) * far[0] + (yy - bc[1]) * far[1]) < .35 * (far @ far)); nn = [tuple((bc + .5) / 288), tuple((tip + .5) / 288)] + deep(opp, 1)
    mm, io, _ = S.refine(None, [((ax + .5) / 288, (ay + .5) / 288)], nn, multi=True); q = [(k, float(io[k])) for k in range(len(mm)) if .008 * aS < (mm[k] > 0).sum() < .16 * aS]; k = max(q, key=lambda v: v[1])[0] if q else int(np.argmin([(v > 0).sum() for v in mm])); az, as_ = mm[k], float(io[k])
    rm, rs = pick(p[3], m[3], lambda q: (q & sb).sum() > .8 * q.sum() and q.sum() < .4 * aS, .1); cr, cs = pick(p[4], m[4], lambda q: (q & sb).sum() > .8 * q.sum() and .1 * aS < q.sum() < .85 * aS, .1); nil = np.full((288, 288), -15., np.float32)
    o.update(win=np.array([X0, Y0, ww, hh]), shell=q8(base), shell2=q8(z), bowl=q8(bz), aper=q8(az), rim=q8(rm if rm is not None else nil), crust=q8(cr if cr is not None else nil), axis=far, bc=bc, info2=np.array([c0, i2, iou(z > 0, un), bs, as_, rs, cs]), org=np.array([ox, oy])); return o


if __name__ == "__main__":
    k, n, th = map(int, sys.argv[1:4]); torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); (WORK / "sam").mkdir(exist_ok=True); force = "force" in sys.argv
    F = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 and sys.argv[4] != "all" else used(); F = [i for i in F if force or not (WORK / f"sam/{i:04d}.npz").exists()][k::n]; S = Sam(); t0 = time.time(); print("loaded", len(F), flush=True)
    for c, i in enumerate(F):
        o = picture(S, i); f = WORK / f"sam/tmp{k}.npz"; np.savez_compressed(f, **o); f.rename(WORK / f"sam/{i:04d}.npz"); e = (time.time() - t0) / (c + 1)
        if len(F) < 9 or c % 20 == 0:
            a = lambda q: int((o[q] > 0).sum()); print(i, "rock/shell scores", np.round(o["info1"], 2), "close", np.round(o["info2"], 2), "win", o["win"], "areas", {q: a(q) for q in ("rock", "shell", "shell2", "bowl", "aper", "rim", "crust")}, "axis", int(np.degrees(np.arctan2(o["axis"][1], o["axis"][0]))), f"{e:.1f}s ETA {e * (len(F) - c - 1) / 60:.0f} min", flush=True)
    print("done", flush=True)
