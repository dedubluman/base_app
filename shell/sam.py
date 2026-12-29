"""SAM 3.1 on every used picture (CPU, float32). Class Sam adapted from dive/sam.py. Nothing is copied from a neighbour.
python -m shell.sam k n threads [frames] [force]   -> work/sam/IIII.npz"""
import sys, json, time, os
import torch
from shell.base import *
from shell.sam_cpu_fp32 import build
GAMMA = .55
TEXT1 = ["seashell", "rock"]
TEXT2 = ["seashell", "smooth inner surface of a shell"]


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
            self.text1 = m.backbone.forward_text(TEXT1, device="cpu"); self.text2 = m.backbone.forward_text(TEXT2, device="cpu")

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
    def refine(self, logits, pos, neg, box=None, multi=False):
        pts = [q for q in pos + neg]; lab = [1] * len(pos) + [0] * len(neg)
        if box is not None: pts += [box[:2], box[2:]]; lab += [2, 3]
        c = torch.tensor([[[x * 1008, y * 1008] for x, y in pts]], dtype=torch.float32); l = torch.tensor([lab], dtype=torch.int32)
        mp = None if logits is None else torch.from_numpy(np.clip(logits, -10, 10)).float()[None, None]
        sp, de = self.pe(points=(c, l), boxes=None, masks=mp)
        m, iou, _, obj = self.dec(image_embeddings=self.pix, image_pe=self.pe.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=multi, repeat_image=False, high_res_features=self.hr)
        if multi: return m[0].numpy(), iou[0].numpy(), float(obj[0, 0])
        return m[0, 0].numpy(), float(iou[0, 0]), float(obj[0, 0])
