"""SAM 3.1 detector on the CPU: every picture gets its own pass, prompted by words. Uses sam3/ and checkpoints/sam3.1/ of this repository and nothing else."""
import hashlib, os, re, shutil, sys
from pathlib import Path
import numpy as np, cv2
REPO = Path(__file__).resolve().parents[1]
NOAC = "@@NOAC@@"
RULES = [(r'torch\.autocast\(device_type="cuda", dtype=torch\.bfloat16\)', NOAC), (r'torch\.amp\.autocast\(device_type="cuda", enabled=False\)', NOAC), (r'autocast\(device_type="cuda"', 'autocast(device_type="cpu"'),
         (r'torch\.device\("cuda"\)', 'torch.device("cpu")'), (r'(?<![_\w])device="cuda"', 'device="cpu"'), (r'\.get\("device", "cuda"\)', '.get("device", "cpu")'), (r'f"cuda:\{self\.gpu_id\}"', '"cpu"'),
         (r"\.cuda\(\s*(?:non_blocking\s*=\s*True\s*)?\)", ".cpu()"), (r"\.pin_memory\(\)", ""), (r"pin_memory=True", "pin_memory=False"), (r"torch\.cuda\.get_device_properties\(0\)\.major", "0"),
         (r"torch\.cuda\.current_device\(\)", "0"), (r"torch\.cuda\.empty_cache\(\)", "None"), (r"torch\.cuda\.mem_get_info\(\)", "(0, 0)"), (r"assert data\.is_cuda", "pass"),
         (r"torch\.bfloat16", "torch.float32"), (r"torch\.float16", "torch.float32"), (r"\.half\(\)", ".float()"), (r"@torch\.jit\.script\b", "@(lambda f: f)"),
         (NOAC, 'torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=False)')]

def build(cache=REPO/"work"/"cache"):
    """copy of the upstream package with every CUDA path turned to the CPU (sam3/ itself stays untouched). Run it once before starting parallel workers"""
    up = REPO/"sam3"/"sam3"; h = hashlib.sha1(repr(RULES).encode())
    for p in sorted(up.rglob("*.py")): h.update(p.relative_to(up).as_posix().encode()); h.update(str(p.stat().st_size).encode())
    root = Path(cache)/f"sam3_cpu_{h.hexdigest()[:10]}"; dst = root/"sam3"
    if (root/".done").exists(): return root
    if root.exists(): shutil.rmtree(root)
    shutil.copytree(up, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for py in dst.rglob("*.py"):
        t = n = py.read_text()
        for a, b in RULES: n = re.sub(a, b, n)
        if n != t: py.write_text(n)
    (dst/"model"/"edt.py").write_text('def edt_triton(data):\n    import cv2, numpy as np, torch\n    a = data.detach().cpu().numpy().astype(np.uint8)\n'
                                      '    return torch.from_numpy(np.stack([cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for m in a])).to(data.device)\n')
    (root/".done").write_text("ok\n"); return root

class Detector:
    def __init__(self, threads=2, keep=None): self.threads, self.keep, self.m = threads, keep, None

    def load(self):
        import torch; threads = self.threads; torch.set_num_threads(threads); torch.set_flush_denormal(True); root = build(); sys.path.insert(0, str(root)); self.torch = torch
        import sam3.model_builder as mb
        from sam3.model.data_misc import FindStage
        m = mb.build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cpu", bpe_path=str(root/"sam3/assets/bpe_simple_vocab_16e6.txt.gz"))
        ck = torch.load(REPO/"checkpoints/sam3.1/sam3.1_multiplex.pt", map_location="cpu", weights_only=True, mmap=True); ck = ck.get("model", ck)       # memory-mapped: workers share the weights
        miss, _ = m.load_state_dict({k[9:]: v for k, v in ck.items() if k.startswith("detector.")}, strict=False, assign=True); assert all(".convs.3." in k for k in miss), miss
        self.m, self.stage, self.words = m.eval(), FindStage, {}

    def ask(self, rgb, words):
        """the same question is asked only once: SAM's answers stay in the folder `keep`, so a better rule in mask.py costs minutes for all pictures instead of hours"""
        f = self.keep and Path(self.keep)/(hashlib.sha1(rgb[::37, ::41].tobytes()+repr((rgb.shape, tuple(words))).encode()).hexdigest()[:20]+".npz")
        if f and f.exists(): z = np.load(f); return {w: (z["p|"+w], z["m|"+w].astype(np.float32)/255) for w in words}
        out = {w: (p, np.rint(m*255)/255) for w, (p, m) in self._ask(rgb, words).items()}
        if f: f.parent.mkdir(parents=True, exist_ok=True); t = f"{f}.{os.getpid()}.npz"; np.savez_compressed(t, **{k+"|"+w: v for w, (p, m) in out.items() for k, v in (("p", p), ("m", np.rint(m*255).astype(np.uint8)))}); os.replace(t, f)
        return out

    def _ask(self, rgb, words):
        """rgb = crop, float 0..1 -> {word: (scores, soft masks 288x288)}, best first. Dark pictures are opened by a gamma; bf16 is about 4x faster than float32 and the masks agree
        to IoU .98 and better"""
        if self.m is None: self.load()
        torch = self.torch; n = len(words); g = np.clip(np.log(.42)/np.log(np.clip(np.median(rgb[..., 1]), .02, .9)), .45, 1); x = (np.clip(rgb, 0, 1)**g*255+.5).astype(np.uint8); out = {}
        x = cv2.resize(x, (1008, 1008), interpolation=cv2.INTER_AREA if min(x.shape[:2]) > 1008 else cv2.INTER_CUBIC); x = torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32)/127.5-1)[None]
        with torch.inference_mode():
            key = tuple(words)
            if key not in self.words: self.words[key] = self.m.backbone.forward_text(list(words), device="cpu")
            with torch.autocast("cpu", dtype=torch.bfloat16):
                bo = dict(self.m.backbone.forward_image(x)); bo.update(self.words[key])
                fs = self.stage(img_ids=torch.zeros(n, dtype=torch.long), text_ids=torch.arange(n), input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
                o = self.m.forward_grounding(backbone_out=bo, find_input=fs, geometric_prompt=self.m._get_dummy_prompt(num_prompts=n), find_target=None)
        p = (o["pred_logits"].float().sigmoid()*o["presence_logit_dec"].float().sigmoid().reshape(n, 1, 1)).squeeze(-1); m = o["pred_masks"]
        for j, w in enumerate(words): k = torch.argsort(p[j], descending=True)[:6]; k = k[p[j][k] > .15]; out[w] = p[j][k].numpy(), m[j][k].float().sigmoid().numpy()
        return out
