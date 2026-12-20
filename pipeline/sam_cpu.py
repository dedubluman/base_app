"""SAM 3.1 on CPU (float32 option) built on the repo's CPU port (shades/sam31_cpu.py),
plus a hook that stashes the *low-res mask logits* per frame/object so that we can
upsample logits (not binary masks) ourselves."""
import sys, os, re, shutil
from pathlib import Path
sys.path.insert(0, '/home/user/base_app')
import torch
from shades import sam31_cpu as port

ROOT = Path('/home/user/base_app')
CACHE = ROOT/'work'/'sam_port'

STASH_SRC = '''
_STASH = {}
_DET = {}
'''
def _extra_patch(dst: Path, fp32: bool):
    # 1) logits stash in build_outputs
    f = dst/'model'/'sam3_multiplex_base.py'
    t = f.read_text()
    t = t.replace('\nclass ', STASH_SRC + '\nclass ', 1)
    a = "        existing_masklet_binary = existing_masklet_video_res_masks > 0\n"
    assert a in t
    t = t.replace(a, a + (
        "        for _oid, _lg in zip(existing_masklet_obj_ids, tracker_low_res_masks_global):\n"
        "            _STASH.setdefault(int(frame_idx), {})[int(_oid)] = _lg.detach().float().cpu().numpy()\n"))
    b = "        new_masklet_binary = new_masklet_video_res_masks > 0\n"
    assert b in t
    t = t.replace(b, b + (
        "        for _oid, _lg in zip(new_det_obj_ids, new_det_low_res_masks[:, 0]):\n"
        "            _STASH.setdefault(int(frame_idx), {})[int(_oid)] = _lg.detach().float().cpu().numpy()\n"))
    f2 = dst/'model'/'sam3_multiplex_tracking.py'
    t2 = f2.read_text()
    anchor = "                        refined_score = sam2_scores_local[refined_obj_idx]\n"
    assert anchor in t2
    t2 = t2.replace(anchor, anchor + (
        "                        import sam3.model.sam3_multiplex_base as _mb\n"
        "                        _mb._STASH2.setdefault(int(frame_idx), {})[int(obj_id)] = refined_mask_low_res.detach().float().cpu().numpy()\n"))
    anchor2 = "            if video_res_masks is not None and len(video_res_masks) > 0:\n                video_res_masks = fill_holes_in_mask_scores(\n                    video_res_masks,  # shape (N, 1, H_video, W_video)"
    assert anchor2 in t2
    t2 = t2.replace(anchor2, (
        "            import sam3.model.sam3_multiplex_base as _mb\n"
        "            for _i, _o in enumerate(obj_ids if low_res_masks is not None else []):\n"
        "                if int(_o) == int(obj_id):\n"
        "                    _mb._STASH2.setdefault(int(frame_idx), {})[int(obj_id)] = low_res_masks[_i].reshape(low_res_masks.shape[-2:]).detach().float().cpu().numpy()\n") + anchor2)
    f2.write_text(t2)
    t = t.replace('_DET = {}\n', '_DET = {}\n_STASH2 = {}\n', 1)
    c = '        pred_probs = sam3_image_out["pred_logits"].squeeze(-1).sigmoid()\n'
    assert c in t
    t = t.replace(c, c + (
        "        _DET[int(frame_idx)] = dict(probs=pred_probs.detach().float().cpu().numpy(),"
        " boxes=sam3_image_out['pred_boxes_xyxy'].detach().float().cpu().numpy(),"
        " masks=sam3_image_out['pred_masks'].detach().float().cpu().numpy())\n"))
    f.write_text(t)
    if fp32:
        for py in dst.rglob('*.py'):
            s = py.read_text(); n = s
            # disable CPU autocast (keep everything float32)
            n = re.sub(r'(autocast\(device_type="cpu", dtype=torch\.bfloat16)\)', r'\1, enabled=False)', n)
            n = n.replace('torch.bfloat16', 'torch.float32')
            if n != s: py.write_text(n)

def build_port(fp32=True):
    src = ROOT/'sam3'/'sam3'
    tag = 'fp32' if fp32 else 'bf16'
    root = CACHE/f'sam3_cpu_{tag}_v7'
    if not (root/'.done2').exists():
        if root.exists(): shutil.rmtree(root)
        base = port.build_cpu_port(src, CACHE/f'_base_{tag}')
        shutil.copytree(base/'sam3', root/'sam3')
        _extra_patch(root/'sam3', fp32)
        (root/'.done2').write_text('ok')
    return root

def load(kind='video', fp32=True, max_objects=8):
    torch.set_num_threads(os.cpu_count())
    root = build_port(fp32)
    sys.path.insert(0, str(root))
    import sam3, sam3.model_builder as mb
    ckpt = str(ROOT/'checkpoints/sam3.1/sam3.1_multiplex.pt')
    bpe = str(Path(sam3.__file__).parent/'assets/bpe_simple_vocab_16e6.txt.gz')
    if kind == 'video':
        pred = mb.build_sam3_multiplex_video_predictor(
            checkpoint_path=ckpt, bpe_path=bpe, use_fa3=False, use_rope_real=False,
            async_loading_frames=False, max_num_objects=max_objects)
        import inspect
        pred.model.batched_grounding_batch_size = 1
        orig = pred.model.init_state
        acc = set(inspect.signature(orig).parameters)
        pred.model.init_state = lambda **kw: orig(**{k: v for k, v in kw.items() if k in acc})
        return _memo_trunk(pred)
    raise ValueError(kind)

def stash2():
    import sam3.model.sam3_multiplex_base as b
    return b._STASH2

def _memo_trunk(pred):
    """Memoize the (expensive) ViT trunk output by input hash, in RAM + disk, so that repeated
    sessions on the same frames (other concepts, QA re-prompts) do not recompute the backbone."""
    import hashlib, numpy as np
    d = ROOT/'work'/'trunk_cache'; d.mkdir(parents=True, exist_ok=True)
    trunk = pred.model.detector.backbone.vision_backbone.trunk
    orig = trunk.forward; ram = {}
    def fwd(x, *a, **k):
        arr = np.ascontiguousarray(x.detach().numpy().ravel()[::11])
        key = hashlib.blake2b(arr.tobytes() + str(tuple(x.shape)).encode(), digest_size=12).hexdigest()
        if key in ram: return ram[key]
        f = d/f'{key}.pt'
        if f.exists():
            out = torch.load(f, weights_only=False)
        else:
            out = orig(x, *a, **k); torch.save(out, f)
        return out
    trunk.forward = fwd
    return pred

def stash():
    import sam3.model.sam3_multiplex_base as b
    return b._STASH

def det():
    import sam3.model.sam3_multiplex_base as b
    return b._DET
