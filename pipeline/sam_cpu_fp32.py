"""float32-only CPU port of SAM 3.1 (multiplex video predictor).

Derived from shades/sam31_cpu.py, but with every bf16/fp16 path switched to
float32 and autocast disabled (task constraint: device="cpu", float32; no CUDA,
bf16, flash-attention or xformers code paths). The upstream clone in sam3/ is
not modified; a patched copy is generated under work/cache.
"""
from __future__ import annotations
import hashlib, re, shutil, sys
from pathlib import Path

_TOKEN = "@@NOAC@@"
_RULES = [
    # autocast is kept as an explicit no-op (enabled=False) so decorators/with-blocks still work
    (r'torch\.autocast\(device_type="cuda", dtype=torch\.bfloat16\)', _TOKEN),
    (r'torch\.amp\.autocast\(device_type="cuda", enabled=False\)', _TOKEN),
    (r'autocast\(device_type="cuda"', 'autocast(device_type="cpu"'),
    (r'torch\.device\("cuda"\)', 'torch.device("cpu")'),
    (r'(?<![_\w])device="cuda"', 'device="cpu"'),
    (r'\.get\("device", "cuda"\)', '.get("device", "cpu")'),
    (r'f"cuda:\{self\.gpu_id\}"', '"cpu"'),
    (r"\.cuda\(\s*(?:non_blocking\s*=\s*True\s*)?\)", ".cpu()"),
    (r"\.pin_memory\(\)", ""),
    (r"pin_memory=True", "pin_memory=False"),
    (r"torch\.cuda\.get_device_properties\(0\)\.major", "0"),
    (r"torch\.cuda\.current_device\(\)", "0"),
    (r"torch\.cuda\.empty_cache\(\)", "None"),
    (r"torch\.cuda\.mem_get_info\(\)", "(0, 0)"),
    (r"assert data\.is_cuda", "pass"),
    # reduced precision -> float32
    (r"torch\.bfloat16", "torch.float32"),
    (r"torch\.float16", "torch.float32"),
    (r"\.half\(\)", ".float()"),
    (r"@torch\.jit\.script\b", "@(lambda f: f)"),          # torch.jit.script no longer exists in current torch
    (_TOKEN, 'torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=False)'),
]


def _fingerprint(pkg: Path) -> str:
    h = hashlib.sha1(repr(_RULES).encode())
    for p in sorted(pkg.rglob("*.py")):
        h.update(p.relative_to(pkg).as_posix().encode()); h.update(str(p.stat().st_mtime_ns).encode())
    return h.hexdigest()[:10]


def build(upstream_pkg: Path, cache: Path) -> Path:
    root = cache / f"sam3_fp32_cpu_{_fingerprint(upstream_pkg)}"
    dst = root / "sam3"
    if (root / ".done").exists():
        return root
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(upstream_pkg, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for py in dst.rglob("*.py"):
        t = py.read_text(); n = t
        for pat, rep in _RULES:
            n = re.sub(pat, rep, n)
        if n != t:
            py.write_text(n)
    (dst / "model" / "edt.py").write_text(
        '"""CPU port: OpenCV replacement for the Triton EDT kernel."""\n\n\n'
        "def edt_triton(data):\n    import cv2, numpy as np, torch\n"
        "    arr = data.detach().cpu().numpy().astype(np.uint8)\n"
        "    out = np.stack([cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for m in arr])\n"
        "    return torch.from_numpy(out).to(data.device)\n")
    (root / ".done").write_text("ok\n")
    return root


def load_predictor(repo: Path, max_num_objects: int = 4, detector_batch: int = 1):
    import inspect, torch
    torch.set_default_dtype(torch.float32)
    assert "sam3" not in sys.modules
    root = build(repo / "sam3" / "sam3", repo / "work" / "cache")
    sys.path.insert(0, str(root))
    import sam3.model_builder as mb
    import sam3
    pred = mb.build_sam3_multiplex_video_predictor(
        checkpoint_path=str(repo / "checkpoints/sam3.1/sam3.1_multiplex.pt"),
        bpe_path=str(Path(sam3.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz"),
        use_fa3=False, use_rope_real=False, async_loading_frames=False,
        max_num_objects=max_num_objects, compile=False, warm_up=False)
    pred.model.batched_grounding_batch_size = detector_batch
    orig = pred.model.init_state
    acc = set(inspect.signature(orig).parameters)
    pred.model.init_state = lambda **kw: orig(**{k: v for k, v in kw.items() if k in acc})
    return pred
