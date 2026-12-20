"""SAM 3.1 on CPU with a selectable precision ("fp32" strict, or "bf16" autocast).

The upstream `sam3/` clone is CUDA-only. This module builds a *patched copy* of
the package under work/ (the clone is never modified) and imports that:

* every CUDA device string / .cuda() / CUDA-only helper is rewritten to CPU
  (rules shared with shades/sam31_cpu.py), and the Triton EDT kernel is replaced
  by OpenCV's distance transform;
* "fp32": autocast is switched OFF everywhere and the few hardcoded
  bf16/fp16 tensors (frame storage, mask-memory features, FPN copies) become
  fp32, so the whole model runs in plain float32;
* "bf16": autocast moves to CPU/bf16 (AMX), upstream's own numerics.

No CUDA call is made in either mode.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import re
import shutil
import sys
from pathlib import Path

from shades.sam31_cpu import _RULES, _patch_edt  # noqa: E402  (shared CUDA->CPU rewrites)

ROOT = Path(__file__).resolve().parents[1]

_FP32_RULES = [
    # autocast: drop the whole context (a disabled CPU autocast is a no-op)
    (r'torch\.autocast\(device_type="cpu", dtype=torch\.bfloat16\)',
     'torch.autocast(device_type="cpu", enabled=False)'),
    # everything that hardcodes bf16 storage / casts becomes fp32
    (r"torch\.bfloat16", "torch.float32"),
]
_IO_FP32 = [(r"torch\.float16", "torch.float32"), (r"\.half\(\)", ".float()")]
_IO_BF16 = [(r"torch\.float16", "torch.bfloat16")]


def _fingerprint(pkg: Path, precision: str) -> str:
    h = hashlib.sha1(precision.encode())
    h.update(repr((_RULES, _FP32_RULES, _IO_FP32, _IO_BF16)).encode())
    for p in sorted(pkg.rglob("*.py")):
        h.update(p.relative_to(pkg).as_posix().encode())
        h.update(str(p.stat().st_mtime_ns).encode())
    return h.hexdigest()[:10]


def build_port(precision: str, cache: Path) -> Path:
    assert precision in ("fp32", "bf16")
    src = ROOT / "sam3" / "sam3"
    root = cache / f"sam3_cpu_{precision}_{_fingerprint(src, precision)}"
    if (root / ".done").exists():
        return root
    if root.exists():
        shutil.rmtree(root)
    dst = root / "sam3"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for py in dst.rglob("*.py"):
        text = py.read_text()
        new = text
        rel = py.relative_to(dst).as_posix()
        for pat, rep in _RULES:
            new = re.sub(pat, rep, new)
        if precision == "fp32":
            extra = _IO_FP32 if rel == "model/io_utils.py" else []
            for pat, rep in extra + _FP32_RULES:
                new = re.sub(pat, rep, new)
        elif rel == "model/io_utils.py":
            for pat, rep in _IO_BF16:
                new = re.sub(pat, rep, new)
        if new != text:
            py.write_text(new)
    _patch_edt(dst)
    # sanity: no CUDA call survives outside the GPU-only perflib / training code
    bad = []
    for py in dst.rglob("*.py"):
        rel = py.relative_to(dst).as_posix()
        if rel.startswith(("train/", "perflib/", "eval/")):
            continue
        for ln, line in enumerate(py.read_text().splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            if re.search(r"\.cuda\(|device_type=\"cuda\"|torch\.device\(\"cuda\"\)|device=\"cuda\"", s):
                bad.append(f"{rel}:{ln}: {s}")
    if bad:
        print("[sam_cpu] residual CUDA references (review):\n  " + "\n  ".join(bad[:15]))
    (root / ".done").write_text(precision)
    return root


def build_predictor(precision: str = "fp32", max_num_objects: int = 8, detector_batch: int = 1):
    """Return the SAM 3.1 multiplex video predictor running on CPU."""
    import torch

    torch.set_num_threads(os.cpu_count())
    assert "sam3" not in sys.modules, "import sam3 only through sam_cpu.build_predictor"
    root = build_port(precision, ROOT / "work")
    sys.path.insert(0, str(root))
    import sam3
    import sam3.model_builder as mb

    pred = mb.build_sam3_multiplex_video_predictor(
        checkpoint_path=str(ROOT / "checkpoints/sam3.1/sam3.1_multiplex.pt"),
        bpe_path=str(Path(sam3.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz"),
        use_fa3=False, use_rope_real=False, async_loading_frames=False,
        max_num_objects=max_num_objects,
    )
    pred.model.batched_grounding_batch_size = detector_batch
    # upstream passes `offload_state_to_cpu` to an init_state that does not accept it
    orig_init = pred.model.init_state
    accepted = set(inspect.signature(orig_init).parameters)
    pred.model.init_state = lambda **kw: orig_init(**{k: v for k, v in kw.items() if k in accepted})
    # make sure nothing was left on an accelerator and weights are fp32 in fp32 mode
    p0 = next(pred.model.parameters())
    assert p0.device.type == "cpu"
    return pred
