"""MatAnyone 2 (official code + weights from the authors' Hugging Face repos) on CPU, float32.

GitHub is not reachable from this sandbox, so the code comes from the HF space PeiqingYang/MatAnyone
(package `matanyone2/`) and the weights from the HF model repo PeiqingYang/MatAnyone2 (work/matanyone_space,
work/matanyone2_weights). The stock code enables torch autocast on CPU (bf16); it is replaced here by a no-op so
the run is plain float32 (task constraint).
"""
import sys, itertools, contextlib
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "work" / "matanyone_space"
WEIGHTS = REPO / "work" / "matanyone2_weights"
sys.path.insert(0, str(CODE))

import matanyone2.utils.device as _dev          # patch BEFORE the other matanyone2 modules import these names


def _no_autocast(enabled=True):
    def deco(fn):
        return fn
    return deco


@contextlib.contextmanager
def _no_autocast_ctx(enabled=True):
    yield


_dev.get_default_device = lambda: torch.device("cpu")
_dev.safe_autocast_decorator = _no_autocast
_dev.safe_autocast = _no_autocast_ctx

from matanyone2.model.matanyone2 import MatAnyone2           # noqa: E402
from matanyone2.inference.inference_core import InferenceCore  # noqa: E402


def load(max_internal_size=-1):
    torch.set_default_dtype(torch.float32)
    net = MatAnyone2.from_pretrained(str(WEIGHTS))
    net = net.float().to("cpu").eval()
    if max_internal_size is not None:
        net.cfg.max_internal_size = max_internal_size
    return InferenceCore(net, cfg=net.cfg, device="cpu")


def fresh(core):
    """a new inference state (empty memory) on the same network: every run starts from its own key, whatever size the last run had"""
    return InferenceCore(core.network, cfg=core.network.cfg, device="cpu")


@torch.inference_mode()
def run(core, frames, seed_mask, n_warmup=10, r_erode=0, r_dilate=0, on_frame=None):
    """frames: iterable of HxWx3 uint8 RGB (first frame = seed frame); seed_mask: HxW uint8 0/255.
    on_frame(k, alpha_u8) is called for every frame k = 0..n-1 (the warm-up repeats of frame 0 are not emitted)."""
    import cv2
    m = seed_mask.astype(np.float32)
    if r_dilate > 0:
        m = cv2.dilate((m != 0).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_dilate, r_dilate))) * 255
    if r_erode > 0:
        m = cv2.erode((m == 255).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_erode, r_erode))) * 255
    mask = torch.from_numpy(m)
    it = iter(frames)
    first = next(it)
    it = itertools.chain(itertools.repeat(first, n_warmup + 1), it)
    for ti, fr in enumerate(it):
        image = torch.from_numpy(np.ascontiguousarray(fr)).permute(2, 0, 1).float() / 255
        if ti == 0:
            core.step(image, mask, objects=[1])                 # encode the seed mask
            prob = core.step(image, first_frame_pred=True)      # clear past memory for the warm-up frames
        elif ti <= n_warmup:
            prob = core.step(image, first_frame_pred=True)
        else:
            prob = core.step(image)
        pha = core.output_prob_to_mask(prob)
        if ti > n_warmup - 1:
            k = ti - n_warmup
            on_frame(k, (pha.float().cpu().numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8))
