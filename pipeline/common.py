"""Shared helpers for the dive grade pipeline. All intermediates live in work/."""
import os, sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path('/home/user/base_app')
WORK = ROOT/'work'
SRC = WORK/'src'      # decoded frames, uint16 RGB (full-res, from 8-bit source via 16-bit swscale)
DN = WORK/'dn'        # denoised frames, uint16 RGB
N = 75; W = 3840; H = 3360
cv2.setNumThreads(os.cpu_count())

def load_u16(p, mmap=False):
    return np.load(p, mmap_mode='r' if mmap else None)

def to_f32(a):
    return a.astype(np.float32) * (1.0/65535.0)

def to_u16(f):
    return np.clip(f*65535.0+0.5, 0, 65535).astype(np.uint16)

def load_src(i): return to_f32(np.load(SRC/f'{i:03d}.npy'))
def load_dn(i): return to_f32(np.load(DN/f'{i:03d}.npy'))

def save_json(p, o): Path(p).write_text(json.dumps(o, indent=1))
def load_json(p): return json.loads(Path(p).read_text())

def srgb_to_lab(rgb):
    """rgb float32 [0,1] (BT.709/sRGB-encoded) -> CIE Lab (D65)."""
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2Lab)

def lab_to_srgb(lab):
    return cv2.cvtColor(np.ascontiguousarray(lab, dtype=np.float32), cv2.COLOR_Lab2RGB)
