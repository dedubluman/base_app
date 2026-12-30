"""Shared paths, IO, decode. Frame numbers i = brief's proxy numbering (0..494)."""
import os, json, subprocess
from pathlib import Path
import numpy as np, cv2
REPO = Path(__file__).resolve().parents[1]
SC = Path(os.environ.get("SHELL_WORK", "/tmp/claude-0/s/103937854484/scratchpad"))
WORK = SC / "work"; WORK.mkdir(exist_ok=True); SRC = SC / "dl/src.mov"; UP = Path("/root/.claude/uploads/d664e05d-f261-522b-a442-9f0494670647")
RAW_FILES = {"A": UP / "31edbc9b-image.jpg", "B": UP / "9b04f92d-image.jpg"}; REF_FILES = {"A": UP / "ba1f7bec-image.jpg", "B": UP / "c45fabf2-image.jpg"}
AB = {"A": 183, "B": 229}; W, H = 3840, 3360; CW, CH = 1792, 2720; PRE = 38         # PRE: undisplayed frames before proxy frame 0 in the file
OW, OH = 1080, 1920; FPS = 60000 / 1001; TAG = os.environ.get("SHELL_TAG", "2")      # data of version 2: grd2, grdw2, syn2; SHELL_TAG= rebuilds version 1
def read(i0, n, w=W, h=H, fmt="rgb48le", vf=""):
    """yield n frames from proxy frame i0; full-range BT.709 matrix -> full-range R'G'B'"""
    dt = np.uint16 if "48" in fmt else np.uint8; nb = w * h * 3 * dt().nbytes
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-ignore_editlist", "1", "-ss", f"{(i0 + PRE - .5) / FPS:.5f}", "-i", str(SRC), "-an", "-fps_mode", "passthrough", "-frames:v", str(n), "-vf",
        f"scale={w}:{h}:flags={'area' if w < W else 'bicubic'}+accurate_rnd+full_chroma_int+full_chroma_inp:in_range=full:out_range=full:in_color_matrix=bt709,format={fmt}", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=nb)
    for _ in range(n):
        b = p.stdout.read(nb)
        if len(b) < nb: break
        yield np.frombuffer(b, dt).reshape(h, w, 3)
    p.stdout.close(); p.wait()
def used():
    from shell.timemap import build
    u = build()[0]; return sorted(set(np.floor(u).astype(int)) | set(np.ceil(u).astype(int)) | set(AB.values()))
def track(): return np.load(WORK / "track.npy")       # per frame: cx, cy, w, h of the bright inner shell (source px)
def origin(i):
    cx, cy = track()[i, :2]; return int(np.clip(cx - CW / 2, 0, W - CW)) // 2 * 2, int(np.clip(cy - 1300, 0, H - CH)) // 2 * 2
def f16(a): return a.astype(np.float32) / 65535
def u16(a): return (np.clip(a, 0, 1) * 65535 + .5).astype(np.uint16)
def den(i): return f16(np.load(WORK / f"den/{i:04d}.npy"))
def luma(x): return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722
def blur(x, s): return cv2.GaussianBlur(x, (0, 0), s)
def box(x, r): return cv2.boxFilter(x, -1, (2 * r + 1,) * 2, borderType=cv2.BORDER_REFLECT)
def guided(I, p, r, eps):
    mI = box(I, r); vI = box(I * I, r) - mI * mI; mp = box(p, r); a = (box(I * p, r) - mI * mp) / (vI + eps); b = mp - a * mI; return box(a, r) * I + box(b, r)
