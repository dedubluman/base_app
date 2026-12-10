"""Shared helpers: bt709-correct ffmpeg frame reader, mask loader, small utils."""
import subprocess, numpy as np, cv2, os
W, H = 1080, 1920
SRC = "/home/user/base_app/inputs/column.mov"
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
def reader(path, step=1, start=0):
    """yield (index, rgb uint8 HxWx3) decoded with explicit bt709 tv->full, every `step`-th frame."""
    vf = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=W * H * 3 * 2)
    i = 0; n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        if i >= start and (i - start) % step == 0: yield i, np.frombuffer(b, np.uint8).reshape(H, W, 3)
        i += 1
    p.stdout.close(); p.wait()
def mask(name, f, d="col/refined", size=(W, H)):
    p = f"/home/user/base_app/{d}/{name}/{f:05d}.png"
    if not os.path.exists(p): return None
    m = cv2.imread(p, 0)
    return m.astype(np.float32) / 255 if m.shape[::-1] == size else cv2.resize(m, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
def lapv(y, sel): return float(cv2.Laplacian(y.astype(np.float32), cv2.CV_32F)[sel].var())
