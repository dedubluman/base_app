"""Steps 8-9: mask-weighted L* unsharp, float RGB -> BT.709 limited-range YCbCr 4:2:0 with triangular dither (float32 maths,
8-bit quantisation only here), piped into ffmpeg libx264 (slow, CRF 16, High, 30 fps, BT.709 tags, no audio, faststart)."""
import sys, subprocess, time, json
sys.path.insert(0, '/home/user/base_app/pipeline')
import numpy as np, cv2
from common import WORK, ROOT, load_json, srgb_to_lab, lab_to_srgb
SL = WORK/'slow'
OW, OH = 1080, 1920

def sharpen(rgb, w, sigma=1.0, amount=0.65, tau=4.0):
    """Unsharp on L* only. Detail is soft-limited (tanh, tau in L* units) so strong edges get no halo; weight w (0..1) selects
    diver/columns, water gets ~none."""
    lab = srgb_to_lab(rgb); L = lab[..., 0]
    d = L - cv2.GaussianBlur(L, (0, 0), sigma)
    d = tau*np.tanh(d/tau)
    wsm = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.5)
    lab2 = lab.copy(); lab2[..., 0] = np.clip(L + amount*wsm*d, 0, 100)
    return np.clip(rgb + (lab_to_srgb(lab2) - lab_to_srgb(lab)), 0, 1)       # difference form cancels Lab round-trip error

def to_yuv420(rgb, rng):
    """rgb float32 [0,1] (BT.709 gamma-encoded) -> (Y, U, V) uint8 planes, limited range, TPDF dither (+-1 LSB half-width... scaled by 'dith')."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2126*r + 0.7152*g + 0.0722*b
    cb = (b - y)/1.8556; cr = (r - y)/1.5748
    Y = 16 + 219*y; U = 128 + 224*cb; V = 128 + 224*cr
    # chroma siting 'left' (MPEG-2 default for yuv420p): horizontal [1 2 1]/4 centred on even columns, vertical box over row pair
    def sub(c):
        cp = np.pad(c, ((0, 0), (1, 1)), mode='edge')
        h = (cp[:, :-2] + 2*c + cp[:, 2:])*0.25
        h = h[:, 0::2]
        return 0.5*(h[0::2] + h[1::2])
    U, V = sub(U), sub(V)
    def q(p):
        n = (rng.random(p.shape, dtype=np.float32) + rng.random(p.shape, dtype=np.float32) - 1.0)*0.5     # triangular, +-0.5 LSB
        return np.clip(np.floor(p + n + 0.5), 0, 255).astype(np.uint8)
    Yq = np.clip(q(Y), 16, 235); Uq = np.clip(q(U), 16, 240); Vq = np.clip(q(V), 16, 240)
    return Yq, Uq, Vq

def encode(out_path, frames, sharpen_on=True):
    out_path = str(out_path)
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{OW}x{OH}', '-r', '30', '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-r', '30',
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
           '-x264-params', 'colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv', '-movflags', '+faststart', out_path]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    rng = np.random.default_rng(1234)
    t0 = time.time(); n = 0
    for fr in frames:
        rgb, w = fr
        if sharpen_on: rgb = sharpen(rgb, w)
        Y, U, V = to_yuv420(rgb, rng)
        pr.stdin.write(Y.tobytes()); pr.stdin.write(U.tobytes()); pr.stdin.write(V.tobytes()); n += 1
        if n % 25 == 0: print('encoded', n, f'{time.time()-t0:.0f}s', flush=True)
    pr.stdin.close(); rc = pr.wait()
    assert rc == 0, rc
    return n

def slow_frames(K):
    for k in range(K):
        rgb = np.load(SL/f'{k:03d}.npy').astype(np.float32)/65535.0
        w = np.load(SL/f'w_{k:03d}.npy').astype(np.float32)/255.0
        yield rgb, w

if __name__ == '__main__':
    tl = load_json(WORK/'timeline.json'); K = len(tl['p'])
    out = ROOT/'output'/'dive_graded_9x16.mp4'; out.parent.mkdir(exist_ok=True)
    n = encode(out, slow_frames(K))
    print('frames', n, 'duration', n/30.0, '->', out)
