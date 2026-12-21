"""Pass 4 / step 1 - compression-artifact removal on the SOURCE frames (before any resampling).

FBCNN (blind JPEG/DCT-blocking restoration CNN, quality-factor conditioned) is run in float on a
16-aligned source-space window that covers the output crop (+ margin for the Lanczos warp).  The
window origin is a multiple of 16 so the network sees the H.264 block grid at the phase it was trained on.
The QF input is fixed for all frames and tiles (the blind estimate is ~95 = 'clean' for this H.264 source,
so it is overridden; a constant value also keeps temporal behaviour identical frame to frame).

  restore_src.py run  [t0 t1] [qf]   -> work/frames_R/{t+1:04d}.png  (16-bit BGR window) + meta.json
  restore_src.py test t qf [qf ...]  -> metrics of one window for several QF values (no files written)
  restore_src.py measure             -> test-1 blockiness before/after on the 12 QA frames
"""
import sys, json, time, os
sys.path.insert(0, "/home/user/base_app/work/fbcnn_pkg")
import numpy as np, cv2, torch
from pathlib import Path
W = Path("/home/user/base_app/work"); N = 115; SW, SH = 3840, 3360
OW, OH = 1080, 1920
MARGIN_WARP = 12          # window margin around the crop for the Lanczos warp
MARGIN_CTX = 64           # extra context for the CNN (cropped away afterwards)
QF_DEFAULT = 0.70         # network input (=1-QF/100): 0.70 ~ JPEG QF 30
TILE_H, OV = 1104, 128    # two tiles of 1248x1104 with 128 px overlap, cosine blended


def load_model():
    from network_fbcnn import FBCNN
    m = FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode='R',
              downsample_mode='strideconv', upsample_mode='convtranspose')
    m.load_state_dict(torch.load(W / "fbcnn_w/fbcnn_color.pth", map_location="cpu", weights_only=True), strict=True)
    return m.eval()


def window_of(t, P=None):
    P = P or json.load(open(W / "plan.json")); cx, cy = P["centre"]
    x0 = int(np.floor(cx[t] - OW / 2 - MARGIN_WARP)) // 16 * 16
    y0 = int(np.floor(cy[t] - OH / 2 - MARGIN_WARP)) // 16 * 16
    x1 = -(-int(np.ceil(cx[t] + OW / 2 + MARGIN_WARP)) // 16) * 16
    y1 = -(-int(np.ceil(cy[t] + OH / 2 + MARGIN_WARP)) // 16) * 16
    return x0, y0, x1, y1


def _net(m, x, qf):
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.float16):
        y, _ = m(x, torch.tensor([[qf]], dtype=torch.float32))
    return y.float()


def restore_rgb(m, a, qf=QF_DEFAULT):
    """a: float32 HxWx3 RGB in 0..1 (H, W multiples of 16) -> restored float32, same shape (tiled, cosine blended)"""
    H, Wd, _ = a.shape
    x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None]
    if H <= TILE_H + 64:
        return _net(m, x, qf)[0].numpy().transpose(1, 2, 0)
    stride = TILE_H - OV
    ys = list(range(0, H - TILE_H + 1, stride))
    if ys[-1] + TILE_H < H: ys.append(H - TILE_H)
    out = np.zeros((H, Wd, 3), np.float32); wsum = np.zeros((H, 1, 1), np.float32)
    for k, y0 in enumerate(ys):
        r = _net(m, x[:, :, y0:y0 + TILE_H], qf)[0].numpy().transpose(1, 2, 0)
        w = np.ones(TILE_H, np.float32)
        if k > 0:                                    # ramp-in over the overlap with the previous tile
            ov = ys[k - 1] + TILE_H - y0; w[:ov] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ov) + .5) / ov)
        if k < len(ys) - 1:                          # ramp-out over the overlap with the next tile
            ov = y0 + TILE_H - ys[k + 1]; w[-ov:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(ov) + .5) / ov)
        out[y0:y0 + TILE_H] += r * w[:, None, None]; wsum[y0:y0 + TILE_H] += w[:, None, None]
    return out / wsum


def read_window(t, P=None):
    x0, y0, x1, y1 = window_of(t, P)
    im = cv2.imread(str(W / f"frames_src/{t+1:04d}.png"), cv2.IMREAD_UNCHANGED)
    return im, (x0, y0, x1, y1)


def restore_frame(m, t, qf=QF_DEFAULT, P=None):
    im, (x0, y0, x1, y1) = read_window(t, P)
    cx0, cy0 = max(0, x0 - MARGIN_CTX), max(0, y0 - MARGIN_CTX); cx1, cy1 = min(SW, x1 + MARGIN_CTX), min(SH, y1 + MARGIN_CTX)
    a = im[cy0:cy1, cx0:cx1, ::-1].astype(np.float32) / 65535.           # RGB, context window
    r = restore_rgb(m, a, qf)
    core = r[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0]
    src = a[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0]
    return np.clip(core, 0, 1), src, (x0, y0, x1, y1)


# ---- metrics ------------------------------------------------------------------------------------------------------
def luma709(rgb): return rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722


def blockiness(y, p=8, ox=0, oy=0, mask=None):
    """test-1 metric: mean(|dx|+|dy|) on grid boundaries / mean(|dx|+|dy|) off the grid.
    Boundary between pixel k and k+1 is 'on grid' when (k+1+offset) % p == 0 (offsets = window origin, multiples of 16)."""
    dx = np.abs(np.diff(y, axis=1)); dy = np.abs(np.diff(y, axis=0))
    ix = ((np.arange(dx.shape[1]) + 1 + ox) % p) == 0; iy = ((np.arange(dy.shape[0]) + 1 + oy) % p) == 0
    on = dx[:, ix].mean() + dy[iy].mean(); off = dx[:, ~ix].mean() + dy[~iy].mean()
    return float(on / off)


def hp_energy(y, s=1.2): return float(np.std(y - cv2.GaussianBlur(y, (0, 0), s)))


def run(t0=0, t1=N, qf=QF_DEFAULT):
    P = json.load(open(W / "plan.json")); m = load_model(); torch.set_num_threads(4)
    out = W / "frames_R"; out.mkdir(exist_ok=True)
    mf = out / "meta.json"; meta = json.load(open(mf)) if mf.exists() else {}
    for t in range(t0, t1):
        t_ = time.time(); r, src, box = restore_frame(m, t, qf, P)
        cv2.imwrite(str(out / f"{t+1:04d}.png"), np.clip(r[..., ::-1] * 65535 + .5, 0, 65535).astype(np.uint16),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        meta[str(t)] = list(box); json.dump(meta, open(mf, "w"))
        ys, yr = luma709(src), luma709(r)
        print(f"[restore] t={t:3d} box={box} blk8 {blockiness(ys):.3f}->{blockiness(yr):.3f}  {time.time()-t_:.1f}s", flush=True)


def test(t, qfs):
    P = json.load(open(W / "plan.json")); m = load_model(); torch.set_num_threads(4)
    x0, y0, x1, y1 = window_of(t, P); skin = None
    for qf in qfs:
        t_ = time.time(); r, src, box = restore_frame(m, t, qf, P)
        ys, yr = luma709(src), luma709(r)
        print(f"qf_in {qf}: blk8 {blockiness(ys):.3f} -> {blockiness(yr):.3f}   blk16 {blockiness(ys,16):.3f} -> {blockiness(yr,16):.3f}   "
              f"HP {hp_energy(ys):.5f} -> {hp_energy(yr):.5f} ({100*hp_energy(yr)/hp_energy(ys):.0f}%)   {time.time()-t_:.1f}s", flush=True)
        np.save(Path("/tmp/claude-0/s/179092815685/scratchpad/p4") / f"win_t{t}_q{qf}.npy", r.astype(np.float16))
        np.save(Path("/tmp/claude-0/s/179092815685/scratchpad/p4") / f"win_t{t}_src.npy", src.astype(np.float16))


def measure():
    P = json.load(open(W / "plan.json")); fj = np.array(P["fj"]); meta = json.load(open(W / "frames_R/meta.json"))
    res = {}
    for j in [11, 53, 100, 150, 192, 230, 260, 281, 304, 330, 363, 390]:
        t = int(round(fj[j])); t = min(max(t, 0), N - 1)
        im, box = read_window(t, P); x0, y0, x1, y1 = box
        src = im[y0:y1, x0:x1, ::-1].astype(np.float32) / 65535.
        rr = cv2.imread(str(W / f"frames_R/{t+1:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.
        res[j] = (t, blockiness(luma709(src)), blockiness(luma709(rr)))
        print(f"j={j:3d} src t={t:3d}  blk8 before {res[j][1]:.3f}  after {res[j][2]:.3f}", flush=True)
    json.dump(res, open(W / "qa4_test1.json", "w"))
    print("max after: %.3f" % max(v[2] for v in res.values()))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else N,
                       float(sys.argv[4]) if len(sys.argv) > 4 else QF_DEFAULT)
    elif c == "test": test(int(sys.argv[2]), [float(v) for v in sys.argv[3:]])
    elif c == "measure": measure()
