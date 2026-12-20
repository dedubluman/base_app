"""Static objects (3 columns, 3 amphora classes): SAM 3.1 point prompts re-placed on EVERY frame (tracking-by-prompting).
Seeds start at keyframe 37 (work/seeds.json) and are carried frame-to-frame as interior points of the DIS-flow-warped previous
mask; SAM decides the mask on each frame (single-frame session, trunk output cached).  If SAM disagrees with the flow-warped
previous mask (IoU < 0.6) the frame is re-prompted with points from the warped mask only (negative-free), and as last resort the
warped mask itself is kept (flagged in the log).
Usage: python pipeline/s2_static.py [names...]   -> work/masks/S/st{frame:03d}.npz  (ids, packbits masks @1920x1680)"""
import sys, os, shutil, json, time
sys.path.insert(0, '/home/user/base_app/pipeline')
from common import *
import numpy as np, cv2
from scipy import ndimage as ndi
OBJ = {'col_right': 101, 'col_near': 102, 'col_mid': 103, 'amph_single': 104, 'amph_pile': 105, 'amph_small': 106}
NPTS = {'col_right': 4, 'col_near': 4, 'col_mid': 4, 'amph_single': 2, 'amph_pile': 5, 'amph_small': 1}
KEY = 37; SW, SH = 1920, 1680
FR = WORK/'sam_frames'/'clip'
OUT = WORK/'masks'/'S'; OUT.mkdir(parents=True, exist_ok=True)

def gsmall(i):
    g = cv2.imread(str(FR/f'{i:05d}.jpg'), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, (SW//2, SH//2), interpolation=cv2.INTER_AREA)

_fc = {}
def flow(G, i, k):
    """flow on frame-i grid pointing to frame k (so that G[k](x+f) ~ G[i](x))."""
    if (i, k) not in _fc:
        _fc[(i, k)] = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(G[i], G[k], None)
    return _fc[(i, k)]

def warp_mask(G, m_prev, k, i):
    """mask of frame k (full SAM res) -> frame i grid (full SAM res) using flow i->k."""
    fl = flow(G, i, k)*2.0
    fl = cv2.resize(fl, (SW, SH), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    return cv2.remap(m_prev.astype(np.float32), xx+fl[..., 0], yy+fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 0.5

def seeds_from_mask(m, n):
    mm = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8))
    if mm.sum() < 50: mm = m.astype(np.uint8)
    lab, nl = ndi.label(mm)
    if nl > 1:                                           # keep the largest component
        ar = ndi.sum(mm, lab, range(1, nl+1)); mm = (lab == 1+int(np.argmax(ar))).astype(np.uint8)
    if mm.sum() == 0: return None
    dt = cv2.distanceTransform(mm, cv2.DIST_L2, 5)
    cand = np.argwhere(dt >= max(1.5, 0.5*dt.max()))
    pts = [cand[np.argmax(dt[cand[:, 0], cand[:, 1]])]]
    for _ in range(n-1):
        d = np.min([np.linalg.norm(cand-p, axis=1) for p in pts], axis=0)
        if d.max() < 10: break
        pts.append(cand[np.argmax(d)])
    return np.array([[p[1], p[0]] for p in pts], np.float32)         # (x, y) px @1920

def iou(a, b):
    u = (a | b).sum(); return float((a & b).sum()/u) if u else 1.0

class Sam:
    def __init__(self):
        import torch, sam_cpu
        self.torch = torch; self.pred = sam_cpu.load('video', fp32=True, max_objects=10)
        m = self.pred.model; m.masklet_confirmation_enable = False; m.hotstart_delay = 0
        self.d = WORK/'sam_frames'/'_one'
    def run(self, i, seeds):
        """seeds: {name: (n,2) px @1920x1680}. Returns {name: bool mask @1920x1680}."""
        torch = self.torch
        if self.d.exists(): shutil.rmtree(self.d)
        self.d.mkdir(parents=True); os.symlink(FR/f'{i:05d}.jpg', self.d/'00000.jpg')
        sid = self.pred.handle_request({'type': 'start_session', 'resource_path': str(self.d)})['session_id']
        last = None
        for nm, pts in seeds.items():
            p = torch.tensor(pts/np.array([SW, SH], np.float32), dtype=torch.float32)
            last = self.pred.handle_request({'type': 'add_prompt', 'session_id': sid, 'frame_index': 0, 'points': p,
                                             'point_labels': torch.ones(len(p), dtype=torch.int32), 'obj_id': OBJ[nm]})['outputs']
        # the first point object of a fresh session comes back empty until the session has seen another prompt: re-add it once
        nm0 = next(iter(seeds)); p0 = torch.tensor(seeds[nm0]/np.array([SW, SH], np.float32), dtype=torch.float32)
        last = self.pred.handle_request({'type': 'add_prompt', 'session_id': sid, 'frame_index': 0, 'points': p0,
                                         'point_labels': torch.ones(len(p0), dtype=torch.int32), 'obj_id': OBJ[nm0]})['outputs']
        ids = [int(x) for x in last['out_obj_ids']]; bm = np.asarray(last['out_binary_masks']).astype(bool)
        self.pred.handle_request({'type': 'close_session', 'session_id': sid})
        inv = {v: k for k, v in OBJ.items()}
        return {inv[o]: bm[j].reshape(SH, SW) for j, o in enumerate(ids) if o in inv}

def save(i, masks):
    names = list(masks); np.savez_compressed(OUT/f'st{i:03d}.npz', ids=np.array([OBJ[n] for n in names]),
                                              masks=np.packbits(np.stack([masks[n] for n in names]), axis=-1), shape=np.array([len(names), SH, SW]))

def main(names):
    t0 = time.time()
    for pth in list(OUT.glob('st*.npz')): pth.unlink()
    if (OUT/'raw').exists(): shutil.rmtree(OUT/'raw')
    G = [gsmall(i) for i in range(N)]
    S = json.load(open(WORK/'seeds.json'))
    sam = Sam(); log = {}
    cur = {nm: np.array(S[nm]['points'], np.float32)*np.array([SW, SH], np.float32) for nm in names}
    prev_mask = {}
    order = [(KEY, None)] + [(i, i-1) for i in range(KEY+1, N)] + [(i, i+1) for i in range(KEY-1, -1, -1)]
    for i, k in order:
        if k is None: cur_ = dict(cur)
        else:
            if i == KEY-1: pass
            cur_ = {}
            ref_i = i-1 if i > KEY else i+1
            for nm in names:
                wm = warp_mask(G, prev_mask[(ref_i, nm)], ref_i, i)
                s = seeds_from_mask(wm, NPTS[nm]) if wm.sum() > 200 else None
                cur_[nm] = s if s is not None else cur_.get(nm, cur[nm])
        res = sam.run(i, cur_)
        out = {}
        for nm in names:
            m = res.get(nm)
            ref_i = None if k is None else (i-1 if i > KEY else i+1)
            if ref_i is None:
                out[nm] = m if m is not None else np.zeros((SH, SW), bool); log[(i, nm)] = 'key'
            else:
                wm = warp_mask(G, prev_mask[(ref_i, nm)], ref_i, i)
                q = iou(m, wm) if m is not None else 0.0
                if q < 0.6:                                   # SAM and flow disagree -> keep the flow-warped mask (flagged)
                    out[nm] = wm; log[(i, nm)] = f'fallback(iou {q:.2f})'
                else:
                    # temporal gate: a world-static object cannot grow by more than ~25 px (1920 px grid) between frames -> stops SAM
                    # leaking into adjacent water/seabed; it also cannot lose its eroded core
                    gate = cv2.dilate(wm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))) > 0
                    core = cv2.erode(wm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
                    m2 = (m | core) & gate
                    out[nm] = m2; log[(i, nm)] = f'ok({q:.2f},gate {100*(m.sum()-m2.sum())/max(1,m.sum()):.0f}%)'
            prev_mask[(i, nm)] = out[nm]
        save(i, out)
        print(i, {nm: log[(i, nm)] for nm in names}, f'{time.time()-t0:.0f}s', flush=True)
        if i == 0 or True: pass
    json.dump({f'{a}:{b}': v for (a, b), v in log.items()}, open(OUT/'log.json', 'w'), indent=1)

def load_st(i, d):
    z = np.load(d/f'st{i:03d}.npz'); shp = z['shape']; ids = list(z['ids'])
    m = np.unpackbits(z['masks'], axis=-1)[..., :shp[-1]].astype(bool)
    inv = {v: k for k, v in OBJ.items()}
    return {inv[o]: m[j] for j, o in enumerate(ids)}

def fuse(weights=((0, 0.30), (1, 0.20), (2, 0.15))):
    """Temporal consistency for world-static objects: weighted vote of the masks of frames i-2..i+2, each warped into frame i with
    DIS flow (isolated SAM misses/overshoots are outvoted).  Raw SAM masks are kept in masks/S/raw."""
    raw = OUT/'raw'
    if not raw.exists():
        raw.mkdir()
        for i in range(N): shutil.move(str(OUT/f'st{i:03d}.npz'), str(raw/f'st{i:03d}.npz'))
    G = [gsmall(i) for i in range(N)]
    M = [load_st(i, raw) for i in range(N)]
    names = list(M[0])
    # pure flow-chain of the keyframe masks: a world-static object keeps its shape, so SAM edges may deviate from it only by a few px
    KW = {nm: {KEY: M[KEY][nm]} for nm in names}
    for i in list(range(KEY+1, N)) + list(range(KEY-1, -1, -1)):
        r = i-1 if i > KEY else i+1
        for nm in names: KW[nm][i] = warp_mask(G, KW[nm][r], r, i)
    _fc.clear()
    TOL = 25    # px on the 1920 grid (~12 px radius)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOL, TOL))
    for i in range(N):
        _fc.clear(); out = {}
        for nm in names:
            acc = np.zeros((SH, SW), np.float32)
            for dlt, w in weights:
                ks = [i] if dlt == 0 else [k for k in (i-dlt, i+dlt) if 0 <= k < N]
                for k in ks:
                    acc += w*(M[k][nm] if k == i else warp_mask(G, M[k][nm], k, i))
            norm = sum(w*(1 if dlt == 0 else len([k for k in (i-dlt, i+dlt) if 0 <= k < N])) for dlt, w in weights)
            v = acc/norm > 0.5
            kw = KW[nm][i].astype(np.uint8)
            out[nm] = (v | (cv2.erode(kw, ker) > 0)) & (cv2.dilate(kw, ker) > 0)
        save(i, out)
        if i % 10 == 0: print('fused', i, flush=True)
    _fc.clear()

if __name__ == '__main__':
    if sys.argv[1:2] == ['fuse']: fuse()
    else: main(sys.argv[1:] or list(OBJ))
