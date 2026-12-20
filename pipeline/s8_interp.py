"""Step 7: RIFE interpolation at exact fractional source positions along the speed-ramp timeline, with flow-warp-error check.
Usage: python pipeline/s8_interp.py [run|fix]    (fix re-does flagged frames at scale 0.5, then cross-fades if still flagged)"""
import sys, time, json
sys.path.insert(0, '/home/user/base_app/pipeline')
import numpy as np
from common import WORK, load_json, save_json
from rife import RIFE
GR = WORK/'graded'; SL = WORK/'slow'; SL.mkdir(exist_ok=True)
TOL = 0.02
def load_g(i): return np.load(GR/f'{i:03d}.npy').astype(np.float32)/65535.0
def load_w(i): return np.load(GR/f'w_{i:03d}.npy').astype(np.float32)/255.0

def blend(a, b, t): return (1-t)*a + t*b

def do_frame(k, p, net, scale=1.0, force_xfade=False):
    i0 = int(np.floor(p)); t = p - i0
    if t < TOL or i0 >= 74:
        i = int(round(p)); i = min(i, 74)
        return load_g(i), load_w(i), dict(kind='src', i=i, err=0.0, loc=0.0, ratio=0.0)
    if t > 1-TOL:
        i = i0+1
        return load_g(i), load_w(i), dict(kind='src', i=i, err=0.0, loc=0.0, ratio=0.0)
    a, b = load_g(i0), load_g(i0+1)
    wa, wb = load_w(i0), load_w(i0+1)
    d = float(np.abs(a-b).mean())
    if force_xfade:
        out, err = blend(a, b, t), (0.0, 0.0)
        kind = 'xfade'
    else:
        out, err = net(a, b, t, scale); kind = f'rife{scale}'
    return out, blend(wa, wb, t), dict(kind=kind, i=i0, t=float(t), err=err[0], loc=err[1], d=d, ratio=err[0]/(d+1e-4))

def save(k, out, w, meta):
    np.save(SL/f'{k:03d}.npy', np.round(np.clip(out,0,1)*65535).astype(np.uint16))
    np.save(SL/f'w_{k:03d}.npy', np.round(np.clip(w,0,1)*255).astype(np.uint8))
    return meta

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    tl = load_json(WORK/'timeline.json'); P = tl['p']
    net = RIFE(); assert not net.missing, net.missing
    metaf = WORK/'slow_meta.json'
    if mode == 'run':
        metas = []
        t0 = time.time()
        for k, p in enumerate(P):
            out, w, m = do_frame(k, p, net)
            m['k'] = k; m['p'] = p; metas.append(save(k, out, w, m))
            if k % 10 == 0: print(k, f'{time.time()-t0:.0f}s', m['kind'], round(m['err'],5), flush=True)
        save_json(metaf, metas)
    else:
        metas = load_json(metaf); flags = load_json(WORK/'slow_flags.json')['flagged']
        for k in flags:
            p = P[k]; m = metas[k]
            out, w, m2 = do_frame(k, p, net, scale=0.5)
            if m2['ratio'] > load_json(WORK/'slow_flags.json')['thr_ratio'] or m2['loc'] > load_json(WORK/'slow_flags.json')['thr_loc']:
                out, w, m2 = do_frame(k, p, net, force_xfade=True)
            m2['k'] = k; m2['p'] = p; m2['fixed_from'] = m['kind']; metas[k] = save(k, out, w, m2)
            print('fixed', k, m2['kind'], flush=True)
        save_json(metaf, metas)
