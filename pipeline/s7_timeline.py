"""Speed-ramp timeline: output frame k (30 fps) -> fractional source frame position p_k (source is 15 fps, frames 0..74).
Speed v(s) in source-seconds per output-second:
  1.0x until 0.8 s ; smoothstep ease to 0.35x over 0.4 s ; hold 0.35x ; smoothstep ease back to 1.0x over 0.4 s ;
  1.0x ; smoothstep ease to 1.5x over 0.3 s ; 1.5x to the end (~0.8 s)."""
import sys, json
sys.path.insert(0, '/home/user/base_app/pipeline')
import numpy as np
from common import WORK, N
SRC_FPS = 15.0; OUT_FPS = 30.0
T_END = (N-1)/SRC_FPS                       # last source frame time (4.9333 s)

def ss(x): x = np.clip(x, 0, 1); return x*x*(3-2*x)

def make_speed(hold_a=1.2, hold_b=2.8, ease_in=0.4, ease_out=0.4, v_slow=0.35, v_fast=1.5, fast_len=0.8, fast_ease=0.3, s_ease0=0.8):
    s_fast0 = T_END - fast_len
    def v(s):
        s = np.asarray(s, float)
        out = np.ones_like(s)
        out = np.where((s >= s_ease0) & (s < hold_a), 1 + (v_slow-1)*ss((s-s_ease0)/(hold_a-s_ease0)), out)
        out = np.where((s >= hold_a) & (s < hold_b), v_slow, out)
        out = np.where((s >= hold_b) & (s < hold_b+ease_out), v_slow + (1-v_slow)*ss((s-hold_b)/ease_out), out)
        out = np.where(s >= s_fast0, 1 + (v_fast-1)*ss((s-s_fast0)/fast_ease), out)
        return out
    return v

def build(**kw):
    v = make_speed(**kw)
    ds = 1e-4
    s = np.arange(0, T_END+ds, ds)
    dt_out = ds / v(s)                      # output seconds spent per source step
    t_out = np.concatenate([[0], np.cumsum(dt_out[:-1])])
    dur = t_out[-1]
    K = int(np.floor(dur*OUT_FPS + 1e-6)) + 1
    tk = np.arange(K)/OUT_FPS
    sk = np.interp(tk, t_out, s)
    p = sk*SRC_FPS
    return dict(p=p, dur=float(dur), K=K, sk=sk, v=v(sk))

if __name__ == '__main__':
    tl = build()
    print(f"source span {T_END:.3f}s  ->  output duration {tl['dur']:.3f}s  ({tl['K']} frames @30fps)")
    p = tl['p']; print('first/last p', p[:4].round(3), p[-3:].round(3), ' max step', np.diff(p).max().round(3), ' min step', np.diff(p).min().round(3))
    json.dump(dict(p=p.tolist(), dur=tl['dur']), open(WORK/'timeline.json', 'w'))
