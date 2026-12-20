"""Cadence QA: mean-abs-diff between consecutive frames at 135x240 + lag-5 autocorrelation + per-phase sharpness.
usage: cadence.py <dir> [lo hi]   (dir of PNG frames, 400 frames)"""
import sys, json, numpy as np, cv2
d = sys.argv[1]; lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (60, 250)
meta = json.load(open("/home/user/base_app/work/interp_meta.json")); isr = np.array([m[4] for m in meta])
fr = []; lap = []
for j in range(400):
    x = cv2.imread(f"{d}/{j:04d}.png", cv2.IMREAD_UNCHANGED).astype(np.float32); x = x / (65535. if x.max() > 255 else 255.)
    y = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_BGR2GRAY)
    fr.append(cv2.resize(y, (135, 240), interpolation=cv2.INTER_AREA) * 255); lap.append(cv2.Laplacian(y, cv2.CV_32F).var() * 255 * 255)
fr = np.array(fr); mad = np.abs(np.diff(fr, axis=0)).mean((1, 2)); lap = np.array(lap)
def ac(x, k):
    x = x - x.mean(); return float((x[:-k] * x[k:]).sum() / (x * x).sum())
# detrend by 11-tap median so slow variations of motion speed do not count as periodicity
from scipy.signal import medfilt
seg = mad[lo:hi]; det = seg - medfilt(seg, 11)
print(f"[cad] {d}: MAD frames {lo}-{hi}: mean {seg.mean():.3f} std {seg.std():.3f}; lag-5 autocorr raw {ac(seg,5):.3f} detrended {ac(det,5):.3f}; lag-4 {ac(det,4):.3f} lag-6 {ac(det,6):.3f}")
tt = np.array([m[3] for m in meta]); b_ = np.linspace(0, 1, 6)
for b in range(5):
    sel = [k for k in range(lo, hi) if b_[b] <= tt[k] < b_[b + 1] and k < 399]
    print(f"   t-bin [{b_[b]:.1f},{b_[b+1]:.1f}): MAD(j->j+1)/local mean {np.mean([mad[k]/np.mean(mad[k-3:k+4]) for k in sel]):.3f}", end="")
print()
real = np.where(isr == 1)[0]; ls = lap / np.maximum(medfilt(lap, 9), 1)
print(f"[cad] sharpness (Laplacian var / local median): real frames {ls[isr==1].mean():.3f}   interpolated {ls[isr==0].mean():.3f}  | slow section real {ls[(isr==1)&(np.arange(400)>=lo)&(np.arange(400)<hi)].mean():.3f} interp {ls[(isr==0)&(np.arange(400)>=lo)&(np.arange(400)<hi)].mean():.3f}")
# phase-normalised: divide each MAD by the mean MAD of its own source interval (removes source-motion staircase), then lag-k autocorr and mean profile by phase slot
m_i0 = np.array([m[1] for m in meta]); blk = m_i0[:-1]
r = np.full(399, np.nan)
for b in np.unique(blk):
    ix = np.where(blk == b)[0]
    if len(ix) >= 4: r[ix] = mad[ix] / mad[ix].mean()
sel = np.arange(lo, hi); rr = r[sel]; ok = ~np.isnan(rr); rr = np.where(ok, rr - 1, 0.)
def ac2(x, k, w): 
    num = (x[:-k] * x[k:] * w[:-k] * w[k:]).sum(); den = (x * x * w).sum(); return float(num / max(den, 1e-9))
w = ok.astype(float)
slot = np.round((np.array([m[3] for m in meta])[sel] - 0.07) / 0.2).astype(int) % 5
print(f"[cad] phase-normalised MAD: std {rr[ok].std():.3f}; lag-5 autocorr {ac2(rr,5,w):.3f} lag-4 {ac2(rr,4,w):.3f} lag-6 {ac2(rr,6,w):.3f}; mean by phase slot", [round(float(rr[(slot==s)&ok].mean()+1),3) for s in range(5)])
