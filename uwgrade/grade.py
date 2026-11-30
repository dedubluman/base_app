"""Look model calibrated on the reference stills.

  T_bg   cubic RGB polynomial: abyssal navy/petrol-teal water + substrate
  T_fg   near-identity affine (ochre / golden-beige): subject + sunlit pocket
  W      blend weight = refined fish alpha  U  soft subject window
         exp(-(d/sigma)^2), d = distance to the matte  (the references keep the
         sand around the fish close to its raw warm tone, fading out ~180 px)
  gain   soft vignette / bottom falloff measured from the references
  clarity  local-contrast boost inside W (crisp spots/fins, no HDR halo)
Colour transform runs on float RGB; subject and background are blended by W, so
there is no seam at the matte boundary.
"""
from pathlib import Path
import sys
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))

def feats(x):  # quadratic RGB basis (10 terms): CV error == cubic, far safer to extrapolate
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return np.stack([np.ones_like(r), r, g, b, r*r, g*g, b*b, r*g, g*b, r*b], 1)

def limit_chroma(rgb, c0=0.20, c1=0.55, cap=0.60, knee=0.6, cool=(0.08, 0.40, 0.22)):
    """Luma-dependent, hue-aware chroma ceiling measured on the reference stills.
    Warm pixels (sand, fish): c0 + c1*Y.  Cool pixels (red is the minimum channel:
    water, teal shadows): a much tighter ceiling -> deep petrol-teal, never neon cyan."""
    y = rgb.mean(-1, keepdims=True)
    mx, mn = rgb.max(-1, keepdims=True), rgb.min(-1, keepdims=True)
    c = mx - mn
    coolness = np.clip(((rgb[..., 1:2] + rgb[..., 2:3]) / 2 - rgb[..., 0:1]) / np.maximum(c, 1e-4), 0, 1)
    coolness = np.where(rgb[..., 0:1] <= mn + 1e-6, coolness, 0.0)
    warm_max = np.minimum(c0 + c1 * y, cap)
    cool_max = np.minimum(cool[0] + cool[1] * y, cool[2])
    cmax = warm_max + (cool_max - warm_max) * coolness
    t = c / np.maximum(cmax, 1e-4)
    t2 = np.where(t < knee, t, knee + (1 - knee) * np.tanh((t - knee) / (1 - knee)))
    k = np.where(c > 1e-5, t2 * cmax / np.maximum(c, 1e-5), 1.0)
    return np.clip(y + (rgb - y) * k, 0, 1)

def shoulder(rgb, knee=0.86):
    """Soft highlight roll-off: no clipped / blown pastel highlights."""
    t = (rgb - knee) / (1 - knee)
    return np.where(rgb < knee, rgb, knee + (1 - knee) * np.tanh(t))

def ridge(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)

class Look:
    def __init__(self, Wbg, Dfg, gain, win_sigma=70.0, win_strength=0.8, clarity=1.0, clarity_sigma=6.0, fg_gamma=1.0, chroma=(0.20, 0.55, 0.60), cool=(0.08, 0.40, 0.22)):
        self.chroma, self.cool = chroma, cool
        self.fg_gamma = fg_gamma
        self.Wbg, self.fg_gain, self.gain = Wbg, Dfg, gain       # fg_gain: per-channel gain (3,) of subject curve x**gamma
        self.win_sigma, self.win_strength = win_sigma, win_strength
        self.clarity, self.clarity_sigma = clarity, clarity_sigma

    @staticmethod
    def gain_terms(h, w):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); yy /= h; xx /= w
        r2 = (xx - .5) ** 2 + (yy - .5) ** 2
        return np.stack([np.ones_like(yy), yy, yy * yy, r2, (xx - .5) ** 2], -1)

    def weight(self, alpha):
        """alpha at any resolution; sigma is defined for 1080-wide frames."""
        h, w = alpha.shape
        if alpha.max() < 0.02:
            return np.zeros_like(alpha)
        d = cv2.distanceTransform((alpha < 0.5).astype(np.uint8), cv2.DIST_L2, 5) * (1080.0 / w)
        win = self.win_strength * np.exp(-(d / self.win_sigma) ** 2)
        return np.clip(np.maximum(alpha, win), 0, 1).astype(np.float32)

    def tone(self, rgb, W):
        h, w, _ = rgb.shape
        x = rgb.reshape(-1, 3).astype(np.float64)
        bg = feats(x) @ self.Wbg
        if W is None:
            out = bg
        else:
            fg = (np.clip(x, 0, 1) ** self.fg_gamma) * self.fg_gain
            a = W.reshape(-1, 1).astype(np.float64)
            out = a * fg + (1 - a) * bg
        out = np.clip(out, 0, 1).reshape(h, w, 3)
        g = np.exp(self.gain_terms(h, w) @ self.gain)[..., None]
        return np.clip(out * g, 0, 1).astype(np.float32)

    def finish(self, out):
        return np.clip(shoulder(limit_chroma(out, *self.chroma, cool=self.cool)), 0, 1).astype(np.float32)

    def apply(self, rgb, alpha=None):
        """rgb float32 HxWx3 (0..1) -> graded float32. alpha: refined fish matte (same size)."""
        W = self.weight(alpha) if alpha is not None else None
        out = self.tone(rgb, W)
        if W is not None and self.clarity > 0:
            sig = self.clarity_sigma * rgb.shape[1] / 1080.0
            luma = out.mean(-1, keepdims=True)
            detail = luma - cv2.GaussianBlur(luma, (0, 0), sig)[..., None] if luma.ndim == 2 else luma - cv2.GaussianBlur(luma[..., 0], (0, 0), sig)[..., None]
            # clarity only where the SUBJECT is (alpha core -> soft), never the whole window
            c = cv2.GaussianBlur(np.clip(alpha, 0, 1), (0, 0), 2.0 * rgb.shape[1] / 1080.0)[..., None]
            out = np.clip(out + self.clarity * c * detail, 0, 1)
        return self.finish(out)
