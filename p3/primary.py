"""PRIMARY grade: Resolve-style parametric function, stateless and mask-free. Float in/out (sRGB-encoded 0..1).
Order: temperature/tint -> gain -> lift -> gamma -> contrast(pivot) -> saturation (+sat-vs-luma) -> shadow toe -> highlight roll-off.
bake_lut() writes a 65^3 .cube; apply_lut() = trilinear (what FFmpeg lut3d does, in float)."""
import numpy as np
NAMES = ["temp", "tint", "lift_r", "lift_g", "lift_b", "gamma_r", "gamma_g", "gamma_b", "gain_r", "gain_g", "gain_b",
         "contrast", "pivot", "sat", "sat_luma", "toe", "knee"]
DEFAULT = dict(temp=0.0, tint=0.0, lift_r=0.0, lift_g=0.0, lift_b=0.0, gamma_r=1.0, gamma_g=1.0, gamma_b=1.0, gain_r=1.0, gain_g=1.0, gain_b=1.0,
               contrast=1.0, pivot=0.5, sat=1.0, sat_luma=0.0, toe=0.0, knee=0.85)
BOUNDS = dict(temp=(-1, 1), tint=(-.5, .5), lift_r=(-.15, .15), lift_g=(-.15, .15), lift_b=(-.15, .15), gamma_r=(.6, 1.6), gamma_g=(.6, 1.6), gamma_b=(.6, 1.6),
              gain_r=(.5, 2.5), gain_g=(.4, 1.6), gain_b=(.2, 1.4), contrast=(.7, 4.0), pivot=(.2, .8), sat=(.3, 1.6), sat_luma=(-1, 1), toe=(0, .25), knee=(.7, .99))
W709 = np.array([0.2126, 0.7152, 0.0722], np.float32)
def primary(x, th):
    """x (...,3) float 0..1 -> (...,3) float 0..1 (monotone per channel for sane params)."""
    x = np.asarray(x, np.float32)
    g = np.array([np.exp(.5 * th["temp"]) * 1, np.exp(-th["tint"]), np.exp(-.5 * th["temp"])], np.float32) * np.array([th["gain_r"], th["gain_g"], th["gain_b"]], np.float32)
    lift = np.array([th["lift_r"], th["lift_g"], th["lift_b"]], np.float32); gam = np.array([th["gamma_r"], th["gamma_g"], th["gamma_b"]], np.float32)
    y = x * g; y = y + lift * (1 - np.clip(y, 0, 1)); y = np.maximum(y, 0) ** (1 / gam)
    y = th["pivot"] + (y - th["pivot"]) * th["contrast"]
    lum = y @ W709; s = np.maximum(th["sat"] * (1 + th["sat_luma"] * (np.clip(lum, 0, 1) - .5)), 0)[..., None]
    y = lum[..., None] + (y - lum[..., None]) * s
    if th["toe"] > 0:                                            # soft toe: compress deep shadows (monotone)
        t = th["toe"]; y = np.where(y < t, t * (np.maximum(y, 0) / t) ** 1.6 if False else y * (0.5 + 0.5 * np.clip(y / t, 0, 1)), y)
    k = th["knee"]; y = np.where(y > k, k + (1 - k) * np.tanh((y - k) / (1 - k)), y)
    return np.clip(y, 0, 1).astype(np.float32)
def bake_lut(th, n=65, path=None, title="primary"):
    g = np.linspace(0, 1, n, dtype=np.float32); B, G, R = np.meshgrid(g, g, g, indexing="ij")          # .cube: red fastest
    grid = np.stack([R, G, B], -1).reshape(-1, 3); out = primary(grid, th).reshape(n, n, n, 3)          # out[b,g,r]
    if path:
        with open(path, "w") as f:
            f.write(f'TITLE "{title}"\nLUT_3D_SIZE {n}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
            for v in out.reshape(-1, 3): f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    return out
def load_cube(path):
    n = None; rows = []
    for ln in open(path):
        if ln.startswith("LUT_3D_SIZE"): n = int(ln.split()[1])
        elif ln[:1] in "-0123456789.": rows.append([float(t) for t in ln.split()])
    return np.array(rows, np.float32).reshape(n, n, n, 3)
def apply_lut(img, lut):
    """trilinear on float img (H,W,3) 0..1, lut[b,g,r]"""
    n = lut.shape[0]; p = np.clip(img, 0, 1) * (n - 1); i0 = np.minimum(p.astype(np.int32), n - 2); f = p - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]; fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]; out = 0
    for db in (0, 1):
        for dg in (0, 1):
            for dr in (0, 1):
                w = (fr if dr else 1 - fr) * (fg if dg else 1 - fg) * (fb if db else 1 - fb)
                out = out + w * lut[b0 + db, g0 + dg, r0 + dr]
    return out.astype(np.float32)
