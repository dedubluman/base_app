#!/usr/bin/env python3
"""Steps 4-9: underwater correction, dehaze, clarity/contrast, mask-based Reinhard
match to the reference, final sharpen, vignette, H.264 encode (no audio).

Needs: coral_prep.py (frames/) and coral_masks.py (masks/ + ref_mask.png) done first.

    python coral_grade/coral_grade.py --proxy              # 720p stats-only check (no encode)
    python coral_grade/coral_grade.py --test               # 3 s test clip -> work_dir/test.mp4
    python coral_grade/coral_grade.py                      # full render -> out/final.mp4
    add --montage PATH --frame N to write ONE image: reference | ungraded | graded
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np, yaml

REPO = Path(__file__).resolve().parent.parent
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def load_cfg():
    return yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())


def rgb2lab(x): return cv2.cvtColor(x, cv2.COLOR_RGB2Lab)
def lab2rgb(x): return cv2.cvtColor(x, cv2.COLOR_Lab2RGB)


def read_rgb(p, scale=1.0):
    im = cv2.imread(str(p))
    if scale != 1.0:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


# ----------------------------------------------------------------- masks
def soft_masks(md, n, mc, scale, out_dir):
    """Zero-phase light EMA over the binary SAM masks + feather. Returns dict i -> uint8 soft mask."""
    a = mc["ema_alpha"]; sig = max(mc["feather_px"] * scale / 2.0, 0.5)
    def rd(i):
        m = cv2.imread(str(md / f"frame_{i:06d}.png"), 0)
        if scale != 1.0:
            m = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return m.astype(np.float32) / 255.0
    fwd, f = [], None
    for i in range(1, n + 1):
        m = rd(i); f = m if f is None else a * m + (1 - a) * f
        fwd.append(f.astype(np.float16))
    out, b = {}, None
    for i in range(n, 0, -1):
        m = rd(i); b = m if b is None else a * m + (1 - a) * b
        s = 0.5 * (fwd[i - 1].astype(np.float32) + b)
        s = cv2.GaussianBlur(s, (0, 0), sig)
        out[i] = s.astype(np.float16)
    return out


# ----------------------------------------------------------------- filters
def guided(I, p, r, eps):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    return box(a) * I + box(mp - a * mI)


def dark_channel(img, patch):
    return cv2.erode(img.min(2), np.ones((patch, patch), np.uint8))


def estimate_airlight(rgb, bgmask):
    dc = dark_channel(rgb, 15)
    v = dc[bgmask]; thr = np.percentile(v, 99.9)
    sel = (dc >= thr) & bgmask
    px = rgb[sel]
    return px[np.argsort(px.sum(1))[-max(len(px) // 4, 1):]].mean(0)


def dehaze(rgb, A, m, c):
    h, w = rgb.shape[:2]
    sm = cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    dc = dark_channel(sm / A, max(int(c["patch"]), 3))
    t = 1 - c["omega"] * dc
    gray = sm @ LUMA
    t = guided(gray, t.astype(np.float32), 20, 1e-3)
    t = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR)
    t = np.clip(t, c["t_min"], 1.0)[..., None]
    J = (rgb - A) / t + A
    s = (1 - m * (1 - c["subject_strength"]))[..., None]
    return np.clip(rgb + s * (J - rgb), 0, 1)


def s_curve(y, strength, pivot):
    g = np.log(0.5) / np.log(pivot)
    x = np.clip(y, 0, 1) ** g
    f = (x * x * (3 - 2 * x)) ** (1 / g)
    return y + strength * (f - y)


def pre_match(rgb, m, P, cfg):
    """Steps 4-5 (everything before reference matching)."""
    x = rgb * P["wb_gain"]                                              # underwater WB / red recovery (fixed)
    x = dehaze(np.clip(x, 0, 1), P["airlight"], m, cfg["dehaze"])       # dehaze
    y = x @ LUMA                                                        # large-radius clarity on luma
    r = cfg["clarity"]["radius"] * P["scale"]
    small = cv2.resize(y, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    blur = cv2.resize(cv2.GaussianBlur(small, (0, 0), r / 8), (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)
    y2 = y + cfg["clarity"]["amount"] * (y - blur)
    y3 = s_curve(np.clip(y2, 0, 1), cfg["contrast"]["s_curve"], cfg["contrast"]["pivot"])   # gentle S-curve
    return np.clip(x + (y3 - y)[..., None], 0, 1)


def transfer(lab, m, P):
    """Fixed-parameter Reinhard in Lab, subject and background separately, blended by soft mask."""
    outs = []
    for r in ("subject", "background"):
        q = P["reinhard"][r]
        o = (lab - np.array(q["mu_src"], np.float32)) * np.array(q["scale"], np.float32) + np.array(q["mu_ref"], np.float32)
        o[..., 1:] *= q["chroma_k"]
        outs.append(o)
    mm = m[..., None]
    o = mm * outs[0] + (1 - mm) * outs[1]
    k, mx = P["knee"], P["lmax"]                       # fixed highlight shoulder: no clipped coral in exposure surges
    L = o[..., 0]
    o[..., 0] = np.where(L > k, k + (mx - k) * np.tanh((L - k) / (mx - k)), L)
    return o


def post(rgb, P, cfg, rng=None):
    """Steps 7-8: final sharpen (luma, cored) + vignette."""
    sh, h, w = cfg["sharpen"], *rgb.shape[:2]
    y = rgb @ LUMA
    d = y - cv2.GaussianBlur(y, (0, 0), sh["radius"] * P["scale"])
    g = np.clip((np.abs(d) - sh["core_low"]) / (sh["core_high"] - sh["core_low"]), 0, 1)
    g = g * g * (3 - 2 * g)
    rgb = rgb + (sh["amount"] * d * g)[..., None]
    vg = P["vignette"]
    rgb = rgb * vg[..., None]
    if rng is not None:
        rgb = rgb + rng.uniform(-0.5, 0.5, rgb.shape[:2] + (1,)).astype(np.float32) / 255.0
    return np.clip(rgb, 0, 1)


def make_vignette(h, w, v):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
    return (1 - v["strength"] * r ** v["power"]).astype(np.float32)


_M = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]], np.float32)
_WP = np.array([0.95047, 1.0, 1.08883], np.float32)


def lab_to_srgb_raw(lab):
    """Unclipped Lab (D65) -> sRGB; out-of-gamut values stay <0 or >1 (cv2 would clip them silently)."""
    fy = (lab[..., 0] + 16) / 116; fx = fy + lab[..., 1] / 500; fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WP
    lin = xyz @ _M.T
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.sign(lin) * np.abs(lin) ** (1 / 2.4) - 0.055)


def gamut_compress(lab, hi=0.955):
    """Per-pixel chroma compression (hue and L kept) so no RGB channel clips or sits on the gamut
    edge (0.01..0.955: headroom for the final sharpen; relaxed in deep shadow). Returns (lab, fraction compressed)."""
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    def bad(l):
        r = lab_to_srgb_raw(l); lo = (0.01 * np.clip((l[..., 0] - 4) / 8, 0, 1))[..., None]
        return ((r < lo) | (r > hi)).any(-1)
    oob = bad(lab)
    if not oob.any():
        return lab, 0.0
    sub = lab[oob]; lo_ = np.zeros(len(sub), np.float32); hi_ = np.ones(len(sub), np.float32)
    for _ in range(9):
        mid = (lo_ + hi_) / 2; t = sub.copy(); t[:, 1:] *= mid[:, None]
        ok = ~bad(t)
        lo_ = np.where(ok, mid, lo_); hi_ = np.where(ok, hi_, mid)
    sub[:, 1:] *= lo_[:, None]; lab[oob] = sub
    return lab, float(oob.mean())


def region_masks(mask_bin):
    k = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    m8 = mask_bin.astype(np.uint8)
    return cv2.erode(m8, k(9)) > 0, cv2.dilate(m8, k(25)) == 0


# ----------------------------------------------------------------- calibration
def calibrate(cfg, work, n_frames, scale, ref_rgb, ref_mask):
    mc = cfg["match"]; idx = list(range(1, mc["calib_frames"] + 1, mc["calib_step"]))
    frames = [read_rgb(work / "frames" / f"f_{i:06d}.png", scale) for i in idx]
    masks = []
    for i in idx:
        m = cv2.imread(str(work / "masks" / f"frame_{i:06d}.png"), 0)
        if scale != 1.0:
            m = cv2.resize(m, (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_AREA)
        masks.append(m > 127)
    h, w = frames[0].shape[:2]
    # WB gains (gray-world on background, red recovery), normalised so nothing clips
    mu = np.mean([f[region_masks(m)[1]].mean(0) for f, m in zip(frames, masks)], 0)
    u = cfg["underwater"]
    g = np.array([min(mu[1] / mu[0], u["red_gain_max"]), 1.0, min(mu[1] / mu[2], u["blue_gain_max"])], np.float32)
    g = g ** u["wb_strength"]; g = g / g.max()
    P = {"wb_gain": g.astype(np.float32), "scale": scale, "knee": cfg["match"]["highlight_knee"], "lmax": cfg["match"]["highlight_max"]}
    A = np.mean([estimate_airlight(np.clip(f * g, 0, 1), region_masks(m)[1]) for f, m in zip(frames, masks)], 0)
    P["airlight"] = np.clip(A, 0.05, 1).astype(np.float32)
    # source stats after steps 4-5
    st = {"subject": [], "background": []}
    for f, mb in zip(frames, masks):
        m = np.clip(cv2.GaussianBlur(mb.astype(np.float32), (0, 0), 2), 0, 1)
        lab = rgb2lab(pre_match(f, m, P, cfg)); s, b = region_masks(mb)
        st["subject"].append(lab[s]); st["background"].append(lab[b])
    rl = rgb2lab(ref_rgb); rs, rb = region_masks(ref_mask)
    P["reinhard"] = {}
    for name, ref_px, ratio in (("subject", rl[rs], mc["subject_std_ratio_max"]),
                                ("background", rl[rb], mc["background_std_ratio_max"])):
        src = np.concatenate(st[name])
        mu_s, sd_s, mu_r, sd_r = src.mean(0), src.std(0), ref_px.mean(0), ref_px.std(0)
        sc = np.clip(sd_r / np.maximum(sd_s, 1e-3), 1 / ratio, ratio)
        if name == "background":
            mu_r = mu_r + np.array([mc["background_L_shift"], 0, 0])
        else:                                     # warm the subject toward red/orange (source coral is bluish-white)
            mu_r = mu_r + np.array([0, *mc["subject_ab_shift"]])
        P["reinhard"][name] = {"mu_src": mu_s.tolist(), "scale": sc.tolist(), "mu_ref": mu_r.tolist(), "chroma_k": 1.0,
                               "sd_src": sd_s.tolist(), "sd_ref": sd_r.tolist()}
    P["reinhard"]["subject"]["chroma_k"] = float(mc["subject_chroma_gain"])
    # saturation check: gamut compression (hue/L kept) guarantees no clipped channel; report how much it bites
    oog, tot = [], 0
    for f, mb in list(zip(frames, masks))[:3]:
        m = np.clip(cv2.GaussianBlur(mb.astype(np.float32), (0, 0), 2), 0, 1)
        lab = transfer(rgb2lab(pre_match(f, m, P, cfg)), np.ones_like(m), P)
        s_ = region_masks(mb)[0]; sub = lab[s_]
        _, fr = gamut_compress(sub[None].copy()); oog.append(fr)
    P["subject_oog_pct"] = 100 * float(np.mean(oog))
    P["vignette"] = make_vignette(h, w, cfg["vignette"])
    return P


def grade_frame(rgb, m, P, cfg, rng=None):
    x = pre_match(rgb, m, P, cfg)
    lab, _ = gamut_compress(transfer(rgb2lab(x), m, P))
    return post(np.clip(lab2rgb(lab), 0, 1), P, cfg, rng)


def region_report(rgb, mask_bin):
    lab = rgb2lab(rgb.astype(np.float32)); s, b = region_masks(mask_bin)
    hsv = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2HSV)
    f = lambda a: [round(float(v), 1) for v in a]
    return {"subj_Lab": f(lab[s].mean(0)), "subj_sdLab": f(lab[s].std(0)), "subj_sat": round(float(hsv[..., 1][s].mean()), 2),
            "bg_Lab": f(lab[b].mean(0)), "bg_sdLab": f(lab[b].std(0)), "bg_sat": round(float(hsv[..., 1][b].mean()), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", action="store_true"); ap.add_argument("--test", action="store_true")
    ap.add_argument("--montage"); ap.add_argument("--frame", type=int, default=1)
    a = ap.parse_args()
    cfg = load_cfg(); work = REPO / cfg["paths"]["work_dir"]
    prep = json.loads((work / "prep.done").read_text()); n_all = prep["n_out"]; fps = prep["fps"]
    H0 = cfg["output"]["height"]
    scale = cfg["output"]["proxy_height"] / H0 if a.proxy else 1.0
    n = n_all if not a.test else int(round(cfg["output"]["test_seconds"] * fps))
    ref = read_rgb(cfg["paths"]["reference"]); refm = cv2.imread(str(work / "ref_mask.png"), 0) > 127
    t0 = time.time()
    P = calibrate(cfg, work, n, scale, ref, refm)
    print(f"[grade] calibrated in {time.time() - t0:.0f}s: wb_gain {np.round(P['wb_gain'], 3).tolist()} "
          f"airlight {np.round(P['airlight'], 3).tolist()} "
          f"subject px needing gamut compression {P['subject_oog_pct']:.1f}%", flush=True)
    for r in ("subject", "background"):
        q = P["reinhard"][r]
        print(f"[grade] {r}: src mu {np.round(q['mu_src'], 1).tolist()} sd {np.round(q['sd_src'], 1).tolist()} -> "
              f"ref mu {np.round(q['mu_ref'], 1).tolist()} sd {np.round(q['sd_ref'], 1).tolist()} scale {np.round(q['scale'], 2).tolist()}")
    sm = soft_masks(work / "masks", n, cfg["masking"], scale, work)
    rng = np.random.default_rng(0)

    if a.proxy:
        reps = []
        for i in (1, n // 2, n):
            rgb = read_rgb(work / "frames" / f"f_{i:06d}.png", scale)
            m = sm[i].astype(np.float32)
            out = grade_frame(rgb, m, P, cfg)
            mb = cv2.resize(cv2.imread(str(work / "masks" / f"frame_{i:06d}.png"), 0), (rgb.shape[1], rgb.shape[0])) > 127
            reps.append((i, region_report(out, mb)))
        print("[grade] reference:", json.dumps(region_report(ref, refm)))
        for i, r in reps:
            print(f"[grade] frame {i}:", json.dumps(r))
        return
    if a.montage:
        i = a.frame; rgb = read_rgb(work / "frames" / f"f_{i:06d}.png"); out = grade_frame(rgb, sm[i].astype(np.float32), P, cfg)
        hh = rgb.shape[0]
        def cont(im, mb):
            im = (im * 255).astype(np.uint8).copy(); c, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, c, -1, (0, 255, 0), 3); return im.astype(np.float32) / 255
        mb = cv2.imread(str(work / "masks" / f"frame_{i:06d}.png"), 0) > 127
        rs = cv2.resize(cont(ref, refm), (int(ref.shape[1] * hh / ref.shape[0]), hh), interpolation=cv2.INTER_AREA)
        img = np.concatenate([rs, cont(rgb, mb), out], 1)
        img = cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        cv2.imwrite(a.montage, cv2.cvtColor((img * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return

    e = cfg["encode"]
    out_path = (work / "test.mp4") if a.test else (REPO / cfg["paths"]["out_dir"] / cfg["paths"]["final_name"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = prep["W"], prep["H"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}",
           "-i", "-", "-an", "-vf", f"scale=out_color_matrix=bt709:out_range=tv,scale={W}:{H}",
           "-c:v", e["codec"], "-crf", str(e["crf"]), "-preset", e["preset"], "-pix_fmt", e["pix_fmt"],
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-movflags", "+faststart", str(out_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(1, n + 1):
        rgb = read_rgb(work / "frames" / f"f_{i:06d}.png")
        out = grade_frame(rgb, sm[i].astype(np.float32), P, cfg, rng)
        p.stdin.write((out * 255 + 0.5).astype(np.uint8).tobytes())
        if i % 100 == 0:
            print(f"[grade] {i}/{n} frames, {time.time() - t0:.0f}s", flush=True)
    p.stdin.close(); p.wait()
    print(f"[grade] wrote {out_path} ({n} frames, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
