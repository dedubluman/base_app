"""Fit the two small look corrections on the anchors (the global look - dehaze + paired-reference LUT + vignette - is untouched):
 1. highlight split-tone: a,b offsets x smoothstep(L; 14..34), measured OUTSIDE the diver alpha (water + rocks), pooled over both anchors.
 2. skin correction: per-channel Lab affine x' = s x + o fitted so that mean AND spread of the graded skin match the reference skin
    inside the key (alpha_inside x skin hue/sat key), pooled over both anchors; NO cap on the shift size.
Reports skin dE00 (inside the key) before/after, the overall anchor dE00 and a halo check.   python -m pipeline.tune_look"""
import sys, json
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2
from pipeline.common import *
from pipeline import grade_fit as GF, grade as GR, params as PR
from pipeline.lut_fit import radius_map
from pipeline import dehaze as DZ

RW, RH = GF.RW, GF.RH
L0, L1 = 14.0, 34.0
P = PR.load_params(); DZ_ = PR.Dehaze()
Vg = P["V"].gain(radius_map(RH, RW))[..., None]
gp = json.loads((WORK / "grade_params.json").read_text())


def prep(k):
    idx = ANCHORS[k]
    small = cv2.resize(load16(DEN16 / f"{idx:04d}.png"), (RW, RH), interpolation=cv2.INTER_AREA)
    A, D = DZ_.get(idx)
    ad8 = cv2.resize(PR.diver_alpha_full(idx), (RW, RH), interpolation=cv2.INTER_AREA)
    return dict(small=small, A=A, D=D, ad8=ad8, ad=ad8.astype(np.float32) / 255, ref=GF.load_ref(k)[0])


def render(d, **over):
    return np.clip(GR.grade(d["small"], d["A"], d["D"], dict(P, **over), d["ad8"], dbar=d["dbar"]) * Vg, 0, 1)


def speck_ok(a, b):
    """pixels free of compact bright particles in BOTH images (same particle gate as the skin key)"""
    ga = GR.particle_gate(GR.to_lab(np.clip(a, 0, 1))[..., 0], RW); gb = GR.particle_gate(GR.to_lab(np.clip(b, 0, 1))[..., 0], RW)
    return (ga < 0.3) & (gb < 0.3)


def wstats(lab, w):
    m = (lab * w[..., None]).reshape(-1, 3).sum(0) / w.sum()
    v = (((lab - m) ** 2) * w[..., None]).reshape(-1, 3).sum(0) / w.sum()
    return m, np.sqrt(v)


A_ = {k: prep(k) for k in (1, 2)}

# ------------------------------------------------------------------ 1. split-tone (outside the alpha)
num = np.zeros(2); den = 0.0; before = {}
for k, d in A_.items():
    d["base"] = np.clip(GR.grade(d["small"], d["A"], d["D"], dict(P, split=None, secondary=None), None), 0, 1)   # pre-vignette
    lab_b = GR.to_lab(d["base"]); lf = GR.to_lab(np.clip(d["base"] * Vg, 0, 1)); lr = GR.to_lab(d["ref"])
    out = (cv2.dilate((d["ad"] > 0.01).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0) & speck_ok(d["base"] * Vg, d["ref"])
    wh = GR.smoothstep((lab_b[..., 0] - L0) / (L1 - L0))
    dd = (lr - lf)[..., 1:][out]; w = wh[out]
    num += (dd * w[:, None]).sum(0); den += (w * w).sum()
    hi = out & (wh > 0.5)
    before[k] = (lr - lf)[hi][:, 1:].mean(0)
da, db = num / den
split = dict(l0=L0, l1=L1, da=float(da), db=float(db))
print("highlight (L>24) ref-minus-ours (a,b) outside alpha, per anchor:", {k: v.round(2).tolist() for k, v in before.items()})
print("pooled split-tone fit: da %.2f db %.2f" % (da, db))

# ------------------------------------------------------------------ 2. skin
Pn = dict(P, split=split, secondary=None)
for k, d in A_.items():
    d["base2"] = np.clip(GR.grade(d["small"], d["A"], d["D"], Pn, None), 0, 1)
    lab_b = GR.to_lab(d["base2"])
    d["w"] = GR.skin_weight(lab_b, d["ad8"], RW)
    d["ok"] = speck_ok(d["base2"] * Vg, d["ref"])
    d["R"] = (d["w"] > 0.5) & d["ok"]
    d["wk"] = np.where(d["ok"], d["w"], 0).astype(np.float32)
    d["lr"] = GR.to_lab(d["ref"])
    d["dbar"] = float(PR.dbar_all()[ANCHORS[k]])
    d["mo"], d["so"] = wstats(GR.to_lab(np.clip(d["base2"] * Vg, 0, 1)), d["wk"])
    d["mr"], d["sr"] = wstats(d["lr"], d["wk"])
    print(f"anchor {k}: key px (w>0.5) {int(d['R'].sum())}  ours mean {d['mo'].round(1)} sd {d['so'].round(1)} | ref mean {d['mr'].round(1)} sd {d['sr'].round(1)}")
    d["dE_before"] = float(deltaE2000(np.clip(d["base2"] * Vg, 0, 1), d["ref"])[d["R"]].mean())


A_FLOOR = -3.0


def solve(lam=0.5, smin=0.4, smax=1.4, iters=6):
    """Moment matching per Lab channel on the two anchors: x' = s x + c (D - D_REF) + o, with D the haze at the pixel.
    Unknowns (s, c, o) per channel; equations: the keyed mean of each anchor (weight 1) and the keyed sd of each anchor
    (weight lam). The haze term lets one correction serve both the near diver and the hazy far diver. Closed loop on the
    two anchor means (through curve / vignette / Lab round trip) fixes (c, o) exactly."""
    ks = list(A_)
    dD = {k: A_[k]["dbar"] - GR.D_REF for k in ks}
    s = np.ones(3); c = np.zeros(3); o = np.zeros(3)
    for ch in range(3):
        rows, rhs, wt = [], [], []
        for k in ks:
            rows.append([A_[k]["mo"][ch], dD[k], 1.0]); rhs.append(A_[k]["mr"][ch]); wt.append(1.0)
            rows.append([A_[k]["so"][ch], 0.0, 0.0]); rhs.append(A_[k]["sr"][ch]); wt.append(lam)
        R = np.array(rows); y = np.array(rhs); W = np.diag(wt)
        th = np.linalg.solve(R.T @ W @ R, R.T @ W @ y)
        if not (smin <= th[0] <= smax):
            sc = np.clip(th[0], smin, smax)
            R2 = R[:, 1:]; y2 = y - sc * R[:, 0]
            keep = [i for i in range(len(rows)) if rows[i][2] == 1.0]          # the mean equations only
            th2 = np.linalg.solve(R2[keep].T @ R2[keep], R2[keep].T @ y2[keep])
            th = np.array([sc, th2[0], th2[1]])
        s[ch], c[ch], o[ch] = th
    dd = np.array([dD[k] for k in ks])
    drange = [min(A_[k]["dbar"] for k in ks), max(A_[k]["dbar"] for k in ks)]
    for it in range(iters):
        sk = dict(M=np.diag(s).tolist(), c=c.tolist(), o=o.tolist(), drange=drange, a_floor=A_FLOOR)
        resid = []
        for k in ks:
            res = np.clip(GR.apply_skin(A_[k]["base2"], A_[k]["ad8"], sk, RW, A_[k]["dbar"]) * Vg, 0, 1)
            m, _ = wstats(GR.to_lab(res), A_[k]["wk"]); resid.append(A_[k]["mr"] - m)
        resid = np.array(resid)                                   # (anchors, 3)
        Amat = np.stack([dd, np.ones(len(ks))], 1)               # d_c * dD + d_o = resid
        sol = np.linalg.lstsq(Amat, resid, rcond=None)[0]
        c += sol[0]; o += sol[1]
    return dict(M=np.diag(s).tolist(), c=c.tolist(), o=o.tolist(), drange=drange, a_floor=A_FLOOR)


sk = solve()
sec = {"skin": sk}
Pf = dict(P, split=split, secondary=sec)
rep = {}
for k, d in A_.items():
    res = render(d, split=split, secondary=sec); noskin = render(d, split=split, secondary=None)
    de = deltaE2000(res, d["ref"]); ok_all = speck_ok(res, d["ref"])
    m, s_ = wstats(GR.to_lab(res), d["wk"])
    # halo: Lab shift caused by the skin step in a 15 px ring outside the alpha>0.5 region, and where alpha < 0.25
    hard = (d["ad"] > 0.5).astype(np.uint8)
    ring = (cv2.dilate(hard, np.ones((31, 31), np.uint8)) > 0) & (hard == 0)
    shift = np.linalg.norm(GR.to_lab(res) - GR.to_lab(noskin), axis=-1)
    mo0 = d["mo"]; dE_mean_before = float(np.linalg.norm(mo0 - d["mr"])); dE_mean_after = float(np.linalg.norm(m - d["mr"]))
    rep[k] = dict(skin_dE00_before=d["dE_before"], skin_meanColour_dE76_before=dE_mean_before, skin_meanColour_dE76_after=dE_mean_after, skin_dE00_after=float(de[d["R"]].mean()), overall_dE00=float(de[ok_all].mean()),
                  skin_mean_ours=m.round(1).tolist(), skin_mean_ref=d["mr"].round(1).tolist(), skin_sd_ours=s_.round(1).tolist(), skin_sd_ref=d["sr"].round(1).tolist(),
                  halo_ring_mean_dLab=float(shift[ring].mean()), halo_ring_p99_dLab=float(np.percentile(shift[ring], 99)), halo_ring_max_dLab=float(shift[ring].max()),
                  max_shift_where_alpha_lt_0p25=float(shift[d["ad"] < 0.25].max()), max_skin_shift_dLab=float(shift.max()))
    print(k, json.dumps(rep[k]), flush=True)
print("skin Lab affine M =", np.round(sk["M"], 3).tolist(), " c =", np.round(sk["c"], 2).tolist(), " o =", np.round(sk["o"], 2).tolist())
gp["secondary"] = sec; gp["split"] = split
(WORK / "grade_params.json").write_text(json.dumps(gp))
json.dump(rep, open(WORK / "tune_look.json", "w"))
