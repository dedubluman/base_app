"""The heavy stages: mask assembly, fit, render, verify."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from . import fit as F
from . import look as K
from .pipeline import REPO, Context
from .sam_masks import load_samples
from .shots import LUMA, Segment, load_small_frames
from .stabilise import VERSION as STAB_VERSION
from .stabilise import Flow, flicker_metrics, refine_mask, stabilise_segment
from fractions import Fraction

from .video import Encoder, ffprobe_summary, iter_frames, probe

REGION_NAMES = ("rock", "reef", "water")


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------
# mask assembly: SAM samples -> stabilised soft region masks for every frame
# --------------------------------------------------------------------------

def build_regions(ctx: Context) -> dict[str, np.ndarray]:
    """Returns {region: uint8 (T, mh, mw)} (0..255 soft masks). Cached in
    ``cache/regions.npz`` together with ``cache/mask_report.json``."""
    f_npz, f_rep = ctx.cache / "regions.npz", ctx.cache / "mask_report.json"
    key = json.dumps([STAB_VERSION, ctx.cfg.sam.concepts, ctx.cfg.sam.stride, ctx.cfg.stabilise.__dict__,
                      ctx.cfg.segmenting.__dict__, ctx.cfg.sam.mask_width], sort_keys=True,
                     default=list)
    if f_npz.exists() and f_rep.exists():
        rep = json.loads(f_rep.read_text())
        if rep.get("key") == key:
            z = np.load(f_npz)
            return {k: z[k] for k in z.files}

    cfg, log = ctx.cfg, ctx.log
    small = load_small_frames(ctx.cache)
    mw = cfg.sam.mask_width
    mh = int(round(ctx.info.height * mw / ctx.info.width))
    flow = Flow(small, (mh, mw))
    T = ctx.n
    reg = {r: np.zeros((T, mh, mw), np.float32) for r in REGION_NAMES}
    raw = {r: np.zeros((T, mh, mw), np.float32) for r in REGION_NAMES}   # naive baseline
    report = {"key": key, "concepts": {}}
    t0 = time.time()
    for c in cfg.sam.concepts:
        for si in c["segments"]:
            seg = ctx.segs[si]
            samples = load_samples(ctx.cache, c, si, seg, cfg)
            soft, rep = stabilise_segment(samples, seg, flow, cfg.stabilise, cfg.sam.stride)
            reg[c["region"]][seg.start:seg.end + 1] = np.maximum(
                reg[c["region"]][seg.start:seg.end + 1], soft)
            # baseline = what you would get by holding the nearest SAM sample
            idx = np.array(sorted(samples))
            for t in range(seg.start, seg.end + 1):
                u = int(idx[np.argmin(np.abs(idx - t))])
                raw[c["region"]][t] = np.maximum(raw[c["region"]][t], samples[u] > 0)
            report["concepts"][f"{c['name']}@seg{si}"] = {
                "samples": rep["samples"], "pops": rep["pops"],
                "mean_area": round(float(soft.mean()), 4)}
            log(f"[masks] {c['name']} seg{si}: {rep['samples']} samples, "
                f"pops {rep['pops']}, mean area {soft.mean():.3f}")

    # shots without an explicit water concept: water = complement of rock/reef
    covered = np.zeros(T, bool)
    for c in cfg.sam.concepts:
        if c["region"] == "water":
            for si in c["segments"]:
                covered[ctx.segs[si].start:ctx.segs[si].end + 1] = True
    for seg in ctx.segs:
        if seg.kind != "shot":
            continue
        sl = slice(seg.start, seg.end + 1)
        if not covered[sl].any():
            reg["water"][sl] = 1.0 - np.maximum(reg["rock"][sl], reg["reef"][sl])
            raw["water"][sl] = 1.0 - np.maximum(raw["rock"][sl], raw["reef"][sl])
    # transition zones: smooth cross-fade between the neighbouring shots' masks
    for k, seg in enumerate(ctx.segs):
        if seg.kind != "transition" or k == 0 or k == len(ctx.segs) - 1:
            continue
        a, b = ctx.segs[k - 1].end, ctx.segs[k + 1].start
        for r in REGION_NAMES:
            for t in range(seg.start, seg.end + 1):
                s = float(_smoothstep((t - a) / (b - a)))
                reg[r][t] = (1 - s) * reg[r][a] + s * reg[r][b]
                raw[r][t] = (1 - s) * raw[r][a] + s * raw[r][b]

    # stability metrics, stabilised vs naive hold, per region
    shot_segs = [s for s in ctx.segs if s.kind == "shot"]
    report["flicker"] = {}
    for r in REGION_NAMES:
        if reg[r].max() <= 0:
            continue
        mine = flicker_metrics(reg[r], flow, shot_segs)
        base = flicker_metrics(raw[r], flow, shot_segs)
        report["flicker"][r] = {
            "stabilised": {k: round(v, 5) for k, v in mine.items() if not k.endswith("frame")},
            "naive_hold": {k: round(v, 5) for k, v in base.items() if not k.endswith("frame")}}
        log(f"[masks] flicker {r}: warp_err {base['warp_err_mean']:.4f} (naive) -> "
            f"{mine['warp_err_mean']:.4f}; max area step {base['max_area_step']:.4f} -> "
            f"{mine['max_area_step']:.4f}")
    out = {r: (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8) for r, m in reg.items()}
    np.savez_compressed(f_npz, **out)
    f_rep.write_text(json.dumps(report, indent=1))
    log(f"[masks] assembled in {time.time() - t0:.0f}s")
    return out


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------

def do_fit(ctx: Context, regions_only: bool = False) -> None:
    log, cfg = ctx.log, ctx.cfg
    pairs = F.load_pairs(REPO / "uwgrade" / "refs", ctx.smooth, cfg.tone.gain_limits, ctx.stats)
    regions = build_regions(ctx)       # SAM masks of the two reference frames
    masks = {}
    for pr in pairs:
        masks[pr["name"]] = {r: regions[r][pr["frame"]] > 127 for r in REGION_NAMES
                             if (regions[r][pr["frame"]] > 127).mean() > 0.01}
    F.set_region_masks(pairs, masks)
    log("[fit] region masks on the reference frames: "
        + ", ".join(f"{pr['name']}:{ {r: round(float(m.mean()), 2) for r, m in pr['masks'].items()} }"
                    for pr in pairs))
    if regions_only:      # keep the fitted base, refit only the regional offsets
        p, _ = K.load_params(REPO / cfg.look.params_file)
        log("[fit] regions only: base parameters kept from the params file")
    else:
        p = F.fit_base(pairs, log=log)
    deltas = F.fit_regions(pairs, p, log=log)
    out = REPO / cfg.look.params_file
    K.save_params(p, out, deltas)
    log(f"[fit] wrote {out}")
    sc = F.score(pairs, p, deltas)
    (ctx.cache / "fit_score.json").write_text(json.dumps(sc, indent=1))
    log("[fit] score " + json.dumps(sc))


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------

def _grain(h: int, w: int, rng: np.random.Generator, size: float) -> np.ndarray:
    n = rng.standard_normal((h, w), dtype=np.float32)
    n = cv2.GaussianBlur(n, (0, 0), size * 0.6)
    return n / max(float(n.std()), 1e-6)


def grade_frame(x: np.ndarray, t: int, ctx: Context, p: dict, luts: K.LutSet,
                regions: dict[str, np.ndarray] | None, rng: np.random.Generator) -> np.ndarray:
    cfg = ctx.cfg
    h, w, _ = x.shape
    ped = ctx.smooth["chan_lo"][t]
    med = float(ctx.smooth["luma_q"][t][4])
    x0 = K.adapt(x, ped, med, p, cfg.tone.gain_limits,
                 med_raw=float(ctx.stats["luma_q"][t][4]))

    # --- soft region weights (partition of unity) -------------------------
    if regions is None:                                  # only for look tests
        wts = {"base": np.ones((h, w), np.float32)}
    else:
        wr = {r: refine_mask(regions[r][t].astype(np.float32) / 255.0, x, cfg.stabilise, (h, w))
              for r in REGION_NAMES}
        wk = {"rock": wr["rock"]}
        wk["reef"] = np.minimum(wr["reef"], 1 - wk["rock"])
        wk["water"] = np.minimum(wr["water"], 1 - wk["rock"] - wk["reef"])
        wk["base"] = np.clip(1 - wk["rock"] - wk["reef"] - wk["water"], 0, 1)
        wts = wk
    s = cfg.look.region_strength
    if s != 1.0 and "rock" in wts:                       # blend toward base
        for k in ("rock", "reef", "water"):
            wts["base"] = wts["base"] + (1 - s) * wts[k]
            wts[k] = s * wts[k]

    out = np.zeros((h, w, 3), np.float32)
    for name, wt in wts.items():
        if float(wt.max()) < 0.003:
            continue
        out += luts.apply(x0, name) * wt[..., None]

    # --- specular key: small bright blobs get the warm "spec" variant ------
    key = K.specular_key(x0, F.SPEC_SIGMA_FRAC * w)
    if "rock" in wts:
        key = key * np.clip(1 - wts["rock"] - wts["reef"], 0, 1)
    if float(key.max()) > 0.01:
        out += (luts.apply(x0, "spec") - out) * key[..., None]

    # --- local contrast: rock micro-contrast, crisp particles in water ----
    if regions is not None:
        amt = (cfg.look.clarity_rock * (wts["rock"] + wts["reef"])
               + cfg.look.clarity_water * (wts["water"] + wts["base"]))
        r = max(0.8, cfg.look.clarity_radius_frac * w)
        y = out @ LUMA
        d = y - cv2.GaussianBlur(y, (0, 0), r)
        d = 0.10 * np.tanh(d / 0.10)                     # soft limit: no halos on bubbles
        out = out + (amt * d)[..., None]

    # --- film grain: luma dependent, strongest in shadows / mids ----------
    if cfg.look.grain > 0:
        y = np.clip(out @ LUMA, 0, 1)
        amp = cfg.look.grain * (0.25 + 0.75 * 4 * y * (1 - y))
        g = _grain(h, w, rng, cfg.look.grain_size)
        gc = _grain(h, w, rng, cfg.look.grain_size * 1.6)
        out = out + (amp * g)[..., None] + (0.25 * amp * gc)[..., None] * np.array(
            [0.6, -0.3, 0.7], np.float32)
    return np.clip(out, 0, 1)


def do_render(ctx: Context, out_path: Path, max_frames: int | None = None,
              allow_no_masks: bool = False, keep_cache: bool = False) -> Path:
    cfg, log = ctx.cfg, ctx.log
    p, deltas = K.load_params(REPO / cfg.look.params_file)
    luts = K.LutSet(p, deltas, n=cfg.look.lut_size)
    regions = None
    try:
        regions = build_regions(ctx)
    except FileNotFoundError as e:
        if not allow_no_masks:
            raise RuntimeError("SAM masks are missing; run the `sam` stage first") from e
        log("[render] WARNING: no SAM masks, rendering the base look only (test)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial.mp4")
    enc = Encoder(ctx.video, tmp, ctx.info, cfg.encode)
    n = ctx.n if max_frames is None else min(ctx.n, max_frames)
    log(f"[render] {n} frames -> {out_path.name} (canvas {enc.out_size[0]}x{enc.out_size[1]}, "
        f"crf {cfg.encode.crf})")
    t0 = time.time()
    try:
        for t, frame in enumerate(iter_frames(ctx.video, ctx.info)):
            if t >= n:
                break
            rng = np.random.default_rng(1000 + t)         # deterministic, new every frame
            enc.write(grade_frame(frame, t, ctx, p, luts, regions, rng))
            if t % 20 == 0 or t == n - 1:
                el = time.time() - t0
                log(f"[render] frame {t + 1}/{n}  {el / (t + 1):.2f}s/frame  "
                    f"ETA {el / (t + 1) * (n - t - 1) / 60:.1f} min")
        enc.close()
    except BaseException:
        enc.proc.kill()
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out_path)
    log(f"[render] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) "
        f"in {(time.time() - t0) / 60:.1f} min")
    return out_path


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------

def _decode_small(path: Path, info, width: int = 270) -> np.ndarray:
    return np.stack([np.clip(f, 0, 1) for f in iter_frames(path, info, scale_w=width)])


def do_verify(ctx: Context, out_path: Path) -> bool:
    log = ctx.log
    ok, checks = True, {}

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        checks[name] = {"pass": bool(passed), "detail": detail}
        log(f"[verify] {'PASS' if passed else 'FAIL'} {name}: {detail}")

    # 1. the file is what was asked for
    d = ffprobe_summary(out_path)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    a = [s for s in d["streams"] if s["codec_type"] == "audio"]
    src = ctx.info
    want_w, want_h = (src.width, src.height) if not ctx.cfg.encode.size else tuple(
        int(x) for x in ctx.cfg.encode.size.lower().split("x"))
    check("container", out_path.suffix == ".mp4" and "mp4" in d["format"]["format_name"],
          d["format"]["format_name"])
    check("codec", v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p",
          f"{v['codec_name']} {v.get('profile')} {v['pix_fmt']}")
    check("resolution", (int(v["width"]), int(v["height"])) == (want_w, want_h),
          f"{v['width']}x{v['height']} (1080p class: short side "
          f"{min(int(v['width']), int(v['height']))})")
    check("frame_rate_and_count",
          abs(float(Fraction(v["r_frame_rate"])) - float(src.fps)) < 1e-3
          and int(v.get("nb_frames", -1)) == src.n_frames,
          f"{v['r_frame_rate']} fps, {v.get('nb_frames')} frames (source {src.n_frames})")
    check("duration", abs(float(d["format"]["duration"]) - src.duration) < 0.15,
          f"{float(d['format']['duration']):.3f}s vs source {src.duration:.3f}s")
    check("audio", bool(a) == src.has_audio, "present" if a else "absent")
    stem = out_path.stem.split("_graded")[0]
    others = [p for p in out_path.parent.glob(stem + "*") if p != out_path]
    check("single_deliverable", not others,
          f"{out_path.name} is the only output for '{stem}'" if not others
          else f"extra files: {[p.name for p in others]}")

    # 2. mask stability (from the assembled-mask report)
    rep = json.loads((ctx.cache / "mask_report.json").read_text())
    for r, m in rep["flicker"].items():
        s, n = m["stabilised"], m["naive_hold"]
        check(f"mask_stability_{r}",
              s["warp_err_mean"] <= n["warp_err_mean"] + 1e-6
              and s["max_area_step"] <= max(n["max_area_step"], 0.01),
              f"motion-compensated change {n['warp_err_mean']:.4f} -> {s['warp_err_mean']:.4f}, "
              f"area jitter {n['area_jitter_rms']:.5f} -> {s['area_jitter_rms']:.5f}, "
              f"max single-frame area step {s['max_area_step']:.4f}")

    # 3. colour continuity of the render (mean colour trajectory vs the source)
    oinfo = probe(out_path)
    outf = _decode_small(out_path, oinfo)
    srcf = np.load(ctx.cache / "small.npy").astype(np.float32) / 255.0
    n = min(len(outf), len(srcf))

    def traj(f):
        lab = K.rgb_to_oklab(f.reshape(len(f), -1, 3).mean(1))
        return lab * 100.0
    to, ts = traj(outf[:n]), traj(srcf[:n])
    do, ds = np.linalg.norm(np.diff(to, axis=0), axis=1), np.linalg.norm(np.diff(ts, axis=0), axis=1)
    stable = np.ones(n - 1, bool)
    for s_ in ctx.segs:
        if s_.kind == "transition":
            stable[max(0, s_.start - 2):s_.end + 2] = False   # splash: content really changes
    ratio = do[stable] / np.maximum(ds[stable], 0.05)
    check("colour_continuity",
          float(np.percentile(do[stable], 99)) < 3.0 * max(float(np.percentile(ds[stable], 99)), 0.5),
          f"mean-colour step (OKLab x100) p99 {np.percentile(do[stable], 99):.2f} graded vs "
          f"{np.percentile(ds[stable], 99):.2f} source; max {do[stable].max():.2f}; "
          f"graded/source step ratio median {np.median(ratio):.2f}")
    # shot-to-shot: the grade must bring both shots to a comparable tone
    yo = np.array([np.median(f @ LUMA) for f in outf[:n]])
    ysrc = np.array([np.median(f @ LUMA) for f in srcf[:n]])
    shots = [s_ for s_ in ctx.segs if s_.kind == "shot"]
    med_out = [float(np.median(yo[s_.start:s_.end + 1])) for s_ in shots]
    med_src = [float(np.median(ysrc[s_.start:s_.end + 1])) for s_ in shots]
    check("shot_tone_match", (max(med_out) - min(med_out)) <= (max(med_src) - min(med_src)) + 0.02,
          f"median luma per shot: source {np.round(med_src, 3).tolist()} -> graded "
          f"{np.round(med_out, 3).tolist()}")
    # clipping, split into what actually destroys picture
    whiteout = np.array([(f.min(-1) > 0.985).mean() for f in outf])     # all channels gone
    chan_sat = np.array([(f.max(-1) > 0.995).mean() for f in outf])     # any channel at the ceiling
    chan_src = (srcf[:n].max(-1) > 0.995).mean((1, 2))
    check("clipping_whiteout", whiteout.max() < 0.01,
          f"max fraction of pixels with ALL channels > 0.985: {whiteout.max():.4f} "
          f"(frame {int(whiteout.argmax())})")
    check("clipping_channel", chan_sat.max() < 0.04,
          f"max fraction with any channel at the ceiling: {chan_sat.max():.4f} "
          f"(frame {int(chan_sat.argmax())}; source there {chan_src[int(chan_sat.argmax())]:.4f})")
    black = np.array([(f.max(-1) < 0.004).mean() for f in outf])
    check("crushed_blacks", black.max() < 0.12, f"max fraction of pure-black pixels {black.max():.4f}")
    # neon: OKLab chroma in the water hues (green..blue, 110-270 deg) of every
    # 3rd frame. sRGB cyan peaks at 0.155; the references' richest teal is ~0.10.
    # Warm hues (amber bubbles, coral flare discs) are intended and only reported.
    water_over, water_p, warm_p = [], [], []
    for f in outf[:n:3]:
        lab = K.rgb_to_oklab(f.reshape(-1, 3))
        c = np.hypot(lab[:, 1], lab[:, 2])
        h = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
        w = (h >= 110) & (h <= 270)
        water_over.append(float(((c > 0.13) & w).mean()))
        water_p.append(float(np.percentile(c[w], 99.9)) if w.any() else 0.0)
        warm_p.append(float(np.percentile(c[~w], 99.9)) if (~w).any() else 0.0)
    check("no_neon_water", max(water_over) < 0.005 and max(water_p) < 0.14,
          f"water hues: worst-frame fraction with chroma > 0.13 {max(water_over):.4f}, "
          f"worst 99.9th-percentile chroma {max(water_p):.3f} (references ~0.10; "
          f"warm hues, information only: {max(warm_p):.3f})")

    # 4. reference match on the two reference frames of the render
    pairs = F.load_pairs(REPO / "uwgrade" / "refs", ctx.smooth, ctx.cfg.tone.gain_limits, ctx.stats)
    full = {pr["frame"]: pr for pr in pairs}
    qc = ctx.cache / "qc"
    qc.mkdir(exist_ok=True)
    tiles = []
    for pr in pairs:
        got = np.clip(next(f for i, f in enumerate(iter_frames(out_path, oinfo, scale_w=F.FIT_W))
                           if i == pr["frame"]), 0, 1)
        got = cv2.resize(got, (F.FIT_W, F.FIT_H), interpolation=cv2.INTER_AREA)
        a_, b_ = F.stats_vector(got), F.stats_vector(pr["ref"])
        q = len(F.QS)
        mae = [float(np.abs(a_[c * q:(c + 1) * q] - b_[c * q:(c + 1) * q]).mean()) for c in range(3)]
        check(f"reference_match_{pr['name']}", max(mae) < 0.08,
              f"per-channel quantile MAE (R,G,B) {np.round(mae, 3).tolist()}; "
              f"mean RGB {np.round(got.reshape(-1, 3).mean(0), 3).tolist()} vs reference "
              f"{np.round(pr['ref'].reshape(-1, 3).mean(0), 3).tolist()}")
        tiles.append(np.hstack([pr["src"], got, pr["ref"]]))
    cv2.imwrite(str(qc / "reference_match.jpg"),
                cv2.cvtColor((np.vstack(tiles) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    # contact sheet over the whole render (every 14th frame)
    idx = list(range(0, n, 14))
    sheet = [cv2.resize(outf[i], (135, 240), interpolation=cv2.INTER_AREA) for i in idx]
    while len(sheet) % 7:
        sheet.append(np.zeros_like(sheet[0]))
    rows = [np.hstack(sheet[i:i + 7]) for i in range(0, len(sheet), 7)]
    cv2.imwrite(str(qc / "contact_sheet.jpg"),
                cv2.cvtColor((np.vstack(rows) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    (ctx.cache / "verify_report.json").write_text(json.dumps(checks, indent=1))
    log(f"[verify] {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}; QC images in {qc}")
    return ok


def cleanup(ctx: Context, keep_cache: bool = False) -> None:
    """Drop the bulky temporaries (extracted JPEG frames, small-frame cache).
    The SAM mask cache, reports and QC images stay in the (git-ignored) cache
    folder so a re-render never needs SAM again."""
    if keep_cache:
        return
    for name in ("sam_frames", "sam_chunk_tmp"):
        shutil.rmtree(ctx.cache / name, ignore_errors=True)
    (ctx.cache / "small.npy").unlink(missing_ok=True)
