#!/usr/bin/env python3
"""Steps 1-3: stabilize -> denoise -> speed ramp + frame interpolation.

Writes the final frame sequence (one PNG per output frame) to
<work_dir>/frames/f_000001.png ... ; masking and grading both read this
sequence, so masks line up 1:1 with the graded frames.

Slow-motion curve: edit `slowmo.ramp` in config.yaml, or override it right here:
"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np, yaml

# ---- speed ramp overrides (optional; config.yaml `slowmo.ramp` is the default) ----
RAMP_OVERRIDE = {}   # e.g. {"slow_max": 3.0, "hold": 3.0}
# -----------------------------------------------------------------------------------

REPO = Path(__file__).resolve().parent.parent


def load_cfg(path=None):
    cfg = yaml.safe_load(Path(path or Path(__file__).with_name("config.yaml")).read_text())
    cfg["slowmo"]["ramp"].update(RAMP_OVERRIDE)
    return cfg


def smootherstep(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (x * 6 - 15) + 10)


def slowdown(tau, r):
    """Slow-motion multiplier m(tau) (1 = normal) at source time tau (s)."""
    a = r["normal_start"]; b = a + r["ease_in"] + r["hold"]
    w = np.where(tau < a + r["ease_in"], smootherstep((tau - a) / r["ease_in"]),
                 1 - smootherstep((tau - b) / r["ease_out"]))
    w = np.where((tau >= a + r["ease_in"]) & (tau < b), 1.0, w)
    return 1 + (r["slow_max"] - 1) * w


def ramp_dense_indices(n_src, fps, dense, r):
    """Dense-frame index (src frame k <-> index k*dense) for every output frame."""
    T = (n_src - 1) / fps
    tau = np.linspace(0, T, int(T * 2000) + 1)
    O = np.concatenate([[0], np.cumsum(slowdown(tau[1:], r) * np.diff(tau))])  # output time
    n_out = int(np.floor(O[-1] * fps)) + 1
    t_out = np.arange(n_out) / fps
    tau_i = np.interp(t_out, O, tau)
    return np.clip(np.round(tau_i * fps * dense).astype(int), 0, (n_src - 1) * dense)


def ffprobe(path):
    o = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate", "-of", "json", str(path)])
    s = json.loads(o)["streams"][0]
    n, d = map(int, s["avg_frame_rate"].split("/"))
    return int(s["width"]), int(s["height"]), int(s["nb_read_frames"]), n, d


def out_size(w, h, H):
    return int(round(w / h * H / 2)) * 2, H


def main():
    cfg = load_cfg(sys.argv[1] if len(sys.argv) > 1 else None)
    work = REPO / cfg["paths"]["work_dir"]; fr_dir = work / "frames"; fr_dir.mkdir(parents=True, exist_ok=True)
    video = cfg["paths"]["video"]
    w, h, n_src, fn, fd = ffprobe(video)
    fps = fn / fd
    W, H = out_size(w, h, cfg["output"]["height"])
    dense = cfg["slowmo"]["dense_factor"]
    idx = ramp_dense_indices(n_src, fps, dense, cfg["slowmo"]["ramp"])
    done = work / "prep.done"
    if done.exists() and json.loads(done.read_text())["n_out"] == len(idx):
        print(f"[prep] already done: {len(idx)} frames"); return
    print(f"[prep] src {w}x{h} {n_src}f @ {fps:.3f} -> {W}x{H}, {len(idx)} output frames "
          f"({len(idx) / fps:.1f}s vs {n_src / fps:.1f}s source)", flush=True)

    vf = []
    st = cfg["stabilize"]
    if st["enabled"]:
        trf = work / "transforms.trf"
        if not trf.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf",
                            f"vidstabdetect=shakiness={st['shakiness']}:accuracy={st['accuracy']}:result={trf}",
                            "-an", "-f", "null", "-"], check=True)
        vf.append(f"vidstabtransform=input={trf}:smoothing={st['smoothing']}:zoom={st['zoom']}:"
                  f"optzoom={st['optzoom']}:crop={st['crop']}:interpol={st['interpol']}")
    d = cfg["denoise"]
    vf.append(f"hqdn3d={d['luma_spatial']}:{d['chroma_spatial']}:{d['luma_temporal']}:{d['chroma_temporal']}")
    vf.append(f"scale={W}:{H}:flags=lanczos")
    s = cfg["slowmo"]
    if dense > 1:
        vf.append(f"minterpolate=fps={fn * dense}/{fd}:mi_mode={s['mi_mode']}:mc_mode={s['mc_mode']}:vsbmc={s['vsbmc']}")
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-an", "-vf", ",".join(vf),
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
    want = {}
    for o, di in enumerate(idx):
        want.setdefault(int(di), []).append(o + 1)
    last = int(idx.max()); nb = W * H * 3; i = 0; written = 0; prev = None; diffs = []
    while i <= last:
        buf = p.stdout.read(nb)
        if len(buf) < nb:
            break
        f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        if prev is not None:
            diffs.append(float(np.abs(f[::4, ::4].astype(np.int16) - prev).mean()))
        prev = f[::4, ::4].astype(np.int16)
        for o in want.get(i, []):
            cv2.imwrite(str(fr_dir / f"f_{o:06d}.png"), f, [cv2.IMWRITE_PNG_COMPRESSION, 1]); written += 1
        i += 1
        if i % 100 == 0:
            print(f"[prep] dense frame {i}/{last + 1}, written {written}", flush=True)
    p.stdout.close(); p.terminate()
    # fill any tail shortfall by repeating the last decoded frame
    for o in range(1, len(idx) + 1):
        if not (fr_dir / f"f_{o:06d}.png").exists():
            cv2.imwrite(str(fr_dir / f"f_{o:06d}.png"), f, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    dd = np.array(diffs)
    print(f"[prep] done: {len(idx)} frames; dense-seq frame diff mean {dd.mean():.2f} max {dd.max():.2f} "
          f"(spike ratio {dd.max() / max(np.median(dd), 1e-6):.1f})")
    done.write_text(json.dumps({"n_out": len(idx), "W": W, "H": H, "fps": fps}))


if __name__ == "__main__":
    main()
