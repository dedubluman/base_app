# Cinematic underwater grade with SAM 3.1 masks (snorkeller + selfie stick clip)

Reproduces the look of two graded reference stills on a whole clip, with SAM 3.1
masks driving the secondary grades. Output: one H.264 MP4, source audio copied.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 0 | `cine_decode.py`, `cine_util.py` | decode all frames to `work/frames_u8.npy`; QC overlays |
| 1 | `cine_masks.py keyframes` | SAM 3.1 detector on keyframes: text `person`, `shorts`, `flipper`; the stick is decoded by SAM 3.1's interactive head from colour clicks (`cine_seeds.py`) |
| 2 | `cine_fuse.py` | keyframe detections -> mutually exclusive class masks |
| 3 | `cine_run_final.py` | optical-flow (DIS) interpolation between keyframes, guided-filter edge snap, motion-compensated temporal smoothing |
| 4 | `cine_qc.py` | flow-warped IoU, area jumps, stray components, edge flicker per class and frame |
| 5 | `cine_fit_all.py` | fit the grade on the two (original, graded) pairs + cross-validation |
| 6 | `cine_render.py` | grade in parallel, H.264 High 1080 px high, `-c:a copy` |

```bash
# frames (the clip is symlinked as inputs/dive.mov, references in inputs/refs/)
python cine_decode.py
F=$(python -c "print(','.join(map(str, range(0,433,4))))")
python cine_masks.py keyframes --frames "133,237,$F" --fins "$(python -c "print(','.join(map(str, range(0,433,8))))")"
python cine_fuse.py && python cine_run_final.py && python cine_qc.py
python cine_fit_all.py --pairs A,B --save work/grade_model
python cine_render.py --model work/grade_model --out output/NAME.mp4
```

## Findings worth knowing

* **CPU without bf16**: the repo's CPU port ran SAM in bf16, which is ~5x slower than fp32 on
  CPUs without AVX512-BF16/AMX. `shades/sam31_cpu.py` now picks fp32 automatically
  (`SAM_CPU_DTYPE=float32|bfloat16` overrides). A detector call is ~15-45 s per prompt on 4 cores.
* **Text prompts**: `person`, `shorts`, `flipper` work; `selfie stick`, `pole`, `snorkel`,
  `diving mask`, `goggles`, `hair` return nothing even at an output threshold of 0.05.
* **Tracker seeding**: seeding the multiplex tracker from clicks derived from detector masks did not
  reproduce them (IoU 0.28-0.87 after corrective clicks; the tracker's non-overlap constraint
  strips overlapping objects). Hence dense detector keyframes + flow interpolation instead.
  Flow interpolation 8 frames from a keyframe reaches IoU ~0.93 (body), so keyframes are every 4 frames.
* **Reference stills**: the two ungraded stills are source frames 133 and 237. The warm glow above the
  head in reference A is painted on that photo (same original colours map differently in B), so it is
  excluded from the fit and recreated as a tracked, luma-keyed highlight window (`GLOW`).
* **Grade fit**: degree-2 polynomial + 17^3 LUT residual + low-order screen-space gain field.
  A degree-3 polynomial flipped the hue of 8-46 % of warm bright pixels; degree 2 flips none and
  generalises better. Training keeps edge pixels (gradient-weighted); excluding them let the LUT
  extrapolate and paint magenta/green fringes on caustic stripes.
* **Skin**: luma-keyed (everything except near-black), recoloured toward the reference's skin line
  (chroma as a function of luma); chroma comes from the line, luma keeps the texture.
  There is deliberately no separate mask for the diving mask / snorkel.

## Verification helpers

Run from the repo root (they need `work/frames_u8.npy` and a fitted `work/grade_model`):

* `python scripts/cine/artifact_metric.py work/grade_model` - magenta / green-hue pixel fraction inside the body
* `python scripts/cine/collapse_metric.py work/grade_model` - hue flips and collapsed highlights on bright warm pixels
* `python scripts/cine/preview_frames.py work/grade_model out.jpg 56,150,270 2 0.3` - before/after sheet through the production code path
