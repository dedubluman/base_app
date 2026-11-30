# uwgrade: reference-matched underwater grade with SAM 3.1 region masks

Grades an underwater clip (cave entrance → splash → bubbles and reef) so it
matches two reference stills, and renders **one** deliverable: an H.264
`.mp4` (`libx264`, High, `yuv420p`, BT.709, CRF 17, source audio copied).

```
python -m uwgrade all --input inputs/reef_cave.mov          # -> output/reef_cave_graded.mp4
python -m uwgrade render --input inputs/reef_cave.mov       # re-render (SAM + fit cached)
python -m uwgrade render -i inputs/reef_cave.mov --size 1920x1080 --fit cover   # landscape canvas
python -m uwgrade.tests.test_uwgrade                        # synthetic self-checks, no SAM needed
```

Install: see `README_three_shades.md` (Python 3.12, torch, `pip install -e sam3/`),
plus `einops`. No GPU is needed: `shades/sam31_cpu.py` runs SAM 3.1 on the CPU.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| analyse | `shots.py` | One decode pass at 270 px: per-frame luma/channel statistics and histogram distance. Frame-to-frame jumps split the clip into **segments** (stable shots and transition zones; here: cave `0–157`, camera plunging through the surface `158–161`, underwater `162–281`). |
| sam | `sam_masks.py` | SAM 3.1 per (concept, segment, chunk). See "Anti-drift" below. |
| masks | `stabilise.py`, `stages.build_regions` | Flow-aligned temporal fusion, pop detection, clean-up → one soft mask per frame and region (`rock`, `reef`, `water`). |
| fit | `fit.py` | Fits the look to the two reference pairs; per-region offsets use the SAM masks of the reference frames. |
| render | `look.py`, `stages.py` | Per-frame adaptation → region-blended 3D LUTs → specular key → local contrast → grain → 16-bit pipe → x264. |
| verify | `stages.do_verify` | ffprobe spec, mask stability, colour continuity, clipping, reference match, contact sheets. |

### SAM 3.1 concepts

Probed on this clip's frames before committing compute (text concepts behave
very differently):

| Concept | Result |
|---|---|
| `cave wall` / `rock wall` | one instance, ~54 % of the cave frame, edge on the waterline and cave mouth |
| `rock`, `rocks`, `cliff` | missed the big rock mass entirely (only a ledge) |
| `water` | cave: 0.89 confidence, 29 %; underwater: flips between "nothing" and "the whole frame" |
| `reef` | 0.67, the reef edge at the bottom of the last frame. It is only on screen in the final ~3 frames, and SAM tracks what a session's first frame shows (a later arrival must pass a stricter new-detection test), so this concept runs **backward from the end of the shot** (`"reverse": true`, `"prob": 0.4`) |
| `bubbles` | finds the large bokeh bubbles; thousands of particles are not trackable |

So: `cave_wall` + `water` on the cave shot, `reef` on the underwater shot,
water there = complement of reef. Bubbles, particles and glints are handled by a
photometric **specular key** (local contrast), which is what they are.

### Anti-drift

* **Segments** are never tracked across or smoothed across (cut / splash).
* **Fresh detections**: every SAM session is prompted on its own first frame and
  covers at most 24 sampled frames (overlapping chunks), so error cannot accumulate.
* **Union of instances**: a region never depends on object ids that may change.
* **Stride**: SAM runs on every 3rd frame; all frames are produced by fusing the
  neighbouring samples warped with DIS optical flow (weights: temporal
  Gaussian × forward/backward flow consistency).
* **Pop check**: a sample that disagrees with the flow-aligned consensus of its
  neighbours (IoU < 0.82) is eliminated greedily (worst first) and replaced by
  the consensus. It is only judged when neighbours on **both** sides exist and
  agree with each other (IoU ≥ 0.6): otherwise the change is real (the reef
  entering the frame, the first/last sample of a shot) and the sample is kept.
  Tested by corrupting samples on purpose (tracker loss, a 70/90 px drift,
  garbage): all detected and repaired to IoU ≥ 0.99 on real SAM data, ≥ 0.9 on
  the synthetic test; and by an object that appears late (must *not* be dropped).
* **Edges**: hole/speck clean-up, guided-filter refinement against the frame at
  mask resolution (constant interiors untouched, so bubbles cannot leak in),
  bicubic upsampling and a Gaussian feather; regions are a partition of unity.

### The look

OKLab, shared by both scenes: per-channel curves (red is gated hard: navy-teal
shadows, warm highlights), S-curve, navy-teal shadow tint, amber highlight tint
that only reaches **low-chroma** highlights (saturated cyan stays cyan), a smooth
chroma ceiling in the cyan-teal hues (no neon), green→teal and olive→brown hue
management, lightness soft-knee. Before it, `adapt` removes veiling light per
channel *only in shadows and lower mids* and pulls exposure partly toward a common
level using statistics smoothed inside each shot; the splash interpolates between
the neighbouring shots, and the gain can never exceed what a frame's own
brightness allows (no foam clipping).

Regional behaviour = small fitted offsets on top of the shared base:
`rock` (contrast, teal-grey shadows with gold highlights), `reef` (darker, less
green), `water` (deeper, calmer). `spec` = warmer variant switched on by the local
contrast key (bubbles, particles, glints), suppressed on rock.

### Fitting

`fit.py` compares the production path against each reference through
alignment-free statistics (per-channel quantiles, mean colour and saturation per
luminance band, a coarse colour layout). Stage 1 fits one parameter set to both
scenes; stage 2 fits regional offsets inside the SAM masks. Powell on a soft-L1
cost (the statistics are piecewise smooth; finite-difference Jacobians stalled).
Some values are *priors*, not fits, because two stills cannot determine them
(exposure-pull strength, highlight chroma gate); bounds keep the optimiser from
buying statistics with ugly looks (olive highlights, beige water).

## Results on `reef_cave.mov` (1080×1920, 282 frames, 29.97 fps, 9.41 s)

CPU only (4 cores, no GPU): SAM 3.1 took ~62 min for 214 sampled frames
(13–25 s per frame, ~8 GB RAM); fit ~5 min; render 6 min; verify < 1 min.

| Check (`python -m uwgrade verify`) | Result |
|---|---|
| Container / codec | `.mp4`, H.264 High, `yuv420p`, BT.709 tagged, CRF 17, AAC copied; full decode is clean |
| Frames / duration | 282 / 282, 9.409 s |
| Mask motion-compensated change (naive hold → stabilised) | rock 0.0021 → 0.0005, water 0.0020 → 0.0010 |
| Mask area jitter (RMS of 2nd difference) | rock 0.0030 → 0.0001, water 0.0073 → 0.0021 |
| Pops flagged on the real SAM output | none (and the sabotage tests catch injected ones) |
| Mean-colour step between frames (OKLab ×100, p99) | 2.22 graded vs 1.81 source (ratio of medians 0.90) |
| Shot tone match (median luma) | source 0.32 / 0.40 → graded 0.218 / 0.216 |
| All-channel white-out / pure black | 0.0000 / 0.0000 of pixels at worst |
| Any channel at the ceiling | ≤ 3.3 % (foam frame 159; the source has 7.4 % there) |
| Water-hue chroma (neon check) | 99.9th percentile 0.125 (references ~0.10; sRGB cyan peaks at 0.155) |
| Reference frames 133 / 281 | per-channel quantile MAE (R,G,B) 0.032 / 0.033 / 0.020 and 0.075 / 0.029 / 0.021 |

Known limits: the bubble reference's red channel is the loosest match (0.075);
the references contain relighting and ripples that a per-pixel colour function
cannot invent; some bubble rims keep the source's own blue lens fringing; the
reef region only exists in the last ~3 frames, so its darkening fades in over the
final 0.15 s.

### Output size

The source is portrait (1080×1920), so the default output keeps that size: it
is "1080p" in the short-side sense and keeps the whole picture. For a literal
1920×1080 canvas (SAM and the fit are cached, so this is only a 6-minute render):

```
python -m uwgrade render -i inputs/reef_cave.mov --size 1920x1080 --fit contain   # pillarbox
python -m uwgrade render -i inputs/reef_cave.mov --size 1920x1080 --fit cover     # crop to a 16:9 band
```

## Files

* `uwgrade/look_params.json`: the fitted look (committed; `python -m uwgrade fit` rewrites it)
* `uwgrade/refs/`: the two reference pairs and the frame indices they come from
* `.cache/uwgrade/<clip>/`: SAM chunk cache, masks, reports, QC images, log (git-ignored)
* `output/<clip>_graded.mp4`: the only deliverable
