# uwskin: underwater grade with SAM 3.1 skin protection

Reference-matched underwater grade (global water/gear pass + masked skin pass), SAM 3.1 masks,
output 1920x1080 H.264 MP4. Caches live in a scratch work dir (`uwskin/common.py: WORK`); only
`output/diver_graded_1080p.mp4` (+ `output/diagnostics/*.jpg`) are deliverables.

Run order
1. `ffmpeg` decode to PNG (BT.709) -> `WORK/frames_png`; `match_refs.py`, reference-frame matching
2. `fit_global4.py` fit the global grade from the graded stills (matrix + monotone curves + smooth
   vignette field + exposure normalisation); `skin_grade.py` holds the skin model
3. `sam_run.py` SAM 3.1 keyframes (person/hair/snorkel/flipper/watch/shorts) + bidirectional tracker
   (used for frames 148-196); `sam_fix.py` detector re-detection of tracker drop-outs (`D`), dense
   detector keyframes for 196-293 (`C`); `interp_parts.py` optical-flow interpolation between detections
4. `build_masks.py` temporal (flow-gated) smoothing, skin = person - gear/hair/shorts - dark gear
   (hysteresis rule + hairline band for the dive-mask lens), guided-filter edge snap + feather
5. `render.py` two-layer grade, adaptive clarity, 1080p pillarbox, libx264 + AAC; `verify.py`,
   `diagnostics.py` checks and sheets. `find_suspects.py` flags tracker failures.
SAM 3.1 runs on CPU through the repo's `shades/sam31_cpu.py` port (needs `einops`, torch CPU).
