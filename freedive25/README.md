# freedive25

Tools and facts for one job: a 37.8 s single-take freediving clip (GoPro, 8:7, 59.94 fps) becomes a 25 s vertical video that looks like five
reference photos. Everything below was measured on the photos, on a 1280x1120 copy of the clip and, for the trial, on the original itself: 3840x3360,
HEVC 8 bit, 120 Mbit/s, 2267 frames, the same frames as in the copy. All pixel numbers are in units of that picture. "Frame" = source frame number, "out" = position in the 25 s video.

| file | job |
|---|---|
| `fetch.py` | downloads the original from a shared iCloud Photos album |
| `run.py` | all steps, resumable |
| `plan.py` | speed map, look weights along the clip, expected diver boxes, virtual 9:16 camera |
| `sam.py`, `mask.py` | SAM 3.1 on the CPU, own passes for every picture; mirror images rejected, lost shoes, head and snorkel added, spill detected, clean edge |
| `look.py` | the five photos as LUTs (water, seabed, diver), two-scale application, class landing for skin and shorts |
| `denoise.py`, `shutter.py`, `rife.py` | temporal denoise, motion blur for the fast parts, frame interpolation for the slow ones |

## Setup

    uv venv --python 3.12 ~/dive && . ~/dive/bin/activate
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    uv pip install -e sam3 "numpy<2" opencv-python-headless scikit-image psutil pycocotools scipy pyyaml einops
    python -c "import sys; sys.path.insert(0,'freedive25'); import sam; print(sam.build())"      # once, before parallel workers
    python freedive25/fetch.py ALBUM_LINK work/original.mov      # 568 MB in under a minute; takes the original, never one of the smaller copies iCloud also keeps
    # RIFE v4.26 weights: https://huggingface.co/hzwer/RIFE/resolve/main/RIFEv4.26_0921.zip -> RIFEv4.26_0921/flownet.pkl -> work/flownet_v4.26.pkl

## Order (times: 4 CPU cores, 15 GB RAM)

| `python freedive25/run.py ...` | what it does | time |
|---|---|---|
| `probe VIDEO PHOTOS...` | file facts, warnings if it is not the expected clip, keeps `work/` out of git | seconds |
| `track` | camera motion of every frame, exposure curve, which photo is which moment, self-test of the frame reader | 2-4 min |
| `masks`, again and again until it says ALL DONE | starts two workers, waits 9 minutes, says how far they are. Seabed on the whole picture, diver on a crop; asks again by itself when the diver is cut off, ragged or runs over the rocks | 26-30 s per picture, 5-6 h for all 702 |
| `review` | contact sheets of all diver masks (24 `review_NN.jpg`) and seabed masks (6 `review_seabed_NN.jpg`), list of the suspicious ones | 3 min |
| `redo 2100,2101 [.5,.9] [x0 y0 x1 y1]` | asks again for single pictures: other crop margins, own box of the diver | 1 min each |
| `looks` | fits the five looks on the full-resolution frames, prints dE00 per class | 1 min |
| `camera` | stabilised 9:16 path from the tracked motion and the real mask boxes | seconds |
| `crops` | one Lanczos warp per picture through that camera + temporal denoise | 12 min |
| `grade` | masks, looks, class medians, halo measure | 12 min |
| `finish` | RIFE, motion blur, sharpening, grain and dither, x264 | 5 min |
| `check` | measures the decoded MP4 against the photos, writes `check_time.jpg`, `check_photoN.jpg`, `check_edgesN.jpg` | 1 min |

Everything goes to `work/dive/` (17 GB for the full run), the film to `output/freedive_25s_9x16.mp4`. `DIVE_ONLY=0,104:112,225:229,270,345,503,697,740:750` runs the whole chain on a few output
frames (`work/dive/trial.mp4`); masks made for a trial are kept. New masks, looks or camera remove the pictures that were made with the old ones: run the steps in
this order again after a `redo`. Give the tool call that runs `masks` its full ten minutes and call it again at once. The workers live on between two calls, but a cloud machine whose session sits
idle is switched off, and they with it; nothing is lost then, the next call goes on. They use about 8 GB and all four cores: no third worker and no heavy step beside them.
SAM's raw answers are kept in `work/dive/answers`: after a better rule in `mask.py`, delete `work/dive/sam` and run `masks` again, that takes minutes instead of hours.

## Reference photos

| photo | frame | time | out | shows |
|---|---|---|---|---|
| P5 | 0 | 0.00 s | 0.00 s | upright at the surface, dark exposure, white backscatter dots, bright surface |
| P4 | 714 | 11.91 s | 9.00 s | side view over rocks |
| P3 | 1038 | 17.32 s | 11.50 s | blue open water, diver lower left, rocks low |
| P2 | 1612 | 26.89 s | 16.77 s | from above over rocks, diver horizontal |
| P1 | 2148 | 35.84 s | 23.23 s | from behind, arms spread, reflection under the surface, rainbow top left |

The photos are 1060x928, aligned with their frames, with a 1-2 px bright rim at the right and bottom (`register` trims it).

Median Lab, raw frame -> photo:

| | skin | shorts | shoes, hair | seabed near | seabed far | water upper | water lower |
|---|---|---|---|---|---|---|---|
| P1 | 58 -21 -5 -> 70 0 9 | 70 -24 -14 -> 82 -7 -13 | 32 -14 -6 -> 20 -8 -6 | 39 -20 -4 -> 45 -20 -4 | 42 -19 -7 -> 44 -21 -15 | 49 -19 -5 -> 53 -19 -9 | 45 -19 -8 -> 48 -19 -21 |
| P2 | 68 -29 -1 -> 81 -2 7 | 87 -33 -18 -> 92 -10 -10 | 27 -14 -4 -> 18 -4 -2 | 45 -24 -2 -> 54 -22 -4 | 43 -23 -5 -> 52 -23 -9 | 30 -13 -14 -> 33 -9 -24 | 33 -17 -11 -> 37 -17 -18 |
| P3 | 54 -24 -5 -> 68 -4 6 | 64 -25 -16 -> 81 -9 -10 | 27 -12 -10 -> 17 -7 -9 | 40 -21 -9 -> 52 -19 -9 | - | 49 -14 -23 -> 55 -16 -30 | 35 -13 -18 -> 37 -9 -27 |
| P4 | 53 -21 -2 -> 65 1 9 | 81 -27 -17 -> 90 -6 -8 | 25 -10 -9 -> 16 -6 -8 | 43 -23 -2 -> 56 -16 2 | 40 -19 -12 -> 45 -22 -15 | 47 -14 -22 -> 51 -17 -26 | 37 -14 -17 -> 39 -14 -21 |
| P5 | 22 -9 0 -> 32 -8 2 | 35 -15 -6 -> 50 -19 -8 | 15 -7 -3 -> 15 -7 -7 | 18 -12 -5 -> 45 -21 -9 | - | 28 -12 -6 -> 37 -16 -9 | 21 -10 -10 -> 30 -12 -18 |

In words: green-teal water becomes clean cyan and azure with navy in the distance; rocks neutral stone grey-beige; skin a natural light tan; shorts clean
white with a faint cool shade; shoes and mask neutral black. Reflection, rainbow, bubbles, backscatter and the bright surface stay. P5 is darker and cooler
on purpose: skin and shorts are not warmed there.

What the fit reaches (mean dE00 of the whole picture, raw > graded):

| | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| on clean 1920 px stills of the same frames | 8.1 > 2.3 | 9.0 > 1.6 | 7.3 > 1.2 | 7.3 > 1.2 | 9.5 > 1.7 |
| in the finished MP4, made from the original | 2.2 | 1.7 | 1.2 | 1.3 | 1.8 |

Local contrast of the photos is 1.7-3.9x the raw on the rocks and 1.2-2.5x in the water. The fitted detail gains already contain it, so the grade IS the dehaze
and the clarity. The four numbers behind "local contrast ours/photo" are the bands 0.6-1.5, 1.5-4, 4-12 and 12-40 px of the 1060 px photo. The original gives .6-1.0, .7-1.0,
.8-1.0 and .9-1.1 (photo 5's seabed, a small dark patch, 1.25 in the last one). `AMOUNT` and `SIGMA` at the top of `run.py` are set for it: at the size of the film the finest detail
is already 1.4-1.9x that of the photos, the water stays free of noise, and still more sharpening lifts the first band by only .02.

No colour may appear that a photo does not contain (`gamut` in `look.py`), with one exception: dark water may be as saturated as the water one step brighter. Photo 4 is that dark only on
its rocks, and without the exception the dark corner at 3.5 s got a reddish grey stain.

Between the photos the same recipe gave these medians (Lab). A guide for the full run, not a target to force:

| source time | water | seabed | skin | shorts |
|---|---|---|---|---|
| 0.5 s | | | 40 -3 5 | 53 -16 -8 |
| 1.0 s | 53 -18 -13 | 52 -15 4 | 48 0 8 | 69 -8 -8 |
| 5.0 s | 41 -15 -15 | 38 -14 3 | 51 1 9 | |
| 8.0 s | | | 58 0 9 | 80 -6 -8 |
| 14.0 s | 53 -19 -21 | 59 -13 6 | 74 0 8 | 92 -7 -8 |
| 20.0 s | 54 -18 -23 | 59 -16 -1 | 82 -4 6 | 93 -9 -9 |
| 24.0 s | 46 -18 -22 | 54 -23 -5 | 82 -4 6 | 93 -10 -9 |
| 26.0 s | 40 -15 -21 | 55 -21 0 | 81 -2 6 | 93 -10 -10 |
| 30.0 s | 67 -19 -10 | 55 -18 0 | 82 -2 6 | 93 -10 -10 |
| 33.0 s | 63 -23 -8 | 60 -18 3 | 52 -3 4 | 82 -7 -12 |
| 36.5 s | 49 -19 0 | 53 -16 4 | 68 -3 4 | 82 -7 -12 |

A large step in the skin's median is not always a fault: at 8.6-8.8 s the raised leg turns into the light, raw L* 48 > 56, graded 57 > 68, with a* and b* unchanged. Compare with the raw picture first.

## SAM 3.1 on this diver

- Words that work: `person` .84-.99, `shorts` .74-.95, `flipper` (finds the water shoes) .61-.92, `hair` .62-.92, `hand` .71-.92, `snorkel` sometimes, `ocean floor` for the whole
  seabed, `rock` as a helper from 19 to 31 s (camera looks down, `ocean floor` drops to .26-.54). Silent: "seabed", "sea floor", "coral reef", "water shoes", "diving mask".
- The mirror image under the surface is the main trap: 1.5, 3.0-4.5 and 34-37 s. At 3.0 s the right answer has only the fourth score (.28); it is chosen because it fits the
  expected box. The rocks mirror too: a second, weak `ocean floor` answer near the surface is their reflection and is dropped, or the surface flashes brown for single frames.
- A mask that runs over the rocks happens without warning (35.0 s, score .81). The separate seabed answer shows it: overlap .076 against exactly 0 for good masks. Another crop
  margin cures it.
- An arm in the shade behind the body can come apart (8.7 s): small islands and holes, an outline 1.07-1.10 times that of the smoothed mask instead of 1.03-1.06. `ragged` sees it, the next
  crop margin cures it.
- The far hand behind the head is missing from the `person` answer at 20.0 and 21.9 s; `hand` brings it back. The head behind the raised shoe is missing at 14.0 s; `hair` (.43) brings it back,
  so islands that SAM has a name for stay, and only nameless crumbs in the foam are removed. No more than two shoes and two hands are added: a third one was a shadow on a
  rock (22.8 s) and the mirror image of a shoe (3.5 s).
- Feet in foam at 4.0 s; diver cut off by the lower picture edge at 20-23 s (almost gone at 22.0 s); dark head against dark water at 8.5 s; shoe beside the body at 33.0 s;
  from 36.8 s the head is out of the water, so the mask rightly ends at the neck.
- One mask pixel is 4-11 source px, yet the 50 % contour is off by only 1 px (median) and 3 px (95 %) of a 1920 px wide picture, measured against SAM on magnified tiles.
- Checked by eye: 140 pictures of the copy and 58 of the original, most of these at the difficult moments; all right with the rules in `mask.py`, after they had been corrected for what the
  original showed. Rebuilding these 58 from the kept answers took 95 s.

## Speed map

`python freedive25/plan.py` prints it. Slow: duck dive 0.25x (out 3.5-4.9 s), the strokes around P2 0.25x (out 16.2-17.7 s), P1 0.5x (out 22.4-24.2 s). Real time around P4 and P3.
3-4x in between. The clip ends at frame 2224 while the head breaks the surface: after that the diver leaves the water and the lens follows at 37.72 s.
The camera opens its exposure during the first second (median L* 23 to 42); `level` in `look.py` follows it.

## Tracking and camera

- Frames are read by time stamp. Counting after a seek is wrong in files with open GOPs (the B-frames before a keyframe are skipped) or with sound that starts before the picture, and a mask
  would then sit on the wrong picture. `track` tests the frames right before keyframes; its first line must say `frame-exact: True`.
- Under the surface the reflections move and the rocks do not. `plan.motion` therefore measures every step on the whole picture and on its lower part, and `plan.settle` keeps the answers that
  follow each other smoothly. Tracked on the whole picture alone, the film jumped by 72 px at 24.6 s.
- `plan.camera` finds the steadiest path that keeps the crop inside the picture and the diver inside the crop; 98 % of the diver is inside on average, roll is limited to 1.4 degrees.
- What `check` calls steadiness is the change of the background motion from one film frame to the next. Largest step with the original's own track: 1-6 px in the parts at 1.5x and slower,
  12-24 px at 3x (parallax of near rocks included), about 60 px at 4x (a real jolt of the source around 20 s). The first 2 s are too dark to measure well.
- Where the diver is stretched out horizontally (27-29 s) no 9:16 crop can hold the whole body: hands, head and trunk stay in, the feet leave. The same for a moment at 3.7 s
  (86 % inside) and 4.3 s (89 %). A crop wider than 1760 px there would leave no room above and below for the stabilisation: the vertical shake doubles.

## If the original is not 3840x3360 at 59.94 fps

Same shape but other size (for example 5312x4648): nothing to do. Other frame rate: convert `REF`, `RUNS`, `BOX`, `FPS` and the frame numbers in `run.py`. 16:9: set `W`, `H`, keep every crop
at most 9/16 of the picture height (1215 px of 3840x2160, still more than 1080), sample SAM every half second for new boxes, then widths and camera. HDR or log: bring it to BT.709 first.
