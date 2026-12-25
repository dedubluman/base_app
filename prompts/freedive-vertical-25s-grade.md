# Freediving clip: 25 s vertical video, graded to my reference photos

Turn my single-take freediving clip into one finished 25-second vertical MP4 that looks like my five reference photos. Work on your own to the end: no plan to approve, no questions, no previews. The finished video is the only thing I want back.

- **Original 4K clip:** {{VIDEO_LINK}} (a shared iCloud Photos album with this one video)
- **Reference photos:** the five graded photos attached to this message. They are frames of this same clip, already graded exactly the way the video has to look.

## What matters, in this order

1. **It looks like my photos.** Same water, rocks, skin, white shorts and contrast, at the five moments the photos show and everywhere between them.
2. **Clean masks.** Every picture gets its own mask from SAM 3.1. The diver's grade never spills into the water, the water's grade never eats into the diver: no halo, no missing shoe, no flicker.
3. **The diver stays in the vertical frame** as much as the footage allows.
4. **It moves well:** stabilised, fluid slow motion, speed ramps without jolts.
5. **It is clean and sharp:** denoised, sharpened, no banding, nothing invented.

When two of these pull in different directions, the higher one wins.

## Start with the tested tools

The code for exactly this clip is in this repository. It was tested on this very original: camera tracking of the whole clip, 58 masks checked by eye, most of them at the hardest moments, and all five photos matched in the encoded video at a mean dE00 of 1.2-2.2. The full length of 750 frames was run through on a 4K stand-in. What nobody has done yet is the complete set of real masks. Get it with

`git fetch origin claude/sweet-cori-vbezyr && git checkout FETCH_HEAD -- freedive25`

Read `freedive25/README.md` (setup, order, measured facts, target colours, known traps) and the docstrings before you run anything. Do not rewrite what works. But the tools are a starting point, not proof: when a check below fails, fix the cause in the code and never loosen the check. If the branch is missing, say so in one line and rebuild the same method from this brief.

SAM 3.1 is stored in the repo (`sam3/`, `checkpoints/sam3.1/sam3.1_multiplex.pt`, fetched by the SessionStart hook). Run it on the **CPU**. No other segmentation model, no silent fallback.

## The clip

37.8 s, one take, 3840x3360 (8:7), 59.94 fps, 2267 frames, HEVC 8 bit, 120 Mbit/s, 568 MB. The diver wears white swim shorts, black water shoes (not fins), a black mask and a snorkel with a yellow-green tip, and has dark hair.

| photo | source frame | source time | place in the 25 s | shows |
|---|---|---|---|---|
| P5 | 0 | 0.00 s | 0.00 s | upright at the surface, dark, white specks |
| P4 | 714 | 11.91 s | 9.00 s | side view over rocks |
| P3 | 1038 | 17.32 s | 11.50 s | blue open water, diver lower left |
| P2 | 1612 | 26.89 s | 16.77 s | from above over rocks, diver horizontal |
| P1 | 2148 | 35.84 s | 23.23 s | from behind, arms spread, reflection, rainbow |

The camera opens its exposure during the first second. The video ends at source frame 2224 (37.10 s), just as the head breaks the surface; the lens follows at 37.72 s.

**Speed map** (already in `plan.py`, ramps in between):

| place in the 25 s | speed | what happens |
|---|---|---|
| 0.0-2.8 s | 1.5-2.5x | upright, tips forward, kicks |
| 2.8-4.9 s | down to **0.25x** | duck dive |
| 4.9-6.8 s | 0.5-1x | sinks and glides |
| 6.8-8.5 s | 3x | swims off |
| 8.5-9.5 s | 1x | photo 4 |
| 9.5-11.0 s | 3x | swims on |
| 11.0-12.1 s | 1x | photo 3 |
| 12.1-13.5 s | 4x | the source cuts the diver off here |
| 13.5-15.6 s | 1.5x | camera looks down on the rocks |
| 15.6-17.8 s | down to **0.25x** | long strokes from above, photo 2 |
| 17.8-22.2 s | 1.5-3x | turns away, seen from behind |
| 22.2-24.2 s | **0.5x** | arms spread under the reflection, photo 1 |
| 24.2-25.0 s | 1x | rises, the head breaks the surface |

## Steps

The whole job takes about 7 hours, most of it masking. That is expected: do not shorten it by masking fewer pictures, by lowering SAM's resolution or by reusing masks.

**Stay in this turn until the video is sent.** A cloud session that sits idle is switched off, and all background work stops with it. So never end your turn to wait for something: wait in the foreground, in tool calls of up to ten minutes, again and again. Every step can be stopped and resumed.

1. **Get the original.** `python freedive25/fetch.py LINK work/original.mov` takes the 3840x3360 original out of the album; check it with `ffprobe`. Only these things justify stopping to tell me: the link does not give the file, what arrives is a smaller copy, the photos are not attached, or the SAM 3.1 weights are missing.
2. **`probe`, then `track`.** Give `probe` the video and the attached photos in any order. `track` must report frame-exact seeking and all five photos where the plan expects them.
3. **Trial.** Run the whole chain with `DIVE_ONLY=0,104:112,225:229,270,345,503,697,740:750` (24 masks, about 15 minutes) and compare with the numbers in the README. It proves your setup before the hours of masking; its masks are kept for the full run.
4. **Masks (`masks`).** For every one of the 702 source pictures the video uses: one SAM pass for the whole seabed (`ocean floor`) and one on a crop around the diver (`person`, `shorts`, `flipper` = the water shoes, `hair`, `hand`, `snorkel`). The command keeps two workers alive, waits nine minutes and reports: call it with a ten-minute tool timeout about 35-40 times in a row, until it says `ALL DONE`. Run nothing heavy beside it. Then run `review` and look at **every** contact sheet, diver and seabed, not a sample, and at every picture on its list. Known traps, in source time: the mirror image of the diver under the surface (1.5 s, 3.0-4.5 s, 34-37 s), rocks mirrored there and taken for seabed (36-37 s), feet in foam (4 s), a dark head against dark water (8.5 s), the shaded arm behind the body (8.7 s), the head behind the raised shoe (14.0 s), a hand behind the head (20.0 and 21.9 s), the diver cut off by the lower picture edge (20-23 s), a shoe beside the body (33 s), a mask running over the rocks (35 s). `redo` every wrong picture with another crop margin or box. When a kind of mistake repeats, correct the rule in `mask.py`: SAM's answers are kept, so all masks are rebuilt in minutes. Never copy a neighbour's mask of the diver.
5. **Looks (`looks`).** The colour comes from the photos themselves: each photo is registered on its own raw video frame and gives one LUT for the water, one for the seabed and one for the diver, blended along the timeline. Photo 5 was shot much darker: it rules the first second only and never enters the common prior.
6. **Camera (`camera`).** One virtual 9:16 camera does stabilisation and reframing in a single warp, 1480-1820 source px wide, so 1080x1920 always comes from more pixels, never from fewer. Hands, head and trunk stay in frame.
7. **Pictures (`crops`, `grade`).** Motion-compensated denoise first, then the grade: LUT on an edge-preserving base, fine luminance detail added back at the strength measured in the photos. This **is** the dehaze, the clarity and the contrast increase. Do not stack global dehaze, clarity, saturation or contrast on top; raise something only where the check shows less local contrast than the photos.
8. **Film (`finish`).** 750 frames at 30 fps, exactly 25.000 s: real frames wherever one exists, RIFE v4.26 for the in-between frames of the 0.25x parts, motion blur along the optical flow in the 3-4x parts. Then luminance sharpening on the diver and the rocks (none on smooth water, none across the diver's edge), fine grain and dither against banding.
9. **`check`, look, repair, repeat** until everything below holds.

## Rules

- No filter look: water clean cyan to deep azure, never milky or purple; rocks neutral grey-beige; skin a natural light tan, never orange or grey; shorts clean white, not clipped, not cream. Keep the reflection, rainbow, bubbles, white specks and bright surface.
- P5's darker, cooler skin at the start is intended. The change to the brighter look has to be invisible.
- No upscaling, no generated picture content, no borders, text, logo, music or transitions.
- No sound: the file has no audio stream at all.
- The repository is public. Never commit or push my photos, video, frames or masks, and do not open a pull request.
- Disk is limited (the work folder needs about 17 GB plus the original): delete what is no longer needed.

## Accept the video only when this is measured on the decoded MP4

- H.264 High, yuv420p, BT.709 limited range, 1080x1920, 30 fps, 750 frames, 25.000 s, no audio stream.
- **Photo match** at output frames 0, 270, 345, 503 and 697 (mean dE00 on the photo's pixels): whole picture ≤ 2.5, water ≤ 2, seabed ≤ 3.5, shorts ≤ 2.5, skin ≤ 4.5. Median L*, a* and b* of skin and shorts within 3 of the photo. The trial on the original reached all of this; the finished video must not be worse.
- **Local contrast** against the photo in water, seabed and diver: 0.8-1.15 for detail of 4-40 px, measured at photo size (photo 5's seabed, a small dark patch, may reach 1.3). For finer detail as close to 1 as the footage gives, never by amplifying noise.
- **Between the photos** the class medians stay close to the table in the README. No visible colour step or pumping anywhere, above all at 0-1.3 s, 13-17 s, 19-27 s and 30-34 s of the source.
- **Masks:** at 100 % zoom no spill, hole, lost limb or halo at the diver's edge, at all the traps above and in every slow-motion part. The ring of water around the diver is at most 3 L* brighter or darker than in the raw picture.
- **Motion:** from one frame to the next the background motion changes by at most 8 px in the parts at 1.5x or slower (from 2 s on; before that the picture is too dark to measure). The faster parts look fluid; the one real jolt of the source, around 20 s, hides in the 4x part. No doubled edges, no warped fingers or snorkel, no pulsing sharpness between real and interpolated frames.
- **Framing:** on average at least 95 % of the diver inside the frame. The known exceptions are 3.7-4.3 s and 27-29 s of the source (stretched out wider than any 9:16 crop) and 20-23 s (cut off by the source itself).
- **By eye:** look at the time sheet, the photo comparisons, the edge crops and at least 60 full-size frames of the final file. If a frame looks worse than my photos, find out why and fix it, even when the numbers pass.

## Finish

Send me only `output/freedive_25s_9x16.mp4` with the file tool. If the tool refuses its size, encode once more from the finished frames at the highest bitrate that fits. Close with two or three sentences in Turkish: what I am looking at and, honestly, anything that could not be reached.
