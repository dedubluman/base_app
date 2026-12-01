#!/bin/bash
# Sequential SAM 3.1 keyframe segmentation of the three semantic layers (small chunks: shared 15 GB RAM limit).
cd "$(dirname "$0")/.." && source .venv/bin/activate && export PYTHONPATH=$PWD
V=inputs/dive.mov
python uwgrade/seg_sam31.py --input $V --prompt rock  --name rock  --stride 6  --det-thresh 0.3  --chunk 14 --overlap 2 --max-objects 20 || exit 1
python uwgrade/seg_sam31.py --input $V --prompt fish  --name fish  --stride 8  --det-thresh 0.15 --chunk 14 --overlap 2 --max-objects 24 || exit 1
python uwgrade/seg_sam31.py --input $V --prompt grass --name grass --stride 12 --det-thresh 0.3  --chunk 14 --overlap 2 --max-objects 4  || exit 1
echo ALL_SEG_DONE
