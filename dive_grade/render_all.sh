#!/usr/bin/env bash
# render all 400 frames of the pass-4 grade with two background workers (even / odd frames).  usage: render_all.sh [outdir]   (default frames_G4)
cd /home/user/base_app/work && . venv/bin/activate
OUT=${1:-frames_G4}; export OMP_NUM_THREADS=2 OPENCV_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nohup python ../dive_grade/grade4.py run "$(seq -s, 0 2 399)" "$OUT" > g4_a.log 2>&1 &
nohup python ../dive_grade/grade4.py run "$(seq -s, 1 2 399)" "$OUT" > g4_b.log 2>&1 &
echo "[render_all] started workers for $OUT"
