#!/usr/bin/env bash
# re-run of chain4b after the alpha4 remap dtype fix
cd /home/user/base_app/work && . venv/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python ../dive_grade/alpha4.py run 0 200   > alpha4_a.log 2>&1 &
python ../dive_grade/alpha4.py run 200 400 > alpha4_b.log 2>&1 &
wait; echo "alpha4 done: $(ls masks_final4/*_d.png | wc -l) masks" > chain4c.log
export PB_OUT=parts4 PB_MASK=masks_final4 PB_I=frames_I2 PB_D=frames_D2 PB_META=interp_meta2.json PB_SOFT=1.2
python ../dive_grade/parts_build.py build 0 200   > parts4_a.log 2>&1 &
python ../dive_grade/parts_build.py build 200 400 > parts4_b.log 2>&1 &
wait; echo "parts4 done: $(ls parts4/*.npz | wc -l) npz" >> chain4c.log
rm -f grade4_cache/prof.npy; python ../dive_grade/grade4.py prep > prep4.log 2>&1; echo "prep rc=$?" >> chain4c.log
echo CHAIN4C_DONE >> chain4c.log
