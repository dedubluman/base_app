#!/usr/bin/env bash
# pass 4, stages 6-8 after chain4a: diver alpha (colour-line matting on the restored frames) -> part alphas (soft seams) -> flat-field profile
cd /home/user/base_app/work && . venv/bin/activate
while ! grep -q CHAIN4A_DONE chain4a.log 2>/dev/null; do sleep 20; done
n=$(grep -c "rc=0" chain4a.log); if [ "$n" -lt 5 ]; then echo "ABORT: chain4a had failing steps" > chain4b.log; exit 1; fi
echo "chain4a ok ($n steps rc=0)" > chain4b.log
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python ../dive_grade/alpha4.py run 0 200   > alpha4_a.log 2>&1 &
python ../dive_grade/alpha4.py run 200 400 > alpha4_b.log 2>&1 &
wait; echo "alpha4 done: $(ls masks_final4/*_d.png | wc -l) masks" >> chain4b.log
export PB_OUT=parts4 PB_MASK=masks_final4 PB_I=frames_I2 PB_D=frames_D2 PB_META=interp_meta2.json PB_SOFT=1.2
python ../dive_grade/parts_build.py build 0 200   > parts4_a.log 2>&1 &
python ../dive_grade/parts_build.py build 200 400 > parts4_b.log 2>&1 &
wait; echo "parts4 done: $(ls parts4/*.npz | wc -l) npz" >> chain4b.log
rm -f grade4_cache/prof.npy; python ../dive_grade/grade4.py prep > prep4.log 2>&1; echo "prep rc=$?" >> chain4b.log
echo CHAIN4B_DONE >> chain4b.log
