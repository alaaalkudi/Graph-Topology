#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 0 1 2; do for d in ciciot2023 ddos2019 unswnb15; do
  python3 exp_calibration.py $d $s >> logs/calib.log 2>&1
done; done
echo "CALIB DONE $(date)" >> logs/queue.log
for s in 0 1 2; do for d in ciciot2023 ddos2019 unswnb15; do
  python3 exp_extra_baselines.py $d $s >> logs/extrab.log 2>&1
done; done
echo "EXTRAB DONE $(date)" >> logs/queue.log
# fixed-alpha sweep on ddos (0.5 already exists as no-alpha variant): 0.25, 0.75, 2 seeds
for s in 0 1; do for A in 0.25 0.75; do
  python3 exp_fixedalpha.py $A $s >> logs/fixeda.log 2>&1
done; done
echo "FIXEDA DONE $(date)" >> logs/queue.log
python3 alpha_probe_multi.py >> logs/alphamulti.log 2>&1
echo "PHASE F DONE $(date)" >> logs/queue.log
