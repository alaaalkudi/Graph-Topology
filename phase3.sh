#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# wait for the 10-seed runner to finish (runner.py appends ALL DONE)
while pgrep -f "runner.py jobs_seeds.txt" > /dev/null; do sleep 60; done
# C3: conditioned-alpha variant, 3 seeds x 3 datasets
: > jobs_nbr.txt
for s in 0 1 2; do for d in ciciot2023 ddos2019 unswnb15; do
  echo "--dataset $d --model adaptive --alpha-mode nbr --seed $s --hidden 128 --epochs 60 --patience 10 --tag alphanbr" >> jobs_nbr.txt
done; done
python3 runner_abl.py jobs_nbr.txt alphanbr
echo "PHASE3 DONE $(date)" >> logs/phase3.log
