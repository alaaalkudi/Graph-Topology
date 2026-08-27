#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 runner_abl.py jobs_abl2.txt ablation
for s in 0 1 2; do
  python3 drift_escalation.py --exp drift --seed $s --model adaptive --use-knn 1 --use-host 1 >> logs/drift.log 2>&1 &
  python3 drift_escalation.py --exp drift --seed $s --model mlp --use-knn 0 --use-host 0 >> logs/drift.log 2>&1 &
  wait
  python3 drift_escalation.py --exp drift --seed $s --model gat --use-knn 1 --use-host 1 >> logs/drift.log 2>&1 &
  python3 drift_escalation.py --exp drift --seed $s --model adaptive --use-knn 0 --use-host 1 >> logs/drift.log 2>&1 &
  wait
done
for s in 0 1 2; do
  python3 drift_escalation.py --exp escalation --seed $s --dataset ciciot2023 >> logs/esc.log 2>&1 &
  python3 drift_escalation.py --exp escalation --seed $s --dataset unswnb15 >> logs/esc.log 2>&1 &
  wait
done
echo "PHASE2 DONE" >> logs/phase2.log
