#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# wait for main grid
while ! grep -q "ALL DONE" logs/main.log; do sleep 30; done
# ---- ablations (adaptive layer variants) on all datasets, seeds 0-2
: > jobs_abl.txt
for s in 0 1 2; do for d in ciciot2023 ddos2019 unswnb15; do
  echo "--dataset $d --model adaptive --seed $s --hidden 128 --epochs 60 --patience 10 --no-gate --tag ablation" >> jobs_abl.txt
  echo "--dataset $d --model adaptive --seed $s --hidden 128 --epochs 60 --patience 10 --no-alpha --tag ablation" >> jobs_abl.txt
  echo "--dataset $d --model adaptive --seed $s --hidden 128 --epochs 60 --patience 10 --no-gate --no-alpha --tag ablation" >> jobs_abl.txt
done; done
# graph-type ablation on DDoS (host only / knn only)
for s in 0 1 2; do
  echo "--dataset ddos2019 --model adaptive --seed $s --hidden 128 --epochs 60 --patience 10 --use-knn 0 --use-host 1 --tag ablation" >> jobs_abl.txt
  echo "--dataset ddos2019 --model adaptive --seed $s --hidden 128 --epochs 60 --patience 10 --use-knn 1 --use-host 0 --tag ablation" >> jobs_abl.txt
done
python3 runner_abl.py jobs_abl.txt ablation
# ---- drift & escalation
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
