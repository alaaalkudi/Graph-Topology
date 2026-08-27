#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while ! grep -q "PHASE C DONE" logs/queue.log; do sleep 120; done
echo "PHASE D START $(date)" >> logs/queue.log
for s in 0 1 2; do for d in ciciot2023 unswnb15 ddos2019; do python3 exp_tuned.py $d $s >> logs/tuned.log 2>&1; done; done
echo "TUNED DONE $(date)" >> logs/queue.log
python3 exp_cost_e2e.py >> logs/cost.log 2>&1
echo "COST DONE $(date)" >> logs/queue.log
# drift window-size check (Reviewer 8): adaptive host graph, W=1024/4096, 3 seeds
for s in 0 1 2; do for W in 1024 4096; do
  python3 drift_escalation.py --exp drift --seed $s --model adaptive --use-knn 0 --use-host 1 --window $W >> logs/driftW.log 2>&1
done; done
echo "DRIFTW DONE $(date)" >> logs/queue.log
echo "PHASE D DONE $(date)" >> logs/queue.log
