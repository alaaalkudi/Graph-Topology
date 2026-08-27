#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# wait for phase B
while ! grep -q "PHASE B DONE" logs/queue.log; do sleep 60; done
echo "PHASE C START $(date)" >> logs/queue.log
# metaverse 5 seeds
for s in 0 1 2 3 4; do python3 exp_metaverse.py $s >> logs/meta.log 2>&1; done
echo "META DONE $(date)" >> logs/queue.log
# adversarial 3 seeds x 3 datasets
for s in 0 1 2; do for d in ciciot2023 unswnb15 ddos2019; do python3 exp_adversarial.py $d $s >> logs/adv.log 2>&1; done; done
echo "ADV DONE $(date)" >> logs/queue.log
# gate + alpha probes (single seed each)
python3 gate_probe.py >> logs/gate.log 2>&1
echo "GATE DONE $(date)" >> logs/queue.log
# imbalance 3 seeds
for s in 0 1 2; do python3 exp_imbalance.py $s >> logs/imb.log 2>&1; done
echo "PHASE C DONE $(date)" >> logs/queue.log
