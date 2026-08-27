#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while ! grep -q "PHASE D DONE" logs/queue.log; do sleep 120; done
echo "PHASE E START $(date)" >> logs/queue.log
python3 runner_abl.py jobs_E.txt sens >> logs/phaseE.log 2>&1
echo "PHASE E DONE $(date)" >> logs/queue.log
