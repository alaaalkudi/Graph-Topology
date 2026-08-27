#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 runner_abl.py jobs_A.txt main   >> logs/phaseA.log 2>&1
echo "PHASE A DONE $(date)" >> logs/queue.log
python3 runner_abl.py jobs_B.txt sens   >> logs/phaseB.log 2>&1
echo "PHASE B DONE $(date)" >> logs/queue.log
