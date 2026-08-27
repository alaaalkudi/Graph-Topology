#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 runner_abl.py jobs_G.txt leakage >> logs/phaseG.log 2>&1
echo "PHASE G DONE $(date)" >> logs/queue.log
