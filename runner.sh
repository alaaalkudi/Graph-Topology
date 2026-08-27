#!/bin/bash
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cat jobs_main.txt | xargs -P 2 -I{} sh -c 'python3 experiment.py {} 2>&1 | grep -v -i warn >> logs/main.log'
echo "ALL DONE $(date)" >> logs/main.log
