#!/bin/bash
cd /home/claude/work
cat jobs_purity.txt | xargs -P 2 -L 1 bash -c 'python3 exp_purity.py $0 $1 >> purity.log 2>&1'
echo "ALL DONE" >> purity.log
