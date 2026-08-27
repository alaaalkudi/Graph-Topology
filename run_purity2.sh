#!/bin/bash
cd /home/claude/work
while read -r il sd; do
  [ -z "$il" ] && continue
  python3 exp_purity.py "$il" "$sd" >> purity.log 2>&1
done < jobs_purity2.txt
echo "ALL DONE" >> purity.log
