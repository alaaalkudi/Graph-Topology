#!/bin/bash
cd /home/claude/work
while read -r m sd; do
  [ -z "$m" ] && continue
  python3 exp_context_probe.py "$m" "$sd" >> probe.log 2>&1
done < jobs_probe.txt
echo "ALL DONE" >> probe.log
