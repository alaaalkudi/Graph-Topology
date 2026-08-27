#!/bin/bash
cd /home/claude/work
while IFS= read -r args; do
  [ -z "$args" ] && continue
  python3 experiment.py $args >> hold.log 2>&1
done < jobs_hold.txt
echo "ALL DONE HOLD" >> hold.log
