#!/bin/bash
cd /home/claude/work
while IFS= read -r args; do
  [ -z "$args" ] && continue
  python3 experiment.py $args >> ctxwin.log 2>&1
done < jobs_ctxwin.txt
echo "ALL DONE" >> ctxwin.log
