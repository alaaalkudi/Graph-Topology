#!/bin/bash
cd /home/claude/work
while ! grep -q "ALL DONE 2" ctxwin.log 2>/dev/null; do sleep 30; done
while IFS= read -r args; do
  [ -z "$args" ] && continue
  python3 experiment.py $args >> ctxwin.log 2>&1
done < jobs_ctxwin3.txt
echo "ALL DONE 3" >> ctxwin.log
