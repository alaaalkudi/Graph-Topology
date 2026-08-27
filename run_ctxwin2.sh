#!/bin/bash
# Waits for the first ctxwin queue to finish, then extends W=1024 to ten paired seeds
# so the out-of-sample prediction can be tested under the paper's own significance rule.
cd /home/claude/work
while ! grep -q "ALL DONE" ctxwin.log 2>/dev/null; do sleep 30; done
while IFS= read -r args; do
  [ -z "$args" ] && continue
  python3 experiment.py $args >> ctxwin.log 2>&1
done < jobs_ctxwin2.txt
echo "ALL DONE 2" >> ctxwin.log
