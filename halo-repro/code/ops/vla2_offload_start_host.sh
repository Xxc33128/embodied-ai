#!/bin/bash
# Host side of NPU-A (2026-12-12): start the offload loop of the extension run (ops/vla2_offload.py); a second call
# reports the state and starts nothing that runs already.   Stop it: touch RUN_DIR/offload/STOP
#   vla2_offload_start_host.sh RUN_DIR [SECONDS=300]
# Call it as a script file (not through ssh's standard input): it starts a process detached.
set -u
R=${1:?run directory}; S=${2:-300}; O=/data/halo/ops
[ -s $R/plan.json ] || { echo "no plan.json in $R"; exit 1; }
[ -f $R/RELEASE-APPROVED ] || { echo "no RELEASE-APPROVED in $R"; exit 1; }
mkdir -p $R/offload
if [ -s $R/offload/offload.pid ] && kill -0 "$(cat $R/offload/offload.pid)" 2>/dev/null; then
  echo "offload loop runs already, pid $(cat $R/offload/offload.pid)"
else
  rm -f $R/offload/STOP
  setsid nohup python3 $O/vla2_offload.py $R loop $S >> $R/offload/loop.log 2>&1 < /dev/null &
  sleep 3
  echo "offload loop started $(date +%H:%M:%S): pid $(cat $R/offload/offload.pid 2>/dev/null)"
fi
python3 $O/vla2_offload.py $R status
tail -n 3 $R/offload/loop.log | cut -c1-220
