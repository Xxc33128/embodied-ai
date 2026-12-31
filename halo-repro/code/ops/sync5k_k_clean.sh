#!/bin/bash
# Several ranks a card: stop what a speed test left in this node's container (2026-12-08; host side of the node).
#   bash sync5k_k_clean.sh            the test runs only: command lines with scripts/train_sync.py and runs/k… (the
#                                     speed tests runs/k<K>_<N>x<A> and the handover test runs/kh_1to<K>; ops/
#                                     sync5k_k_test.sh, ops/sync5k_k_handover.sh) — never the formal run, never a
#                                     process that is not this job's
#   bash sync5k_k_clean.sh RUN_NAME   the processes of that run instead (a formal run whose ranks do not answer STOP)
# TERM, 30 s, then KILL (as ops/r27_tree.sh does). Prints what it stopped; exit 1 when something is left.
NAME=${1:-}
if [ -n "$NAME" ]; then
  pids(){ docker top halo-npu -eo pid,args 2>/dev/null | awk -v n="$NAME" '$0 ~ n && /train_sync/ && !/awk/ {print $1}'; }
else
  pids(){ docker top halo-npu -eo pid,args 2>/dev/null | awk '/train_sync\.py/ && /runs\/k[0-9h]/ {print $1}'; }
fi
p=$(pids | tr "\n" " ")
[ -n "$p" ] || { echo "[$(date +%H:%M:%S)] no ${NAME:-test} process left in the container"; exit 0; }
echo "[$(date +%H:%M:%S)] stopping the ${NAME:-test} processes: $p"
kill $p 2>/dev/null
for i in 1 2 3 4 5 6; do sleep 5; [ -z "$(pids)" ] && break; done
p=$(pids | tr "\n" " ")
[ -z "$p" ] || { echo "[$(date +%H:%M:%S)] they did not exit in 30 s: killing $p"; kill -9 $p 2>/dev/null; sleep 3; }
p=$(pids | tr "\n" " ")
echo "[$(date +%H:%M:%S)] left: '$p'"
[ -z "$p" ]
