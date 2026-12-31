#!/bin/bash
# THIS host's NPU cards for ops/sync5k_formal.sh and ops/sync5k_supervisor.sh (2026-12-08). Prints "<taken> <ours>":
#   taken = cards on which a process that is not ours holds at least MIN_MB of HBM, from npu-smi's process table. Our
#           processes are the lines of `docker top halo-npu` that run scripts/train_sync.py on RUN — host PIDs, the
#           ones npu-smi lists — so a host where our eight ranks run reads 0 and one or more, a host where another
#           user's vLLM batch runs reads 8 0, an idle one 0 0. Leftovers below MIN_MB (the 106 MB python3 beside each
#           vLLM worker on NPU-A) do not count.
#   ours  = our processes (ranks, torchrun); 0 when nothing of RUN runs here.
#   bash sync5k_cards.sh [RUN_NAME] [MIN_MB]        default RUN_NAME d5000_s42, MIN_MB 2000
NAME=${1:-d5000_s42}
MIN_MB=${2:-2000}
ours=$(docker top halo-npu -eo pid,args 2>/dev/null | awk -v n="$NAME" '$0 ~ n && /train_sync/ && !/awk/ {print $1}' | sort -u)
n=$(echo "$ours" | grep -c .)
npu-smi info 2>/dev/null | awk -v ours="$ours" -v n="$n" -v min="$MIN_MB" '
  /^\| +[0-9]+ +[0-9]+ +\| +[0-9]+ +\|/ {
    card = $2; gsub(/ /, "", card); pid = $5; gsub(/ /, "", pid); mb = $(NF - 1); gsub(/ /, "", mb)
    mine = 0; k = split(ours, a, "\n"); for (i = 1; i <= k; i++) if (a[i] != "" && a[i] == pid) mine = 1
    if (!mine && mb + 0 >= min + 0) seen[card] = 1 }
  END { c = 0; for (key in seen) c++; print c, n }'
