#!/bin/bash
# torchrun for the synchronous training job of the re-render, with the host's network (host side of NPU-A or of the
# second NPU host; 2026-12-03).   sync5k_torchrun.sh NODE_RANK NNODES MASTER_ADDR MASTER_PORT SCRIPT [ARG ...]
# One process a card (nproc_per_node 8: each binds its own LOCAL_RANK), the container's filesystem and environment
# through ops/sync5k_exec.sh. The master address is given per call and never written to a file by this script; logs
# go under /data/halo/diag/vla2/sync5k/logs/torchrun_<node rank>_<pid>.log.
set -u
[ $# -ge 5 ] || { echo "usage: sync5k_torchrun.sh NODE_RANK NNODES MASTER_ADDR MASTER_PORT SCRIPT [ARG ...]" >&2; exit 2; }
NODE_RANK=$1; NNODES=$2; MASTER_ADDR=$3; MASTER_PORT=$4; shift 4
L=/data/halo/diag/vla2/sync5k/logs; mkdir -p "$L"
LOG=$L/torchrun_n${NODE_RANK}_$(date +%m%d_%H%M%S)_$$.log
echo "log: $LOG (node rank $NODE_RANK of $NNODES, $(hostname | cut -c1-6))"
bash /data/halo/ops/sync5k_exec.sh /data/halo/envs/gen-venv/bin/python -m torch.distributed.run \
  --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node=8 --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --max_restarts=0 "$@" > "$LOG" 2>&1
RC=$?
echo "torchrun on node rank $NODE_RANK ended with rc=$RC"
tail -n 25 "$LOG" | sed -E "s/$MASTER_ADDR/<master>/g"
exit $RC
