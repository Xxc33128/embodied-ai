#!/bin/bash
# R22 launch, host side of NPU-A: one pre-registered ID on one card, detached, in its own session.
#   r22_launch.sh CARD SHARD_ID LOCAL_EP OUT_DIR      (then: r22_watch.sh, if no watchdog is running)
docker exec -d halo-npu bash -c "setsid nohup bash /data/halo/ops/r22_one.sh $1 $2 $3 $4 </dev/null >/data/halo/diag/r22/wrap_$(( $2 * 1000 + $3 )).log 2>&1 &" \
  && echo "launched card=$1 shard=$2 local_ep=$3 id=$(( $2 * 1000 + $3 )) -> $4"
