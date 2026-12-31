#!/bin/bash
# Host side of NPU-A: the evaluation tasks of one card, one after another (the queue file is written
# by ops/r22_eval_launch.sh; each line holds the arguments of ops/r22_eval.py).
CARD=$1; Q=$2
while IFS= read -r line; do
  [ -z "$line" ] && continue
  echo "TASK-START card $CARD $(date -Iseconds) $line"
  # shellcheck disable=SC2086  (the line is an intentional argument list)
  docker exec halo-npu bash /data/halo/ops/r22_eval.sh "$CARD" r22_eval.py $line
  echo "TASK-END card $CARD rc=$? $(date -Iseconds)"
done < "$Q"
echo "QUEUE-DONE card $CARD $(date -Iseconds)"
