#!/bin/bash
# R22 second batch, host side of NPU-A: 12 slots over the six idle cards (two per card, about 20 GB of
# HBM each), detached. The id list is /data/halo/diag/r22/batch2_ids.txt (ops/r22b_select.py).
#   r22b_launch.sh [SLOTS [CARDS...]]       (default 12 and cards 0 1 2 3 4 7)
SLOTS=${1:-12}; shift $(( $# > 0 ? 1 : 0 ))
CARDS=("$@"); [ ${#CARDS[@]} -eq 0 ] && CARDS=(0 1 2 3 4 7)
LIST=/data/halo/diag/r22/batch2_ids.txt
[ -s "$LIST" ] || { echo "no id list: $LIST"; exit 1; }
[ -d /data/halo/data/motion/qual_b2 ] && { echo "qual_b2 exists already: not started twice"; exit 1; }
for ((s = 0; s < SLOTS; s++)); do
  CARD=${CARDS[$(( s % ${#CARDS[@]} ))]}
  docker exec -d halo-npu bash -c "setsid nohup bash /data/halo/ops/r22b_slot.sh $CARD $s $SLOTS /data/halo/data/motion/qual_b2 </dev/null >/data/halo/diag/r22/slot_$s.log 2>&1 &"
  echo "slot $s on card $CARD"
  sleep 1
done
echo "R22B-UP slots=$SLOTS ids=$(wc -l < "$LIST")"
