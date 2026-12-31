#!/bin/bash
# R27 launch, host side of NPU-A: the candidate batch on all eight cards, SLOTS processes per card (about 17 GB of
# HBM each: 3 per card is 55 of 64 GB; 4 do not fit), each detached in its own session. Refuses to start with a
# process of somebody else on a card or without the fast-path launcher.
#   r27_launch.sh [N_LOCAL_PER_CARD] [SLOTS] [CARDS...]       default 350, 3 slots, cards 0-7
N=${1:-350}; shift $(( $# > 0 ? 1 : 0 ))
SLOTS=${1:-3}; shift $(( $# > 0 ? 1 : 0 ))
CARDS=("$@"); [ ${#CARDS[@]} -eq 0 ] && CARDS=(0 1 2 3 4 5 6 7)
[ -s /data/halo/ops/fast/motion_gen/generate_sit_traj.py ] || { echo "no fast-path launcher"; exit 1; }
BUSY=$(npu-smi info | sed -n '/Process id/,$p' | grep -c -E '^\| [0-9] +0 +\| [0-9]+ \|')
[ "$BUSY" -eq 0 ] || { echo "$BUSY process(es) on the NPU cards: nothing started"; npu-smi info | sed -n '/Process id/,$p' | head -20; exit 3; }
mkdir -p /data/halo/diag/r27/log
for CARD in "${CARDS[@]}"; do
  for SLOT in $(seq 0 $((SLOTS - 1))); do
    docker exec -d halo-npu bash -c "setsid nohup bash /data/halo/ops/r27_slot.sh $CARD $SLOT $N </dev/null >/data/halo/diag/r27/log/wrap_card${CARD}_$SLOT.log 2>&1 &"
    echo "LAUNCH card=$CARD slot=$SLOT shard=$((200 + CARD)) locals_below=$N step=$SLOTS $(date -Iseconds)"
  done
done
