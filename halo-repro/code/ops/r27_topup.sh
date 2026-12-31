#!/bin/bash
# R27 top-up, host side of NPU-A. The first batch's acceptance is about 73%, below the 79% planned with, so the
# local range is widened to N_NEW (default 400: locals 350-399 are new, 400 candidates more, about 290 accepted).
# A card holds three generator processes and no fourth (about 18 GB of HBM each of 64), so every slot of the first
# batch gets a waiter (r27_topup_wait.sh, in its own session) that starts the same slot with the wider range as
# soon as that slot has finished; --skip-existing makes the rerun touch the new episodes only.
#   r27_topup.sh [N_NEW] [SLOTS] [CARDS...]       default 400, 3 slots, cards 0-7
N_NEW=${1:-400}; SLOTS=${2:-3}; shift $(( $# > 2 ? 2 : $# ))
CARDS=("$@"); [ ${#CARDS[@]} -eq 0 ] && CARDS=(0 1 2 3 4 5 6 7 )
LOGDIR=/data/halo/diag/r27/log
mkdir -p "$LOGDIR"
[ -s /data/halo/ops/fast/motion_gen/generate_sit_traj.py ] && [ -s /data/halo/ops/r27_slot2.sh ] && [ -s /data/halo/ops/r27_topup_wait.sh ] \
  || { echo "launcher or slot script missing"; exit 1; }
for CARD in "${CARDS[@]}"; do
  for SLOT in $(seq 0 $((SLOTS - 1))); do
    [ -e "$LOGDIR/top_wait_card${CARD}_$SLOT.log" ] && { echo "waiter already armed card=$CARD slot=$SLOT"; continue; }
    setsid nohup bash /data/halo/ops/r27_topup_wait.sh "$CARD" "$SLOT" "$N_NEW" "$SLOTS" </dev/null > "$LOGDIR/top_wait_card${CARD}_$SLOT.log" 2>&1 &
    echo "waiter armed card=$CARD slot=$SLOT locals_below=$N_NEW"
  done
done
