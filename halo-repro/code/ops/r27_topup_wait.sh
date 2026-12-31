#!/bin/bash
# One waiter of ops/r27_topup.sh (host side of NPU-A, in its own session):
#   r27_topup_wait.sh CARD SLOT N_NEW SLOTS
# Waits until slot SLOT of the first batch on CARD has logged SLOT-DONE, then starts the same slot with the wider
# local range. Nothing is started while somebody else's process is on the card: the processes npu-smi lists there
# are told apart by cgroup (the halo-npu container's id), not by name.
CARD=$1; SLOT=$2; N_NEW=$3; SLOTS=$4
LOGDIR=/data/halo/diag/r27/log
CID=$(docker inspect -f '{{.Id}}' halo-npu 2>/dev/null)
pids_on_card() { npu-smi info | sed -n '/Process id/,$p' | awk -F'|' -v c=" $CARD " 'index($2, c) == 1 { gsub(/ /, "", $3); if ($3 != "") print $3 }'; }
count_card() {                                   # prints "<ours> <others>" for the card
  local ours=0 others=0 pid
  for pid in $(pids_on_card); do
    if [ -n "$CID" ] && grep -q "$CID" "/proc/$pid/cgroup" 2>/dev/null; then ours=$((ours + 1)); else others=$((others + 1)); fi
  done
  echo "$ours $others"
}
until grep -q SLOT-DONE "$LOGDIR/wrap_card${CARD}_$SLOT.log" 2>/dev/null; do sleep 30; done
DEADLINE=$(( $(date +%s) + 300 ))
while :; do
  read -r OURS OTHERS <<< "$(count_card)"
  [ "$OURS" -lt "$SLOTS" ] && [ "$OTHERS" -eq 0 ] && break
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "TOP-SKIP $(date -Iseconds) card=$CARD slot=$SLOT ours=$OURS others=$OTHERS"; exit 0; }
  sleep 20
done
docker exec -d halo-npu bash -c "setsid nohup bash /data/halo/ops/r27_slot2.sh top $CARD $SLOT $N_NEW $SLOTS </dev/null >$LOGDIR/wrap_top_card${CARD}_$SLOT.log 2>&1 &"
echo "TOP-LAUNCH $(date -Iseconds) card=$CARD slot=$SLOT locals_below=$N_NEW ours_before=$OURS others=$OTHERS"
