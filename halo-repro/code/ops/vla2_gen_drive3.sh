#!/bin/bash
# Second trajectory batch, chunk form, host side, corrected slots (ops/vla2_gen_slot3.sh): 24 generation slots
# (8 cards x 3 jobs) on one machine and the monitor that stops the drive once TARGET accepted episodes are counted
# over the drive directory's whole ledger, then waits for the slots to end.
#   vla2_gen_drive3.sh TARGET D OUT_DIR LIST [CHUNK]
TARGET=$1; D=$2; OUTD=$3; LIST=$4; CH=${5:-8}; NS=24
[ -s "$LIST" ] || { echo "no id list $LIST"; exit 1; }
[ -e $D/GEN-STOP ] && { echo "stop file exists: remove it to start"; exit 1; }
mkdir -p $D/slots $D/slots2 $D/slots3; rm -f $D/GEN-DONE $D/GEN-STATUS
for CARD in 0 1 2 3 4 5 6 7; do for k in 0 1 2; do
  N=$(( CARD * 3 + k ))
  docker exec -d halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_gen_slot3.sh $CARD $N $NS $LIST $OUTD $D $CH </dev/null >$D/slots3/slot_$N.log 2>&1 &"
done; done
echo "DRIVE-START $(date -Iseconds) target=$TARGET list=$(wc -l < $LIST) slots=$NS chunk=$CH host=$(hostname -s)" | tee -a $D/drive.log
T0=$(date +%s); alive0=0
while :; do
  sleep 30
  L=$D/card_seconds.jsonl
  ACC=$(grep -c -E '"kind": "gen".*"id": 5[0-9]{4},.*"accepted": "True".*"event": "end"' $L)
  REJ=$(grep -c -E '"kind": "gen".*"id": 5[0-9]{4},.*"accepted": "False".*"event": "end"' $L)
  ALL=$(grep -c -E '"kind": "gen".*"id": 5[0-9]{4},.*"event": "end"' $L)
  ALIVE=$(docker exec halo-npu bash -c 'ps -eo cmd | grep -c "[v]la2_gen_slot3.sh"')
  [ "$ALIVE" -gt 0 ] && alive0=1
  if [ "$ACC" -ge "$TARGET" ] && [ ! -e $D/GEN-STOP ]; then echo "$(date -Iseconds) accepted $ACC reached target $TARGET" > $D/GEN-STOP; fi
  echo "$(date -Iseconds) accepted $ACC rejected $REJ errors $(( ALL - ACC - REJ )) done $ALL slots_alive $ALIVE elapsed_min $(( ($(date +%s) - T0) / 60 ))" > $D/GEN-STATUS
  if [ "$alive0" = 1 ] && [ "$ALIVE" -eq 0 ]; then break; fi
  if [ "$alive0" = 0 ] && [ $(( $(date +%s) - T0 )) -gt 300 ]; then echo "$(date -Iseconds) no slot ever ran" > $D/GEN-STOP; break; fi
done
echo "GEN-DONE $(date -Iseconds) accepted $ACC rejected $REJ done $ALL of $TARGET target, elapsed_min $(( ($(date +%s) - T0) / 60 ))" | tee -a $D/GEN-DONE
