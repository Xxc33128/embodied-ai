#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# Second NPU host, host side (2026-12-03): start the smoke or one arm of the staged VLA wave inside our container.
#   vla2_scale_b_host.sh smoke SIZE | arm CARD ARM | alive | wait CARD N0
# Called over ssh from the Mac through NPU-A (ops/vla2_scale_b.sh); everything it needs is on the shared disk.
S=/data/halo/diag/vla2/farm5k/stage; G=/data/halo/halo-repo/generator
case "$1" in
  smoke)
    SIZE=$2
    [ -s $S/cfg/smoke_d$SIZE.yaml ] || docker exec halo-npu bash -c "cd $G && sed -e 's|  max_updates: 16200|  max_updates: 27|' -e 's|vla2/farm5k/stage/ckpt/vla_d${SIZE}_s42|vla2/farm5k/stage/smoke/ckpt|' $S/cfg/vla_d${SIZE}_s42.yaml > $S/cfg/smoke_d${SIZE}.yaml"
    docker exec -e VLA2_HOST=${NPU_B} halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_scale_train2.sh 7 smoke_${NPU_B}_d$SIZE $S/cfg/smoke_d$SIZE.yaml $S/manifest_d${SIZE}_s42.json 0 </dev/null >$S/log/smoke_wrap_${NPU_B}_d$SIZE.log 2>&1 &"
    echo "smoke of d$SIZE started on card 7 at $(date +%H:%M:%S)" ;;
  arm)
    CARD=$2; ARM=$3
    docker exec -e VLA2_HOST=${NPU_B} halo-npu bash -c "setsid nohup bash /data/halo/ops/vla2_scale_train2.sh $CARD $ARM </dev/null >$S/log/wrap_${NPU_B}_$ARM.log 2>&1 &"
    echo "$CARD $ARM $(date -Iseconds)" >> $S/arms_${NPU_B}.txt
    echo "LAUNCH ${NPU_B} card=$CARD arm=$ARM $(date -Iseconds)" ;;
  alive)   # the arms still training here (ops/vla2_scale_b.sh places new arms where few of them run)
    docker exec halo-npu ps -eo args | grep -o -E -- "--arm vla_d[0-9]+_s[0-9]+" | awk '{print $2}' | sort -u ;;
  wait)
    CARD=$2; N0=$3; L=$S/log/card_${NPU_B}_$CARD.log     # the card log holds earlier runs too: only what comes after line N0 counts
    for i in $(seq 1 240); do
      tail -n +$((N0 + 1)) $L 2>/dev/null | grep -q -E "CARD-DONE|TRAIN-FAILED|NO-CONFIG|ALREADY-TRAINED" && break
      sleep 15
    done
    tail -n +$((N0 + 1)) $L 2>/dev/null | tail -n 4 | cut -c1-200 ;;
  *)
    echo "usage: vla2_scale_b_host.sh smoke SIZE | arm CARD ARM | alive | wait CARD N0"; exit 2 ;;
esac
