#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# The development readout of the formal run at a milestone (2026-12-08, HALO-VLA转向执行单 section 6; default step 600).
# Waits for the published weights of STEP successful updates and evaluates them on the three-room set v3 — ops/vla_eval.py
# through ops/vla2_scale_eval.sh on one card, into the directory that holds d1000-s42's evaluation of the same set —
# and writes the report. The evaluator must not share a rank's device. When the job runs on one node and the other is
# free (2026-12-08 afternoon: the run at several ranks a card on the second host, NPU-A's cards free), the evaluation
# runs there beside the job and nothing is stopped. Otherwise the job is stopped at the next update boundary, the
# evaluation runs on the node that is then free, and the STOP is lifted so that ops/sync5k_supervisor.sh continues
# the run. From 40 updates before the milestone to the end of the readout the supervisor leaves the layout alone
# (tmp/readout_pending: no switch, so the free node stays free). The weight is named like an arm's
# snapshot (vla_d5000_s42_u600), the form ops/vla2_scale_report.py reads. A failed evaluation does not hold the run
# either: the STOP is lifted and the readout is redone by hand.
#   A5_ADDR=... setsid nohup bash sync5k_readout.sh [STEP] > /dev/null 2>&1 &        detached, on NPU-A's host side
# Output: farm5k/stage/eval_v3/vla_<run>_u<STEP>/ (the evaluator's files), sync5k/validation/readout_u<STEP>_report.json,
# sync5k/logs/readout_u<STEP>.log and readout_u<STEP>_report.txt
S=/data/halo/diag/vla2/sync5k
STAGE=/data/halo/diag/vla2/farm5k/stage
RUN=${SYNC5K_RUN:-$S/runs/d5000_s42}
NAME=${SYNC5K_WEIGHT_NAME:-vla_$(basename $RUN)}
STEP=${1:-600}
TAG=u$(printf %06d $STEP)
W=${NAME}_$TAG                     # ${NAME}: $NAME_ would be a variable of its own (the step-600 weights came out as "u000600")
LOG=$S/logs/readout_$TAG.log
PENDING=$S/tmp/readout_pending
KEY=~/.ssh/id_rsa_jump
MASK(){ sed -E "s/${A5_ADDR:-none-set}/a5-host/g"; }
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
cards(){ # cards here|there: "<cards other processes hold> <our processes>" (ops/sync5k_cards.sh)
  local n; n=$(basename $RUN)
  if [ "$1" = here ]; then bash /data/halo/ops/sync5k_cards.sh $n
  else echo "$(ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 "${A5_ADDR:?A5_ADDR is not set}" "bash /data/halo/ops/sync5k_cards.sh $n" 2>/dev/null | tail -n 1)"; fi
}
idle(){ local t o; read -r t o <<< "$(cards $1)"; [ "${o:-x}" = 0 ]; }
free(){ local t o; read -r t o <<< "$(cards $1)"; [ "${t:-x}" = 0 ]; }
there(){ ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 "${A5_ADDR:?A5_ADDR is not set}" "$1" 2>&1 | MASK; }
on(){ # on NODE COMMAND: on this host, or on the second host
  if [ "$1" = here ]; then bash -c "$2"; else there "$2"; fi; }
published(){ python3 -c "
import json
print(json.load(open('$RUN/ckpt/PUBLISHED'))['successful'])" 2>/dev/null || echo 0; }
evaluating(){ [ "$(on $1 "docker exec halo-npu bash -c 'ps -eo args | grep -a -c \"[v]la_eval.py\"'" | tail -n 1)" != 0 ]; }
lift(){ # lift: the STOP this script wrote goes, so the supervisor continues the run
  [ "$mine" = 1 ] && rm -f $RUN/STOP && log "STOP lifted: the supervisor continues the run"
}
: "${A5_ADDR:?A5_ADDR is not set}"
trap 'rm -f $PENDING' EXIT
log "=== readout $TAG: waiting for $STEP successful updates (published now: $(published))"
# from 40 updates before the milestone on, the supervisor leaves the layout alone: a switch begun now would still be
# starting its ranks when the readout stops the job
while [ "$(published)" -lt $((STEP - 40)) ]; do sleep 60; done
touch $PENDING
while [ "$(published)" -lt "$STEP" ]; do
  if python3 -c "
import json, sys
r = json.load(open('$RUN/ckpt/run_record.json'))
sys.exit(0 if r.get('status') == 'ended' and r.get('why') == 'budget' else 1)" 2>/dev/null; then
    log "the run ended before $STEP successful updates: no readout"; exit 3
  fi
  sleep 60
done
log "published: $(cat $RUN/ckpt/PUBLISHED)"
[ -s $RUN/ckpt/$TAG.pt ] || { log "the published weights $RUN/ckpt/$TAG.pt are missing"; exit 4; }
mine=0
read -r ht ho <<< "$(cards here)"; read -r tt to <<< "$(cards there)"; ht=${ht:-?}; ho=${ho:-?}; tt=${tt:-?}; to=${to:-?}
if [ "$ho" != 0 ] && [ "$to" = 0 ] && [ "$tt" = 0 ]; then node=there; side=1      # the job on this host, the second host free
elif [ "$to" != 0 ] && [ "$ho" = 0 ] && [ "$ht" = 0 ]; then node=here; side=1      # the job on the second host, this host free
else side=0; fi
if [ "$side" = 1 ]; then      # beside the job: no rank's device is touched, so the job need not stand still
  log "the job runs on one node and the other is free (cards here '$ht $ho', second host '$tt $to'): evaluating on $node beside it; the job is not stopped"
else
if [ -e $RUN/STOP ]; then log "a STOP file is present already: waiting for the job to stand still"; else touch $RUN/STOP; mine=1; log "STOP written: the job checkpoints and exits at the next update boundary"; fi
t0=$(date +%s)
until idle here && idle there; do
  if [ $(( $(date +%s) - t0 )) -gt 2400 ]; then log "the job did not stand still within 40 min: readout gives up (the STOP stays)"; exit 5; fi
  sleep 15
done
sleep 90                                                   # and stays still: nobody starts the job again meanwhile
if ! idle here || ! idle there; then log "the job was started again before the readout: giving way (STOP stays)"; exit 6; fi
if free there; then node=there; else node=here; fi
log "the job stands still; latest checkpoint $(cat $RUN/train_ckpt/latest 2>/dev/null); cards here '$(cards here)', second host '$(cards there)'; evaluating on $node"
fi
mkdir -p $S/eval_lists; echo "$W=$RUN/ckpt/$TAG.pt" > $S/eval_lists/$W.txt
on $node "docker exec -e VLA2_HOST=$( [ "$node" = here ] && echo "$NPU_A" || echo "$NPU_B" ) -e VLA2_EVAL_DIR=$STAGE/eval_v3 -e VLA2_MANIFESTS=$STAGE/eval_lists/manifests_v3.txt -e VLA2_EVAL_TAG=v3 halo-npu bash -c \"setsid nohup bash /data/halo/ops/vla2_scale_eval.sh 0 $S/eval_lists/$W.txt </dev/null >>$S/logs/readout_${TAG}_eval_wrap.log 2>&1 &\"; echo started"
log "evaluation of $W on set v3 started on $node, card 0 (one weight took 44 min on NPU-A)"
t0=$(date +%s); done_eval=0
while :; do
  if [ -s $STAGE/eval_v3/$W/DONE ]; then done_eval=1; break; fi
  if [ ! -d $STAGE/eval_v3/$W.running ] && [ $(( $(date +%s) - t0 )) -gt 180 ]; then break; fi
  if [ $(( $(date +%s) - t0 )) -gt 9000 ]; then log "the evaluation is not done after 2.5 h"; break; fi
  sleep 30
done
while evaluating $node; do sleep 10; done
log "evaluation $( [ $done_eval = 1 ] && echo done || echo FAILED ): $(grep -a "EVAL-END $W" $STAGE/log/card_*_0.log 2>/dev/null | tail -n 1 | cut -c1-200)"
log "training state at the readout:$(A5_ADDR=$A5_ADDR bash /data/halo/ops/sync5k_formal.sh status 2>&1 | MASK | tr '\n' ';')"
lift
rm -f $PENDING
docker exec -e VLA2_EVAL_DIR=$STAGE/eval_v3 -w /data/halo/halo-repo/generator halo-npu \
  /data/halo/envs/gen-venv/bin/python /data/halo/ops/vla2_scale_report.py $S/validation/readout_${TAG}_report.json \
  $STAGE/eval/v3/manifest.json vla_d1000_s42 $W > $S/logs/readout_${TAG}_report.txt 2>&1
log "report rc=$? (first row d1000-s42, then the readout): $(grep -a -v 'held-out rooms' $S/logs/readout_${TAG}_report.txt | grep -a -v '^$' | head -n 6 | tr '\n' ';' | tr -s ' ')"
log "=== readout $TAG ended"
