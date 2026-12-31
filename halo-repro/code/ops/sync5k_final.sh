#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# The end of the formal run at its budget (2026-12-08; HALO-VLA转向执行单 sections 4-6: 期末交接验收, 第 6,000 步正式开环评估, 判读).
# A detached chain on NPU-A's host side, so that a lost link of the operator's machine leaves the cards idle for no
# longer than the run itself. Nothing is killed and no file of the run is changed.
#  1. waits until the run record says ended/budget at STEP successful updates and no rank of the run is alive on either
#     node (the supervisor leaves by itself at the budget; sync5k/tmp/final_hold stops the chain before it does anything);
#  2. evaluates the final weights and the reference on the ten held-out rooms with the formal evaluation entry
#     ops/vla_eval.py — one process on every card that no other job holds, on both nodes. The evaluation set is
#     stage/eval/v10 (ops/vla2_eval_set.py, built 2026-12-08 21:10 from the ten complete held-out rooms: 559 clips, 8
#     windows a clip, seeds 11/22/33/1). Each weight's clips are dealt round-robin to its cards and the processes write
#     into one tree: a prediction's noise depends on its seed, window and clip only, so the pieces are those one process
#     would have made; the first clip of each weight is then evaluated once more by a separate process and compared bit
#     for bit (the control), and DONE and the preflight record are written for the whole set as one process writes them;
#  3. reads the recovery file of the last full checkpoint in a NEW process, on the CPUs (ops/sync5k_recovery_check.py):
#     the next update's number, every rank's cursor and random states, the AdamW moments rebuilt over the model, the
#     data and normalizer fingerprints, and the inference weights exported from it (one window, one noise, against the
#     model the evaluation entry loads);
#  4. runs ops/vla2_scale_report.py over the two weights and ops/sync5k_final_report.py for the table paired by room.
# Evaluation time goes to the farm's card ledger (card_seconds.jsonl: kind eval, set v10, tag final, start and end rows
# a piece), the form ops/vla2_scale_eval.sh writes. The evaluation code is the tree the reference was evaluated with
# (/data/halo/halo-repo/generator; its six files had the reference's fingerprints on 2026-12-08 21:09).
#   A5_ADDR=... setsid nohup bash sync5k_final.sh [STEP] > /dev/null 2>&1 &          STEP defaults to 6000
#   SYNC5K_DRY=1 A5_ADDR=... bash sync5k_final.sh          the pieces it would start, without waiting or starting anything
#       (SYNC5K_DRY_CARDS="here:0,1,2 there:0,1" names the cards of the dry run; default this host's eight)
#   SYNC5K_SET (v10), SYNC5K_NAME (vla_d5000_s42), SYNC5K_REF_NAME (vla_d1000_s42), SYNC5K_REF_WEIGHTS override.
# Output: sync5k/eval_v10/<name>/ (the evaluator's tree: PIECES.json beside DONE), sync5k/validation/final_recovery_check.json,
#         final_v10_report.json, final_v10_paired.json; logs sync5k/logs/final_chain.log, final_*.log; the pieces under
#         sync5k/eval_v10_shards/u006000/
S=/data/halo/diag/vla2/sync5k
FARM=/data/halo/diag/vla2/farm5k
STAGE=$FARM/stage
RUN=${SYNC5K_RUN:-$S/runs/d5000_s42}
CFG=${SYNC5K_CFG:-$S/cfg/d5000_sync.yaml}
PREP=${SYNC5K_PREP:-$S/prep/d5000}
STEP=${1:-6000}
TAG=u$(printf %06d $STEP)
SET=${SYNC5K_SET:-v10}
MAN=$STAGE/eval/$SET/manifest.json
OUT=$S/eval_$SET
DRY=${SYNC5K_DRY:-}
SH=$S/eval_${SET}_shards/$TAG${DRY:+.dry}
VAL=$S/validation
LOG=$S/logs/final_chain.log
NAME=${SYNC5K_NAME:-vla_$(basename $RUN)}
REF=${SYNC5K_REF_NAME:-vla_d1000_s42}
REFCK=${SYNC5K_REF_WEIGHTS:-$STAGE/ckpt/vla_d1000_s42/final_model.pt}
PY=/data/halo/envs/gen-venv/bin/python
G=/data/halo/halo-repo/generator
KEY=~/.ssh/id_rsa_jump
EVERY=20
MASK(){ sed -E "s/${A5_ADDR:-none-set}/a5-host/g"; }
log(){ if [ -n "$DRY" ]; then echo "$(date '+%m-%d %H:%M:%S') $*"; else echo "$(date '+%m-%d %H:%M:%S') $*" >> $LOG; fi; }
there(){ ssh -n -i $KEY -o BatchMode=yes -o ConnectTimeout=15 "${A5_ADDR:?A5_ADDR is not set}" "$1" 2>&1 | MASK; }
cards(){ # cards here|there: "<cards other processes hold> <our processes>" (ops/sync5k_cards.sh)
  if [ "$1" = here ]; then bash /data/halo/ops/sync5k_cards.sh $(basename $RUN)
  else echo "$(there "bash /data/halo/ops/sync5k_cards.sh $(basename $RUN)" | tail -n 1)"; fi; }
idle(){ local t o; read -r t o <<< "$(cards $1)"; [ "${o:-x}" = 0 ]; }
FREE_AWK='/^\| +[0-9]+ +[0-9]+ +\| +[0-9]+ +\|/ { c = $2; gsub(/ /, "", c); mb = $(NF - 1); gsub(/ /, "", mb); if (mb + 0 >= 2000) held[c] = 1 }
END { for (c = 0; c < 8; c++) if (!((c "") in held)) printf "%d ", c; print "" }'
freecards(){ # freecards here|there: the cards no process holds 2000 MB or more on, ascending
  if [ "$1" = here ]; then npu-smi info 2>/dev/null | awk "$FREE_AWK"; else there "npu-smi info 2>/dev/null" | awk "$FREE_AWK"; fi; }
published(){ python3 -c "
import json
print(json.load(open('$RUN/ckpt/PUBLISHED'))['successful'])" 2>/dev/null || echo 0; }
ended(){ python3 -c "
import json
r = json.load(open('$RUN/ckpt/run_record.json'))
print(1 if r.get('status') == 'ended' and r.get('why') == 'budget' else 0)" 2>/dev/null; }
ledger(){ # ledger HOST CARD NAME SHARD SOURCES EVENT [T0 T1 RC]: the rows ops/vla2_scale_eval.sh writes, a piece each
  local r="{\"kind\": \"eval\", \"host\": \"$1\", \"card\": $2, \"arm\": \"$3\", \"set\": \"$SET\", \"tag\": \"final\", \"shard\": \"$4\", \"sources\": $5"
  if [ "$6" = start ]; then r="$r, \"t0\": $(date +%s), \"event\": \"start\"}"; else r="$r, \"t0\": $7, \"t1\": $8, \"seconds\": $(( $8 - $7 )), \"rc\": $9, \"event\": \"end\"}"; fi
  echo "$r" >> $FARM/card_seconds.jsonl
}
: "${A5_ADDR:?A5_ADDR is not set}"
mkdir -p $S/tmp $S/logs $VAL
log "=== final chain up (pid $$): the final weights at $STEP successful updates ($NAME = $RUN/ckpt/$TAG.pt) against $REF = $REFCK on set $SET"
[ -s "$MAN" ] || { log "the evaluation set's manifest is missing: $MAN"; exit 2; }
[ -s "$REFCK" ] && [ -s "$(dirname $REFCK)/run_record.json" ] || { log "the reference weights or the run record beside them are missing: $REFCK"; exit 2; }

# ---- 1. the budget
if [ -z "$DRY" ]; then
  while :; do
    [ -e $S/tmp/final_hold ] && { log "tmp/final_hold is present: the chain stops before doing anything"; exit 3; }
    [ "$(published)" -ge "$STEP" ] && [ "$(ended)" = 1 ] && break
    sleep 60
  done
  log "the run ended at its budget: $(cat $RUN/ckpt/PUBLISHED)"
  [ -s $RUN/ckpt/$TAG.pt ] || { log "the final weights $RUN/ckpt/$TAG.pt are missing"; exit 4; }
  t0=$(date +%s)
  until idle here && idle there; do
    [ $(( $(date +%s) - t0 )) -gt 2400 ] && { log "ranks of the run are still alive 40 min after the budget: giving up"; exit 5; }
    sleep 15
  done
  sleep 30                                                   # and stay gone
  if ! idle here || ! idle there; then log "the run was started again after its budget: giving up"; exit 5; fi
fi

# ---- 2a. the cards and the pieces
H=(); T=()
if [ -n "$SYNC5K_DRY_CARDS" ]; then
  for g in $SYNC5K_DRY_CARDS; do case ${g%%:*} in here) read -ra H <<< "${g#*:}";; there) read -ra T <<< "$(tr ',' ' ' <<< "${g#*:}")";; esac; done
  H=($(tr ',' ' ' <<< "${H[*]:-}"))
else
  while :; do
    read -ra H <<< "$(freecards here)"; read -ra T <<< "$(freecards there)"
    [ $(( ${#H[@]} + ${#T[@]} )) -gt 0 ] && break
    [ -n "$DRY" ] && { H=(0 1 2 3 4 5 6 7); T=(); break; }
    log "no card is free of other jobs (free here '${H[*]}', second host '${T[*]}'): looking again in 5 min"
    sleep 300
  done
fi
CN=(); CC=()
for c in "${H[@]}"; do CN+=(here); CC+=($c); done
for c in "${T[@]}"; do CN+=(there); CC+=($c); done
nc=${#CN[@]}
k1=$(( (nc + 1) / 2 )); k2=$(( nc / 2 )); [ "$k2" = 0 ] && k2=1     # the cards dealt between the two weights, the new weights first
[ -z "$DRY" ] && [ -e $SH ] && mv $SH $SH.before_$(date +%Y%m%d_%H%M%S)   # an earlier attempt's pieces stay as evidence
mkdir -p $SH
if [ -z "$DRY" ]; then
  for n in $NAME $REF; do
    if [ -e $OUT/$n ]; then mkdir -p $S/eval_${SET}_superseded; mv $OUT/$n $S/eval_${SET}_superseded/$(date +%Y%m%d_%H%M%S)_$n; fi
  done
fi
ne=$(python3 - "$MAN" "$SH" "$NAME" "$k1" "$REF" "$k2" <<'PY'
import json, sys
man, sh = json.load(open(sys.argv[1])), sys.argv[2]
eps = [s["episode_id"] for s in man["sources"]]
for name, k in ((sys.argv[3], int(sys.argv[4])), (sys.argv[5], int(sys.argv[6]))):
    for a in range(k):
        open(f"{sh}/{name}_{a}.src", "w").write("".join(f"{e}\n" for e in eps[a::k]))
print(len(eps))
PY
)
JN=(); JK=(); JCK=()
for k in $(seq 0 $((k1 - 1))); do JN+=("$NAME"); JK+=($k); JCK+=("$RUN/ckpt/$TAG.pt"); done
for k in $(seq 0 $((k2 - 1))); do JN+=("$REF"); JK+=($k); JCK+=("$REFCK"); done
njobs=${#JN[@]}
log "evaluation on set $SET: $ne clips a weight over $nc free cards (this host '${H[*]}', second host '${T[*]}'): $NAME in $k1 piece(s), $REF in $k2; $njobs processes, at most one a card"
KOF(){ [ "$1" = "$NAME" ] && echo $k1 || echo $k2; }
launch(){ # launch NODE CARD JOB OUT NAME=CHECKPOINT : one evaluation process inside that node's container
  local cmd="docker exec -d -w $G -e ASCEND_RT_VISIBLE_DEVICES=$2 -e PYTHONPATH=. -e HF_HOME=/data/halo/hf-cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 halo-npu /bin/bash /data/halo/ops/sync5k_eval_shard.sh $SH/$3.log $SH/$3.rc $SH/$3.src --manifest $MAN --out $4 --weights $5"
  if [ -n "$DRY" ]; then echo "DRY [$1 card $2] $(date +%s) > $SH/$3.t0; $cmd"; return 0; fi
  if [ "$1" = here ]; then $cmd; else there "$cmd"; fi
}
declare -a RUNJ NEXT
for i in $(seq 0 $((nc - 1))); do NEXT[$i]=0; RUNJ[$i]=; done
done_n=0; t_first=$(date +%s)
while [ $done_n -lt $njobs ]; do
  for i in $(seq 0 $((nc - 1))); do
    job=${RUNJ[$i]}
    if [ -n "$job" ] && [ -s $SH/$job.rc ]; then                     # the piece on this card has ended
      rc=$(cat $SH/$job.rc); t1=$(date +%s); t0=$(cat $SH/$job.t0)
      name=${job%_*}; k=${job##*_}; K=$(KOF "$name")
      line=$(grep -a "^VLA-EVAL-OK" $SH/$job.log | tail -n 1)
      ns=$(sed -E 's/.*sources=([0-9]+).*/\1/' <<< "$line"); np=$(sed -E 's/.*predictions=([0-9]+).*/\1/' <<< "$line")
      sc=$(sed -E 's/.*seconds=([0-9]+).*/\1/' <<< "$line")
      host=$([ "${CN[$i]}" = here ] && echo "$NPU_A" || echo "$NPU_B")
      ledger $host "${CC[$i]}" "$name" "$k/$K" "${ns:-0}" end "$t0" "$t1" "$rc"
      python3 - "$SH/$job" "$name" "$k" "$K" "${CN[$i]}" "${CC[$i]}" "$t0" "$t1" "$rc" "${ns:-0}" "${np:-0}" "${sc:-0}" <<'PY'
import json, sys
f, name, k, K, node, card = sys.argv[1:7]
job = dict(name=name, k=int(k), K=int(K), node=node, card=int(card), t0=int(sys.argv[7]), t1=int(sys.argv[8]), rc=int(sys.argv[9]),
           sources=int(sys.argv[10]), predictions=int(sys.argv[11]), seconds=int(sys.argv[12]), episodes=[int(x) for x in open(f + ".src").read().split()])
json.dump(job, open(f + ".json", "w"), indent=1)
PY
      log "piece $name $k/$K on $host card ${CC[$i]}: rc $rc, ${ns:-?} clips, ${np:-?} predictions, $(( t1 - t0 )) s wall$( [ "$rc" = 0 ] || echo "; last line: $(grep -a -v '^$' $SH/$job.log | tail -n 1 | cut -c1-200)" )"
      RUNJ[$i]=; done_n=$((done_n + 1))
    fi
    if [ -z "${RUNJ[$i]:-}" ]; then                                   # this card's next piece, if it has one
      j=$(( i + nc * ${NEXT[$i]} ))
      if [ "$j" -lt "$njobs" ]; then
        job="${JN[$j]}_${JK[$j]}"
        date +%s > $SH/$job.t0; rm -f $SH/$job.rc
        launch "${CN[$i]}" "${CC[$i]}" "$job" "$OUT" "${JN[$j]}=${JCK[$j]}"
        if [ -z "$DRY" ]; then
          host=$([ "${CN[$i]}" = here ] && echo "$NPU_A" || echo "$NPU_B")
          ledger $host "${CC[$i]}" "${JN[$j]}" "${JK[$j]}/$(KOF "${JN[$j]}")" "$(grep -c . $SH/$job.src)" start
        fi
        RUNJ[$i]=$job; NEXT[$i]=$(( ${NEXT[$i]} + 1 ))
      fi
    fi
  done
  [ "$done_n" = "$njobs" ] && break
  [ -n "$DRY" ] && { log "dry run: $njobs pieces listed under $SH (first of $NAME: $(head -n 3 $SH/${NAME}_0.src | tr '\n' ' ')...; $(grep -c . $SH/${NAME}_0.src) clips)"; exit 0; }
  sleep $EVERY
  if [ $(( $(date +%s) - t_first )) -gt $(( 6 * 3600 )) ]; then log "the evaluation is not done after 6 h: giving up (the pieces' logs are in $SH)"; exit 7; fi
done
bad=$(grep -l -v -x 0 $SH/*_[0-9].rc 2>/dev/null | tr '\n' ' ')
[ -z "$bad" ] || { log "pieces of the evaluation failed: $bad"; exit 8; }
log "every piece of the evaluation has ended: $(ls $OUT/$NAME/*/natural__*.pt 2>/dev/null | wc -l) files of $NAME, $(ls $OUT/$REF/*/natural__*.pt 2>/dev/null | wc -l) of $REF"

# ---- 2b. the control: the first clip of each weight once more, by a separate process on a free card
read -ra H <<< "$(freecards here)"; read -ra T <<< "$(freecards there)"
if [ ${#H[@]} -gt 0 ]; then cnode=here; ccard=${H[0]}; elif [ ${#T[@]} -gt 0 ]; then cnode=there; ccard=${T[0]}; else cnode=none; fi
if [ "$cnode" != none ]; then
  for n in $NAME $REF; do head -n 1 $SH/${n}_0.src | tr '\n' ' ' > $SH/control_$n.src
    launch $cnode $ccard "control_$n" "$SH/control" "$n=$( [ "$n" = "$NAME" ] && echo $RUN/ckpt/$TAG.pt || echo $REFCK )"; done
  t0=$(date +%s)
  until [ -s $SH/control_$NAME.rc ] && [ -s $SH/control_$REF.rc ]; do
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { log "the control pieces are not done after 30 min"; break; }; sleep 10
  done
  docker exec -w $G -e PYTHONPATH=. -e OMP_NUM_THREADS=8 halo-npu $PY /data/halo/ops/sync5k_final_control.py \
    "$OUT" "$SH/control" "$NAME" "$REF" "$(tr -d ' \n' < $SH/control_$NAME.src)" > $S/logs/final_control.log 2>&1
  log "control rc=$?: $(grep -a '^CONTROL' $S/logs/final_control.log | tr '\n' ';' | cut -c1-300)"
else log "no free card for the control pieces: skipped"; fi

# ---- 2c. every prediction present; DONE, the preflight record and the pieces' list for the whole set
python3 /data/halo/ops/sync5k_final_pieces.py "$OUT" "$MAN" "$SH" "$NAME" "$REF" > $S/logs/final_pieces.log 2>&1
log "pieces rc=$?: $(tr '\n' ';' < $S/logs/final_pieces.log | cut -c1-300)"

# ---- 3. the recovery file, read in a new process on the CPUs
docker exec -e ASCEND_RT_VISIBLE_DEVICES= -w $S/code/generator -e PYTHONPATH=$S/code/generator -e HF_HOME=/data/halo/hf-cache \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=16 -e MKL_NUM_THREADS=16 halo-npu $PY /data/halo/ops/sync5k_recovery_check.py \
  --run $RUN --prep $PREP --config $CFG --manifest $MAN --out $VAL/final_recovery_check.json --expect $STEP > $S/logs/final_recovery_check.log 2>&1
log "recovery check rc=$?: $(grep -a -c '^ok ' $S/logs/final_recovery_check.log) ok, $(grep -a -c '^FAIL' $S/logs/final_recovery_check.log) failed ($(grep -a -E 'RECOVERY-CHECK' $S/logs/final_recovery_check.log | cut -c1-120))"

# ---- 4. the reports
docker exec -w $G -e VLA2_EVAL_DIR=$OUT -e PYTHONPATH=$G -e OMP_NUM_THREADS=8 halo-npu $PY /data/halo/ops/vla2_scale_report.py \
  $VAL/final_${SET}_report.json $MAN $REF $NAME > $S/logs/final_${SET}_report.txt 2>&1
log "scale report rc=$?: $(grep -a -E '^vla_' $S/logs/final_${SET}_report.txt | tr '\n' ';' | tr -s ' ' | cut -c1-330)"
python3 /data/halo/ops/sync5k_final_report.py $VAL/final_${SET}_report.json $MAN --eval-dir $OUT --new $NAME --ref $REF \
  --out $VAL/final_${SET}_paired.json > $S/logs/final_${SET}_paired.txt 2>&1
log "paired report rc=$?: $(grep -a -E '^== (reading|archive)' $S/logs/final_${SET}_paired.txt | tr '\n' ';' | cut -c1-600)"
log "=== final chain ended"
