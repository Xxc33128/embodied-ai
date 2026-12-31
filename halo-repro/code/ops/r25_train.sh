#!/bin/bash
# R25 on ONE NPU card (inside the halo-npu container): train the arm with the frozen recipe, then evaluate it on the
# frozen manifest.   r25_train.sh CARD ARM [SUB]
# An original-representation arm is first checked file by file against the archived weight of its seed (dev source).
# SUB (optional) is a suffix for a smoke pass: its own cfg/ckpt/log/eval/check directories and manifest$SUB.json; the
# card-time ledger is shared (read by r25_watch.py and r25_score.py): the training interval, then the check and
# evaluation intervals. The training is stopped at TRAIN_CAP seconds; nothing more is started when the package's
# remaining allowance is smaller than EVAL_RESERVE. EVAL_SOURCES restricts the evaluation to those episode ids.
CARD=$1; ARM=$2; SUB=${3:-}
R=/data/halo/diag/r25/npu; PY=/data/halo/envs/gen-venv/bin/python
C="$R/cfg$SUB"; K="$R/ckpt$SUB"; L="$R/log$SUB"; E="$R/eval$SUB"; H="$R/check$SUB"; M="$R/manifest$SUB.json"
UM=/data/halo/diag/r15_sw/manifest_uniform.json; FX=/data/halo/diag/r16_mirror_fx
TRAIN_CAP=${TRAIN_CAP:-2700}; EVAL_RESERVE=${EVAL_RESERVE:-600}; TOTAL=28800; SOURCES=${EVAL_SOURCES:-}
mkdir -p "$L" "$K" "$E" "$H"
cd /data/halo/halo-repo/generator || exit 1
export ASCEND_RT_VISIBLE_DEVICES=$CARD PYTHONPATH=. HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
log(){ echo "[$(date +%H:%M:%S) card$CARD] $*" | tee -a "$L/card_$CARD.log"; }
start(){ echo "{\"kind\": \"$1\", \"card\": $CARD, \"arm\": \"$ARM\", \"t0\": $2, \"event\": \"start\"}" >> "$R/card_seconds.jsonl"; }
fin(){ echo "{\"kind\": \"$1\", \"card\": $CARD, \"arm\": \"$ARM\", \"t0\": $2, \"t1\": $3, \"seconds\": $(( $3 - $2 )), \"rc\": $4, \"event\": \"end\"}" >> "$R/card_seconds.jsonl"; }
used(){ "$PY" /data/halo/ops/r25_used.py "$R/card_seconds.jsonl"; }
[ -f "$C/$ARM.yaml" ] || { log "NO-CONFIG $ARM"; exit 1; }
[ -e "$K/$ARM/final_model.pt" ] && { log "ALREADY-TRAINED $ARM"; exit 1; }
log "TRAIN-START $ARM cfg_sha=$(sha256sum "$C/$ARM.yaml" | cut -c1-16) train_sha=$(sha256sum scripts/train.py | cut -c1-16) omp=$OMP_NUM_THREADS cap=$TRAIN_CAP"
T0=$(date +%s); start train "$T0"
timeout -s INT --kill-after=30 "$TRAIN_CAP" "$PY" scripts/train.py --config "$C/$ARM.yaml" --device npu:0 \
  --train-episodes 10000,11000,11001 --val-episodes "" --eval-every 0 \
  --r16-fx "$FX" --r16-view mirrored --r15-uniform-manifest "$UM" --r16-batch-size 16 \
  --arm "$ARM" --tail-loss-weight 0 --checkpoint-dir "$K/$ARM" > "$L/train_$ARM.log" 2>&1
RC=$?; T1=$(date +%s); fin train "$T0" "$T1" "$RC"
log "TRAIN-END $ARM rc=$RC seconds=$((T1 - T0))"
if [ "$RC" != 0 ] || [ ! -s "$K/$ARM/final_model.pt" ]; then log "TRAIN-FAILED $ARM"; exit 1; fi
sha256sum "$K/$ARM/final_model.pt" | cut -c1-64 > "$K/$ARM/final_model.sha256"
log "WEIGHT $ARM sha=$(cat "$K/$ARM/final_model.sha256") $(grep -a "run_record\] consumed" "$L/train_$ARM.log" | tail -1 | cut -c1-130)"
run(){ # KIND, then the evaluator's arguments
  local KIND=$1; shift
  local U; U=$(used)
  if [ $(( U + EVAL_RESERVE )) -gt "$TOTAL" ]; then log "CAP-SKIP $KIND $ARM used=$U"; return 4; fi
  local t0; t0=$(date +%s); start "$KIND" "$t0"
  "$PY" "$@" > "$L/${KIND}_$ARM.log" 2>&1; local rc=$?
  fin "$KIND" "$t0" "$(date +%s)" "$rc"
  log "$KIND-END $ARM rc=$rc"
}
[ -n "$SOURCES" ] && set -- --sources $SOURCES || set --
case "$ARM" in                                  # the archived recipe weight of this arm's seed
  r25o_m_t0_s*) run check /data/halo/ops/r25_eval.py --manifest "$M" --out "$H" --weights "$ARM" \
            --sources 9001 --check-archived "/data/halo/diag/r20/eval/h3_m_t0_s${ARM##*_s}" ;;
  smokeo_s42) run check /data/halo/ops/r25_eval.py --manifest "$M" --out "$H" --weights "$ARM" \
            --sources 9001 --check-archived /data/halo/diag/r20/eval/h3_m_t0_s42 ;;
esac
run eval /data/halo/ops/r25_eval.py --manifest "$M" --out "$E" --weights "$ARM" "$@"
log "FILES $ARM eval=$(ls "$E/$ARM"/*/natural__*.pt 2>/dev/null | wc -l)"
log "CARD-DONE $ARM"
