#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# VLA data-scale wave on the re-render, staged: ONE arm on ONE card (inside the halo-npu container), then its
# evaluation on the held-out rooms once their manifests exist.
#   vla2_scale_train2.sh CARD ARM [CFG] [MANIFEST] [EVAL]          (VLA2_HOST=NPU-B on the second NPU host)
# CFG and MANIFEST default to the arm's own (/data/halo/diag/vla2/farm5k/stage/cfg/ARM.yaml and
# .../stage/manifest_d<size>_s<seed>.json). EVAL defaults to 1 and runs only while stage/eval_manifests.txt lists
# the held-out-room manifests (one path a line, each passed to ops/vla_eval.py as --manifest); without that file the
# arm ends after training with NO-EVAL and the weights wait for ops/vla2_scale_eval.sh.
# The second form names the host in every log line and ledger row (card_<host>_<n>.log, "host" in card_seconds.jsonl);
# the first form (vla2_scale_train.sh) is the same without the host and stays for the twelve arms started at 03:10.
# Card time goes to /data/halo/diag/vla2/farm5k/card_seconds.jsonl (the generation ledgers the pool script reads are elsewhere).
CARD=$1; ARM=$2; R=/data/halo/diag/vla2/farm5k; S=$R/stage; PY=/data/halo/envs/gen-venv/bin/python; HOST=${VLA2_HOST:-$NPU_A}
CFG=${3:-$S/cfg/$ARM.yaml}; MANIFEST=${4:-$S/manifest_$(echo "$ARM" | sed -E 's/vla_(d[0-9]+)_.*/\1/')_$(echo "$ARM" | sed -E 's/.*_s([0-9]+)/s\1/').json}
EVAL=${5:-1}; TRAIN_CAP=${TRAIN_CAP:-36000}
EPISODES=$(python3 -c "
import json; print(','.join(str(e) for e in json.load(open('$MANIFEST'))['episodes']))")
mkdir -p "$S/log" "$S/ckpt" "$S/eval" "$R"
cd /data/halo/halo-repo/generator || exit 1
export ASCEND_RT_VISIBLE_DEVICES=$CARD PYTHONPATH=. HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
log(){ echo "[$(date +%H:%M:%S) $HOST card$CARD] $*" | tee -a "$S/log/card_${HOST}_$CARD.log"; }
start(){ echo "{\"kind\": \"$1\", \"host\": \"$HOST\", \"card\": $CARD, \"arm\": \"$ARM\", \"t0\": $2, \"event\": \"start\"}" >> "$R/card_seconds.jsonl"; }
fin(){ echo "{\"kind\": \"$1\", \"host\": \"$HOST\", \"card\": $CARD, \"arm\": \"$ARM\", \"t0\": $2, \"t1\": $3, \"seconds\": $(( $3 - $2 )), \"rc\": $4, \"event\": \"end\"}" >> "$R/card_seconds.jsonl"; }
[ -f "$CFG" ] && [ -f "$MANIFEST" ] || { log "NO-CONFIG $ARM ($CFG / $MANIFEST)"; exit 1; }
[ -e "$S/ckpt/$ARM/final_model.pt" ] && { log "ALREADY-TRAINED $ARM"; exit 1; }
log "TRAIN-START $ARM cfg=$(basename "$CFG") manifest=$(basename "$MANIFEST") cfg_sha=$(sha256sum "$CFG" | cut -c1-16) omp=$OMP_NUM_THREADS"
T0=$(date +%s); start train "$T0"
timeout -s INT --kill-after=30 "$TRAIN_CAP" "$PY" scripts/train.py --config "$CFG" --device npu:0 \
  --train-episodes "$EPISODES" --val-episodes "" --eval-every 0 \
  --sample-manifest "$MANIFEST" --mirror-augment halo-vla-mirror \
  --arm "$ARM" --tail-loss-weight 0 --checkpoint-dir "$S/ckpt/$ARM" > "$S/log/train_$ARM.log" 2>&1
RC=$?; T1=$(date +%s); fin train "$T0" "$T1" "$RC"
log "TRAIN-END $ARM rc=$RC seconds=$((T1 - T0))"
[ "$RC" = 0 ] && [ -s "$S/ckpt/$ARM/final_model.pt" ] || { log "TRAIN-FAILED $ARM"; exit 1; }
log "WEIGHT $ARM $(grep -a "run_record\] consumed" "$S/log/train_$ARM.log" | tail -1 | cut -c1-150)"
[ "$EVAL" = 1 ] && [ -s "$S/eval_manifests.txt" ] || { log "NO-EVAL $ARM (no held-out-room manifests yet) CARD-DONE"; exit 0; }
MARGS=(); while read -r m; do [ -n "$m" ] && MARGS+=(--manifest "$m"); done < "$S/eval_manifests.txt"
T0=$(date +%s); start eval "$T0"
"$PY" /data/halo/ops/vla_eval.py "${MARGS[@]}" --weights "$ARM=$S/ckpt/$ARM/final_model.pt" --out "$S/eval" > "$S/log/eval_$ARM.log" 2>&1; RC=$?
fin eval "$T0" "$(date +%s)" "$RC"
log "EVAL-END $ARM rc=$RC files=$(ls "$S/eval/$ARM"/*/natural__*.pt 2>/dev/null | wc -l) CARD-DONE"
