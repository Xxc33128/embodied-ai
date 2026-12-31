#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# VLA data-scale wave on the re-render: evaluate a list of weights on the held-out rooms, ONE card (inside the
# halo-npu container; 2026-12-03).   vla2_scale_eval.sh CARD LIST_FILE [MANIFEST ...]      (VLA2_HOST=NPU-B on the second NPU host)
# LIST_FILE holds one NAME=CHECKPOINT a line, in order (ops/vla_eval.py reads the run record next to the checkpoint:
# a snapshot of an arm lies in the arm's checkpoint directory). MANIFEST defaults to the lines of
# stage/eval_manifests.txt. A weight is skipped when its DONE file exists or another process holds it (a directory
# stage/eval/NAME.running with host and pid; the arm's own evaluation after training, ops/vla2_scale_train2.sh, makes
# the same DONE file, so nothing is evaluated twice). Output stage/eval/NAME, log stage/log/eval_NAME.log, the card
# log, and card time in the farm's ledger (kind eval, arm NAME, set = the evaluation set version).
# A side run on another evaluation set (2026-12-03, the three-room v3 next to v1): VLA2_EVAL_DIR=another output
# directory, VLA2_MANIFESTS=another list of manifests, VLA2_EVAL_TAG=a suffix for the log and the ledger rows.
CARD=$1; LIST=$2; shift 2
R=/data/halo/diag/vla2/farm5k; S=$R/stage; PY=/data/halo/envs/gen-venv/bin/python; HOST=${VLA2_HOST:-$NPU_A}
OUT=${VLA2_EVAL_DIR:-$S/eval}      # a test run may point the output elsewhere (VLA2_EVAL_DIR of ops/vla2_scale_report.py)
TAG=${VLA2_EVAL_TAG:-}             # of a side run: its log is stage/log/eval_NAME_TAG.log and its ledger rows carry it
mkdir -p "$S/log" "$S/eval" "$OUT" "$R"
cd /data/halo/halo-repo/generator || exit 1
export ASCEND_RT_VISIBLE_DEVICES=$CARD PYTHONPATH=. HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
log(){ echo "[$(date +%H:%M:%S) $HOST card$CARD] $*" | tee -a "$S/log/card_${HOST}_$CARD.log"; }
[ -s "$LIST" ] || { log "NO-LIST $LIST"; exit 1; }
if [ $# -gt 0 ]; then for m in "$@"; do MARGS+=(--manifest "$m"); done
else ML=${VLA2_MANIFESTS:-$S/eval_manifests.txt}; [ -s "$ML" ] || { log "NO-MANIFEST (no held-out-room manifests yet)"; exit 1; }
  MARGS=(); while read -r m; do [ -n "$m" ] && MARGS+=(--manifest "$m"); done < "$ML"; fi
SETS=$(printf '%s\n' "${MARGS[@]}" | awk 'NR % 2 == 0 {n = split($0, p, "/"); printf "%s%s", (c++ ? "," : ""), p[n - 1]}')      # v1, v3, ...
[ "${#MARGS[@]}" -gt 0 ] || { log "NO-MANIFEST (nothing to evaluate on)"; exit 1; }
while read -r line; do
  [ -n "$line" ] || continue
  NAME=${line%%=*}; CK=${line#*=}
  [ -s "$OUT/$NAME/DONE" ] && { log "EVAL-SKIP $NAME: done already"; continue; }
  [ -s "$CK" ] && [ -s "$(dirname "$CK")/run_record.json" ] || { log "EVAL-NO-WEIGHT $NAME ($CK or its run record is missing)"; continue; }
  if ! mkdir "$OUT/$NAME.running" 2>/dev/null; then log "EVAL-BUSY $NAME ($(cat "$OUT/$NAME.running" 2>/dev/null))"; continue; fi
  echo "$HOST card$CARD pid$$ $(date -Iseconds)" > "$OUT/$NAME.running/owner"
  log "EVAL-START $NAME ck=$CK manifests=$(( ${#MARGS[@]} / 2 ))"
  T0=$(date +%s); echo "{\"kind\": \"eval\", \"host\": \"$HOST\", \"card\": $CARD, \"arm\": \"$NAME\", \"set\": \"$SETS\", \"tag\": \"$TAG\", \"t0\": $T0, \"event\": \"start\"}" >> "$R/card_seconds.jsonl"
  "$PY" /data/halo/ops/vla_eval.py "${MARGS[@]}" --weights "$NAME=$CK" --out "$OUT" > "$S/log/eval_$NAME${TAG:+_$TAG}.log" 2>&1; RC=$?
  T1=$(date +%s); echo "{\"kind\": \"eval\", \"host\": \"$HOST\", \"card\": $CARD, \"arm\": \"$NAME\", \"set\": \"$SETS\", \"tag\": \"$TAG\", \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"rc\": $RC, \"event\": \"end\"}" >> "$R/card_seconds.jsonl"
  rm -f "$OUT/$NAME.running/owner"; rmdir "$OUT/$NAME.running"      # a failed one (no DONE file) can be taken up again
  log "EVAL-END $NAME rc=$RC seconds=$((T1 - T0)) files=$(ls "$OUT/$NAME"/*/natural__*.pt 2>/dev/null | wc -l)"
done < "$LIST"
log "EVAL-LIST-DONE $(basename "$LIST")"
