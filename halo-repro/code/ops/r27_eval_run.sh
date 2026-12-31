#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-A: ONE replay of the first LIMIT clips of CLIPS_LIST with a checkpoint, half of the clips on GPU-A and
# half on GPU-B (through the worker there; when GPU-B does not answer within ten minutes GPU-A's half is all that
# is recorded).   r27_eval_run.sh CHECKPOINT CLIPS_LIST LIMIT TAG JOB_N
# The merged record is /data/halo/diag/r27/eval/<TAG>.json; with a TAG of the form it<N> a line goes to
# progress.jsonl. JOB_N must be a job number GPU-B's worker has not seen.
. /data/halo/ops/r27_t4_env.sh
CKPT=$1; LIST=$2; LIMIT=$3; TAG=$4; N=$5
SHARE=$R27/share; C=$SHARE/ctrl; K=$SHARE/ckpt; EV=$R27/eval; DATA=${DATA:-/data/halo/data/r27}; export DATA
IP2=$(cat "$R27/${GPU_B}_addr")
[ -s "$CKPT" ] || { echo "EVAL $TAG: no checkpoint $CKPT"; exit 1; }
SHA=$(sha256sum "$CKPT" | cut -c1-64)
ln -f "$CKPT" "$K/$(basename "$CKPT")" 2>/dev/null || cp "$CKPT" "$K/$(basename "$CKPT")"
mapfile -t CLIPS < <(head -n "$LIMIT" "$LIST")
NP0=$(( ${#CLIPS[@]} - ${#CLIPS[@]} / 2 ))
"$PY" /data/halo/ops/r27_eval_job.py "$LIST" "$LIMIT" "$N" "$(basename "$CKPT")" "$SHA" "$TAG" "$C/.seg"
mv "$C/.seg" "$C/segment.json"; echo "EVAL-T0 $TAG $(date -Iseconds) clips=${#CLIPS[@]} ${GPU_A}=$NP0 ckpt=$(basename "$CKPT")"
T0=$(date +%s)
( cd "$TRK" && env OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp MOTION_STORE=cpu timeout 40m "$PY" training/scripts/rsl_rl/r27_eval.py \
    --task Halo-MotionTracking-Robot_Terrain-PreRL-Play --headless --num_envs "$NP0" --seed 7 --checkpoint "$CKPT" \
    --motion_data "${CLIPS[@]:0:$NP0}" --out "$EV/${TAG}_${GPU_A}.json" --phases "$DATA/phases.json" > "$EV/${TAG}_${GPU_A}.log" 2>&1 )
RC0=$?
RC1=1; END=$(( $(date +%s) + 600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  S=$(curl -s -m 10 "http://$IP2:18766/latest.json" 2>/dev/null)
  ST=$(echo "$S" | "$PY" -c 'import json, sys
j = json.load(sys.stdin); print(j.get("state", "") if j.get("n") == int(sys.argv[1]) else "")' "$N" 2>/dev/null)
  [ "$ST" = done ] && { curl -s -m 60 -o "$EV/${TAG}_${GPU_B}.json" "http://$IP2:18766/eval_$N.json" && RC1=0; break; }
  [ "$ST" = failed ] && break
  sleep 10
done
[ $RC1 = 0 ] && [ -s "$EV/${TAG}_${GPU_B}.json" ] || { echo "EVAL $TAG: ${GPU_B} half missing (rc0=$RC0)"; rm -f "$EV/${TAG}_${GPU_B}.json"; }
"$PY" /data/halo/ops/r27_eval_merge.py "$EV/$TAG.json" "$EV/${TAG}_${GPU_A}.json" "$EV/${TAG}_${GPU_B}.json" "${TAG#it}" "$CKPT"
echo "{\"host\": \"${GPU_A}\", \"kind\": \"eval\", \"tag\": \"$TAG\", \"t0\": $T0, \"t1\": $(date +%s), \"seconds\": $(( $(date +%s) - T0 )), \"rc\": $RC0}" >> "$R27/logs/seconds.jsonl"
echo "EVAL-DONE $TAG rc0=$RC0 rc1=$RC1 seconds=$(( $(date +%s) - T0 ))"
[ $RC0 = 0 ] || grep -a "Traceback\|Error" "$EV/${TAG}_${GPU_A}.log" | cut -c1-300 | tail -n 4
exit $RC0
