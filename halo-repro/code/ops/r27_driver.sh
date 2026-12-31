#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27, on GPU-A (a daemon in its own session): the long training in segments that end at the replay iterations
# (200, then every 500), node 0 of the two-node run with GPU-B's worker (ops/r27_worker.sh); a segment where GPU-B
# does not answer runs on GPU-A alone at 2,048 environments. Each segment continues from the last complete
# checkpoint (model, optimizer, cumulative iteration count). After every segment: a replay of a fixed development
# subset, half on each T4. Ledger: /data/halo/diag/r27/logs/seconds.jsonl (T4 seconds per job, both hosts),
# progress.jsonl (one line per replay), driver_state.json (where the run stands).
#   nohup bash /data/halo/ops/r27_driver.sh > /data/halo/diag/r27/driver.log 2>&1 </dev/null &
# Control files in /data/halo/diag/r27/:
#   STOP   finish soon (the segment is interrupted after its next periodic checkpoint) -> final acceptance -> exit
#   PAUSE  no new segment while the file exists
# Every job given to GPU-B (a probe, a training segment, a replay) gets its own number, so a repeated segment is
# never mistaken for one already handled. Settings (environment): NENV=1024 (per node; 2048 when GPU-A runs alone),
# SEED0=42, SEED1=1042, RUN=r27_main_s42, EVAL_N=40 (the fixed subset: first 40 of the development list),
# FIRST_EVAL=200, EVAL_EVERY=500.
. /data/halo/ops/r27_t4_env.sh
. /data/halo/ops/r27_tree.sh
NENV=${NENV:-1024}; NENV_SINGLE=${NENV_SINGLE:-2048}; SEED0=${SEED0:-42}; SEED1=${SEED1:-1042}
RUN=${RUN:-r27_main_s42}; export RUN; EVAL_N=${EVAL_N:-40}; FIRST_EVAL=${FIRST_EVAL:-200}; EVAL_EVERY=${EVAL_EVERY:-500}
DATA=${DATA:-/data/halo/data/r27}; export DATA
DATA_ARGS=${DATA_ARGS:-"--motion_data_folder $DATA/train_p0 $DATA/train_p1 $DATA/train_p2 $DATA/train_p3"}
DEV_LIST=${DEV_LIST:-$DATA/dev_list.txt}
SHARE=$R27/share; C=$SHARE/ctrl; K=$SHARE/ckpt; EV=$R27/eval
LOGS=$TRK/logs/rsl_rl/motion_tracking_scene_prerl
IP1=$(cat "$R27/master_addr"); IP2=$(cat "$R27/${GPU_B}_addr")
mkdir -p "$C" "$K" "$EV" "$R27/logs" "$R27/tmp"
ST=$R27/driver_state.json; PROG=$R27/progress.jsonl; SEC=$R27/logs/seconds.jsonl
PYJ=$PY
DRIVER=$$
JOB_FILE=$R27/job_number
hb() { date +%s > "$C/.hb" && mv "$C/.hb" "$C/heartbeat"; }
g2() { curl -s -m 10 "http://$IP2:18766/latest.json" 2>/dev/null; }       # GPU-B's state, or nothing
jget() { "$PYJ" -c 'import json, sys
try:
    j = json.loads(sys.argv[1]); v = j.get(sys.argv[2])
    print("" if v is None else (json.dumps(v) if isinstance(v, (list, dict)) else v))
except Exception:
    print("")' "$1" "$2" 2>/dev/null; }
publish() { printf '%s\n' "$2" > "$C/.seg" && mv "$C/.seg" "$C/segment.json"; echo "PUBLISH n=$1 $2"; }
node0() { printf '{"n": %s, "state": "%s", "rc": %s, "t": "%s"}\n' "$1" "$2" "${3:-0}" "$(date -Iseconds)" > "$C/.n0" && mv "$C/.n0" "$C/node0.json"; }
log() { echo "DRIVER $(date -Iseconds) $*"; }
next_job() { JOB=$(( $(cat "$JOB_FILE" 2>/dev/null || echo 0) + 1 )); echo "$JOB" > "$JOB_FILE"; }
state_save() { "$PYJ" - "$1" "$ST" <<'EOF'
import json, sys
k = json.loads(sys.argv[1])
json.dump(k, open(sys.argv[2], "w"), indent=1)
EOF
}
state_load() { if [ -s "$ST" ]; then cat "$ST"; else echo '{"iter": 0, "load_run": "", "ckpt": "", "segments": 0, "retries": 0}'; fi; }
newest_ckpt() {                    # newest complete checkpoint at or below iteration $2 in run dir $1: "<run> <file> <iter>"
  "$PYJ" - "$1" "$2" <<'EOF'
import os, re, sys, zipfile
d, top = sys.argv[1], int(sys.argv[2])
best = -1
for f in os.listdir(d) if os.path.isdir(d) else []:
    p = os.path.join(d, f)
    m = re.fullmatch(r"model_(\d+)\.pt", f)
    if not m or os.path.getsize(p) < 1_000_000 or not (0 <= int(m.group(1)) <= top) or int(m.group(1)) <= best:
        continue
    try:                                   # a checkpoint is complete when its archive is
        if zipfile.ZipFile(p).testzip() is None:
            best = int(m.group(1))
    except Exception:
        pass
print(f"{os.path.basename(d)} model_{best}.pt {best}" if best >= 0 else "")
EOF
}
wait_node1() {                     # wait up to $2 s for GPU-B's state on job $3 to match the pattern $1 ("a|b");
  local END=$(( $(date +%s) + $2 )) S STATE   # 0 if it does, 1 on "failed" or on timeout
  while [ "$(date +%s)" -lt "$END" ]; do
    S=$(g2); STATE=$(jget "$S" state)
    if [ "$(jget "$S" n)" = "$3" ]; then
      [[ "$STATE" =~ ^($1)$ ]] && return 0
      [ "$STATE" = failed ] && return 1
    fi
    sleep 5
  done
  return 1
}
run_eval() {                       # run_eval ITER CKPT_PATH TAG: the fixed development subset, half on each T4
  next_job
  bash /data/halo/ops/r27_eval_run.sh "$2" "$DEV_LIST" "$EVAL_N" "$3" "$JOB"
}

# ---------------------------------------------------------------- the daemon
( while kill -0 "$DRIVER" 2>/dev/null; do hb; sleep 15; done ) &
log "driver start pid=$DRIVER run=$RUN nenv=$NENV (alone $NENV_SINGLE) seeds $SEED0/$SEED1 eval_n=$EVAL_N first=$FIRST_EVAL every=$EVAL_EVERY"
node0 0 idle
while :; do
  IFS='|' read -r ITER LOAD_RUN CKPT SEG_N RETRIES <<< "$(state_load | "$PYJ" -c 'import json, sys; j = json.load(sys.stdin); print("|".join(str(v) for v in (j.get("iter") or 0, j.get("load_run") or "", j.get("ckpt") or "", j.get("segments", 0) + 1, j.get("retries", 0))))')"
  TARGET=$("$PYJ" -c 'import sys
it, first, every = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
print(first if it < first else first + ((it - first) // every + 1) * every)' "$ITER" "$FIRST_EVAL" "$EVAL_EVERY")
  ITERS=$(( TARGET - ITER ))
  [ "$ITERS" -gt 0 ] || { log "no iterations to run (iter=$ITER target=$TARGET): stopping"; break; }
  while [ -e "$R27/PAUSE" ] && [ ! -e "$R27/STOP" ]; do log "paused"; sleep 30; done
  # is GPU-B following? (an idle job must come back as idle on the same number)
  next_job; PROBE=$JOB
  publish "$PROBE" "{\"n\": $PROBE, \"kind\": \"idle\"}"
  MODE=alone
  if wait_node1 idle 75 "$PROBE"; then MODE=ddp; else log "${GPU_B} does not answer: running this segment on ${GPU_A} alone"; fi
  RES=""
  if [ -n "$LOAD_RUN" ] && [ -n "$CKPT" ]; then
    RES=", \"resume_run\": \"$LOAD_RUN\", \"resume_ckpt\": \"$CKPT\", \"resume_sha\": \"$(sha256sum "$LOGS/$LOAD_RUN/$CKPT" | cut -c1-64)\""
    [ "$MODE" = ddp ] && ln -f "$LOGS/$LOAD_RUN/$CKPT" "$K/$CKPT"
  fi
  REPORT="--motion-report $R27/logs/motion_report_seg$(printf '%03d' "$SEG_N").json"
  ARGS_JSON=$("$PYJ" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' agent.save_interval=100 $DATA_ARGS $REPORT)
  next_job; SEGJOB=$JOB
  if [ "$MODE" = ddp ]; then
    publish "$SEGJOB" "{\"n\": $SEGJOB, \"kind\": \"train\", \"iters\": $ITERS, \"num_envs\": $NENV, \"seed\": $SEED1, \"run\": \"$RUN\", \"args\": $ARGS_JSON$RES}"
    wait_node1 "armed|running|done" 240 "$SEGJOB" || { log "${GPU_B} did not arm: running this segment on ${GPU_A} alone"; MODE=alone; next_job; publish "$JOB" "{\"n\": $JOB, \"kind\": \"idle\"}"; }
  fi
  T0=$(date +%s)
  if [ "$MODE" = ddp ]; then
    log "segment $SEG_N (job $SEGJOB): iterations $ITER..$((TARGET - 1)) ddp $NENV envs per node, resume ${LOAD_RUN:-random init} ${CKPT}"
    node0 "$SEGJOB" running
    setsid env R27_RESUME="${LOAD_RUN:+$LOAD_RUN $CKPT}" bash /data/halo/ops/r27_ddp_node.sh 0 "$IP1" "$ITERS" "$NENV" "$SEED0" "$RUN" agent.save_interval=100 $DATA_ARGS $REPORT > "$R27/logs/driver_node0_$SEG_N.out" 2>&1 < /dev/null &
  else
    log "segment $SEG_N: iterations $ITER..$((TARGET - 1)) alone $NENV_SINGLE envs, resume ${LOAD_RUN:-random init} ${CKPT}"
    node0 "$SEGJOB" running
    setsid env R27_RESUME="${LOAD_RUN:+$LOAD_RUN $CKPT}" bash /data/halo/ops/r27_train_single.sh "$ITERS" "$NENV_SINGLE" "$SEED0" "$RUN" agent.save_interval=100 $DATA_ARGS $REPORT > "$R27/logs/driver_node0_$SEG_N.out" 2>&1 < /dev/null &
  fi
  WP=$!
  INTERRUPTED=0; G2FAIL=0
  while kill -0 "$WP" 2>/dev/null; do
    if [ "$MODE" = ddp ] && [ "$G2FAIL" = 0 ] && [ "$(jget "$(g2)" n)" = "$SEGJOB" ] && [ "$(jget "$(g2)" state)" = failed ]; then
      log "${GPU_B} failed on this segment: stopping node 0"      # it would sit in the collectives until they time out
      r27_stop_tree "$WP"; G2FAIL=1
    fi
    if [ -e "$R27/STOP" ] && [ "$INTERRUPTED" = 0 ] && [ $(( TARGET - ITER )) -gt 25 ]; then
      # STOP: let the run reach its next periodic checkpoint (one every 100 iterations; the first saved after the
      # flag appeared), then stop the training processes there. Periodic saves are model_X00.pt, the segment-end save
      # is model_<target-1>.pt; within 25 iterations of the target the run is left to finish by itself.
      RUNDIR=$(ls -dt "$LOGS"/*_"$RUN" 2>/dev/null | head -1)
      CK=$(find "$RUNDIR" -maxdepth 1 -name "model_*.pt" -newer "$R27/STOP" 2>/dev/null | sort -V | tail -1)
      if [ -n "$CK" ]; then
        N=${CK##*model_}; N=${N%.pt}
        sleep 45                                   # the save of a 382 MB file takes a few seconds
        if [ $(( TARGET - N )) -gt 25 ] && "$PYJ" -c 'import sys, zipfile; sys.exit(0 if zipfile.ZipFile(sys.argv[1]).testzip() is None else 1)' "$CK" 2>/dev/null; then
          log "STOP: interrupting after checkpoint $(basename "$CK")"
          r27_stop_tree "$WP"; INTERRUPTED=1
        fi
      fi
    fi
    sleep 20
  done
  wait "$WP"; RC=$?
  [ "$RC" = 0 ] && node0 "$SEGJOB" done || node0 "$SEGJOB" failed "$RC"
  RUNDIR=$(ls -dt "$LOGS"/*_"$RUN" 2>/dev/null | head -1)
  T1=$(date +%s)
  G2RC=""
  if [ "$MODE" = ddp ]; then wait_node1 "done|failed" 180 "$SEGJOB" && { [ "$(jget "$(g2)" state)" = done ] && G2RC=0 || G2RC=1; } || G2RC=timeout; fi
  log "segment $SEG_N: node0 rc=$RC ${GPU_B} rc=${G2RC:-n/a} seconds=$((T1 - T0)) run=$RUNDIR ckpts=$(ls "$RUNDIR"/model_*.pt 2>/dev/null | xargs -n1 basename 2>/dev/null | sort -V | tail -n 4 | tr '\n' ' ')"
  if [ "$RC" = 0 ] && { [ "$MODE" = alone ] || [ "$G2RC" = 0 ]; } && [ -s "$RUNDIR/model_$((TARGET - 1)).pt" ]; then
    read -r LOAD_RUN CKPT ITER <<< "$(newest_ckpt "$RUNDIR" "$((TARGET - 1))")"
    ITER=$(( ITER + 1 ))
    state_save "{\"iter\": $ITER, \"load_run\": \"$LOAD_RUN\", \"ckpt\": \"$CKPT\", \"segments\": $SEG_N, \"retries\": 0, \"mode\": \"$MODE\"}"
    run_eval "$ITER" "$LOGS/$LOAD_RUN/$CKPT" "it$ITER"
  else
    # the newest complete checkpoint anywhere in this run, if it is ahead of the state; else the state stands
    BEST=$(for d in "$LOGS"/*_"$RUN"; do newest_ckpt "$d" "$((TARGET - 1))"; done 2>/dev/null | "$PYJ" -c 'import sys
best = (-1, "")
for l in sys.stdin:
    p = l.split()
    if len(p) == 3 and int(p[2]) > best[0]: best = (int(p[2]), l.strip())
print(best[1])')
    if [ -n "$BEST" ] && [ $(( $(echo "$BEST" | cut -d" " -f3) + 1 )) -gt "$ITER" ]; then
      read -r LOAD_RUN CKPT ITER <<< "$BEST"; ITER=$(( ITER + 1 ))
    fi
    RETRIES=$(( ${RETRIES:-0} + 1 ))
    log "segment $SEG_N failed: back to ${CKPT:-random init} (iter $ITER), failure $RETRIES in a row"
    state_save "{\"iter\": $ITER, \"load_run\": \"$LOAD_RUN\", \"ckpt\": \"$CKPT\", \"segments\": $SEG_N, \"retries\": $RETRIES, \"mode\": \"$MODE\", \"last_rc\": $RC, \"${GPU_B}_rc\": \"$G2RC\"}"
    if [ "$RETRIES" -ge 4 ]; then
      log "four failures in a row: paused until /data/halo/diag/r27/GO appears"
      while [ ! -e "$R27/GO" ]; do sleep 60; done
      rm -f "$R27/GO"; RETRIES=0
      state_save "{\"iter\": $ITER, \"load_run\": \"$LOAD_RUN\", \"ckpt\": \"$CKPT\", \"segments\": $SEG_N, \"retries\": 0, \"mode\": \"$MODE\"}"
    fi
    sleep 20
  fi
  if [ -e "$R27/STOP" ]; then log "STOP: final acceptance"; bash /data/halo/ops/r27_final.sh; log "STOP: done, exiting"; break; fi
done
publish 99999 '{"n": 99999, "kind": "quit"}'
