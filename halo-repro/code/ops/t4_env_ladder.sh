#!/bin/bash
# GPU-A (T4): how many parallel environments the Terrain PreRL training task holds.
#   t4_env_ladder.sh [CAP_SECONDS] ["N ..."] [ITERS] [KNOWN_PASS]
#
# KNOWN_PASS: a level that already passed earlier in the same package (its seconds are in the ledger);
# when the ladder is resumed above it, the bisection starts from it.
#
# One level = train.py with N environments for ITERS iterations from a fresh policy (no checkpoint).
# A level passes when the process exits 0 and logs every iteration. Recorded per level: wall seconds,
# peak GPU memory (nvidia-smi every 2 s) and the trainer's own per-iteration collection / learning
# time over the last ten iterations. The ladder climbs from the smallest N, stops at the first level
# that does not pass, then halves the gap between the last pass and that failure twice more.
#   A level is not started while any process holds the GPU; a running level is stopped (own session
#   only) as soon as another process appears on it; nothing runs past the package cap.
CAP=${1:-3600}; LIST=${2:-"128 256 512 1024 2048 4096"}; ITERS=${3:-20}; WARM=10; RUNMAX=1200; KNOWN_PASS=${4:-}
R=/data/halo/diag/t4_env_ladder; PY=/data/envs/halo-tracker/bin/python
mkdir -p $R; touch $R/seconds.jsonl $R/results.jsonl; echo $$ > $R/ladder.pid
cd /data/halo/halo-repo/tracker || exit 1
say() { echo "$(date +%H:%M:%S) $*"; }
used() { sed 's/.*"seconds": \([0-9]*\).*/\1/' $R/seconds.jsonl | awk '{s+=$1} END {print s+0}'; }
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | grep -v '^$'; }
stop_session() {   # every process of this level's own training session, and nothing else
  for P in $(ps -eo pid,sid | awk -v s="$1" '$2==s {print $1}'); do kill -TERM $P 2>/dev/null; done
  sleep 20
  for P in $(ps -eo pid,sid | awk -v s="$1" '$2==s {print $1}'); do kill -KILL $P 2>/dev/null; done
}
MAXSEC=60; STATUS=""
one() {
  local N=$1; STATUS=""
  if [ -n "$(apps)" ]; then say "N=$N: GPU busy ($(apps | wc -l) process(es)), not started"; STATUS=busy; return; fi
  local est=$((120 + MAXSEC * 3 / 2))
  if [ $(( $(used) + est )) -gt "$CAP" ]; then say "N=$N: cap $CAP s would be exceeded (used $(used) s), not started"; STATUS=cap; return; fi
  local LOG=$R/train_$N.log T0=$(date +%s) PEAK=0 LASTA=""
  say "N=$N: start (used $(used) s)"
  setsid env OMNI_KIT_ACCEPT_EULA=YES $PY training/scripts/rsl_rl/train.py \
    --task Halo-MotionTracking-Robot_Terrain-PreRL --headless \
    --motion_data_folder data/g1_processed/robot-terrain/labsofa --num_envs $N --max_iterations $ITERS \
    --run_name t4ladder_$N agent.save_interval=100000 > $LOG 2>&1 &
  local PID=$!
  sleep 2
  local SID=$(ps -o sid= -p $PID 2>/dev/null | tr -d ' ')
  [ -n "$SID" ] || say "N=$N: no session id for pid $PID"
  while kill -0 $PID 2>/dev/null; do
    local M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    case "$M" in ''|*[!0-9]*) ;; *) [ "$M" -gt "$PEAK" ] && PEAK=$M ;; esac
    local A=$(apps | tr '\n' ' ')
    if [ "$A" != "$LASTA" ]; then      # which processes hold the GPU while this level runs
      { echo "$(date +%H:%M:%S)"; for P in $A; do echo "  pid $P sid $(ps -o sid= -p $P 2>/dev/null | tr -d ' ') $(ps -o args= -p $P 2>/dev/null | cut -c1-140)"; done; } >> $R/apps_$N.log
      LASTA=$A
    fi
    local OTHER=""
    for P in $A; do
      read -r ST SSID <<< "$(ps -o stat=,sid= -p $P 2>/dev/null)"
      case "$ST" in ''|Z*) continue ;; esac                  # gone, or exited and not reaped yet
      [ -n "$SID" ] && [ "$SSID" = "$SID" ] && continue     # this level's own training session
      ps -o args= -p $P 2>/dev/null | grep -q "halo" && continue
      OTHER="$OTHER pid $P [$ST $(ps -o args= -p $P 2>/dev/null | cut -c1-80)]"
    done
    if [ -n "$OTHER" ]; then
      say "N=$N: another process on the GPU ($OTHER) -> this level is stopped"
      [ -n "$SID" ] && stop_session $SID; STATUS=yielded; break
    fi
    if [ $(( $(date +%s) - T0 )) -gt $RUNMAX ] || [ $(( $(used) + $(date +%s) - T0 )) -gt "$CAP" ]; then
      say "N=$N: over its time allowance (level $RUNMAX s, package $CAP s) -> this level is stopped"
      [ -n "$SID" ] && stop_session $SID; STATUS=timeout; break
    fi
    sleep 2
  done
  wait $PID 2>/dev/null; local RC=$?
  local T1=$(date +%s); local S=$((T1 - T0))     # two statements: one local line expands both words before assigning
  echo "{\"name\": \"t4ladder_$N\", \"n\": $N, \"rc\": $RC, \"seconds\": $S}" >> $R/seconds.jsonl
  local P=$($PY /data/halo/ops/t4_env_ladder_parse.py $LOG $N $ITERS $WARM)
  if [ -z "$STATUS" ]; then
    if [ "$RC" = 0 ] && [ "$(echo "$P" | sed 's/.*"iters_logged": \([0-9]*\).*/\1/')" = "$ITERS" ]; then STATUS=pass; else STATUS=fail; fi
  fi
  [ $S -gt $MAXSEC ] && MAXSEC=$S
  echo "$P" | sed "s/^{/{\"n\": $N, \"status\": \"$STATUS\", \"rc\": $RC, \"wall_s\": $S, \"peak_mb\": $PEAK, /" >> $R/results.jsonl
  say "N=$N: $STATUS rc=$RC wall=${S}s peak=${PEAK}MiB $(echo "$P" | cut -c1-260)"
}

LASTPASS=${KNOWN_PASS:-}; FIRSTFAIL=""; STOP=""
for N in $LIST; do
  one $N
  case $STATUS in
    busy|cap) STOP=$STATUS; break ;;
    pass) LASTPASS=$N ;;
    *) FIRSTFAIL=$N; break ;;
  esac
done
if [ -z "$STOP" ] && [ -n "$FIRSTFAIL" ] && [ -n "$LASTPASS" ]; then    # two more cuts in the gap
  LO=$LASTPASS; HI=$FIRSTFAIL
  for i in 1 2; do
    MID=$(( (LO + HI) / 2 )); [ "$MID" != "$LO" ] || break
    one $MID
    case $STATUS in
      busy|cap) STOP=$STATUS; break ;;
      pass) LO=$MID ;;
      *) HI=$MID ;;
    esac
  done
  LASTPASS=$LO
fi
say "ladder done: largest passing N = ${LASTPASS:-none} (first failure ${FIRSTFAIL:-none})${STOP:+; stopped by $STOP}; used $(used) s of $CAP s"
