#!/bin/bash
# Room line, on a T4 host (2026-12-21): keep the data disk from filling up with what scene generation leaves behind.
#   room_tmp_cleanup.sh start [MIN_FREE_GB=20]   the loop, detached: one pass every 10 minutes (pid file, STOP file)
#   room_tmp_cleanup.sh stop | status
#   room_tmp_cleanup.sh once [force] [dry]       one pass now; "force" ignores the free-space threshold
# The user allowed this on 2026-12-21. A pass acts only while free space on /data is below MIN_FREE_GB (decimal GB),
# and deletes nothing but:
#   1. Blender temporary directories (<T>/blender_*): nothing written under them for two hours and no process holding
#      anything under them (a bake that was killed or timed out leaves its directory behind);
#   2. work/gen of a shard whose newest log ended with failed rooms: no run_stage or run_shard process of that shard,
#      nothing holding anything under the shard, nothing written for two hours, more than 0.2 GB there (a scene whose
#      generation failed leaves 1.2-1.5 GB; run_shard.sh removes the files of every scene it finishes).
# Nothing under a running shard is touched, whatever its age, and nothing is moved: the two kinds of path are fixed
# and remove() refuses any other. Every decision of a pass that acts goes to LOG. The generation pool starts no
# scene below 15 GB free (GEN_DISK_FLOOR_GB of the queue runner); while it waits, its log says "[gw] hold: ... free disk".
# A test on a fake tree: ROOM_TMP_CLEANUP_TEST_ROOT=<dir> puts T, O, D and the files of this script under that directory.
set -u
if [ -n "${ROOM_TMP_CLEANUP_TEST_ROOT:-}" ]; then
  R=$ROOM_TMP_CLEANUP_TEST_ROOT; T=$R/scene_gen_tmp; O=$R/scene_gen_single; D=$R/diag
else
  T=/data/halo/diag/scene_gen_tmp; O=/data/halo/halo-repo/datagen/outputs/scene_gen_single; D=/data/halo/diag
fi
PID=$D/room_tmp_cleanup.pid; STOP=$D/room_tmp_cleanup.STOP; LOG=$D/room_tmp_cleanup.log; OUT=$D/room_tmp_cleanup.out
IDLE_MIN=${ROOM_TMP_CLEANUP_IDLE_MIN:-120}; BIG=${ROOM_TMP_CLEANUP_BIG:-200000000}; EVERY=${ROOM_TMP_CLEANUP_EVERY:-600}
MIN=20; FORCE=""; DRY=""; LOUD=""
[ -d "$T" ] || { echo "no scene_gen_tmp at $T: not a host of the room line"; exit 2; }
[ "$(id -u)" = 0 ] || { echo "run it as root: it has to read the open files of every process"; exit 2; }

free_b() { df -B1 --output=avail /data 2>/dev/null | tail -n 1 | tr -dc '0-9'; }
gb() { awk -v s="$1" 'BEGIN {printf "%.2f", s / 1e9}'; }
stamp() { date '+%F %T'; }
note() {   # to the log, except in a dry run; to the terminal when asked for
  [ -n "$DRY" ] || echo "$(stamp) $*" >> "$LOG"
  [ -n "$LOUD" ] && echo "   $*"
  return 0
}
fresh() { find "$1" -mmin -"$IDLE_MIN" -print -quit 2>/dev/null; }      # something written in the idle time
held() {   # a process holds something under $1 open, or stands in it. find reads the links one by one (no long
  find /proc/[0-9]*/fd /proc/[0-9]*/cwd -maxdepth 1 \( -lname "$1" -o -lname "$1/*" \) -print -quit \
       2>/dev/null | head -n 1     # argument list); the script runs as root, so it can read them all. No -mindepth:
  return 0                        # a cwd link is the starting point itself
}
pipeline() {   # pids of the run_stage/run_shard processes of shard $1, by SHARD_IDX in their environment
  local p
  for p in $(pgrep -f 'run_stage\.sh|run_shard\.sh'); do
    grep -q -z "SHARD_IDX=$1\$" "/proc/$p/environ" 2>/dev/null && echo "$p"
  done
  return 0
}
remove() {   # path, bytes, why: deletes only the two kinds of path this script is about
  case "$1" in "$T"/blender_*|"$O"/shard_*/work/gen) ;; *) note "REFUSED, not a path of this script: $1"; return 1;; esac
  if [ -n "$DRY" ]; then echo "   would delete $(gb "$2") GB $1 ($3)"; return 0; fi
  if rm -rf --one-file-system -- "$1"; then note "deleted $(gb "$2") GB $1 ($3)"; return 0; fi
  note "FAILED to delete $1"; return 1
}
pass() {   # one pass; returns at once when there is room and force was not asked for
  local f d w sz k ku L n=0 sum=0
  f=$(free_b)
  if [ "${f:-0}" -ge $((MIN * 1000000000)) ] && [ -z "$FORCE" ]; then return 0; fi     # f is in bytes, MIN in GB
  note "pass${DRY:+ (dry)}${FORCE:+ (forced)}: free $(gb "$f") GB, floor ${MIN} GB"
  for d in "$T"/blender_*; do
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    [ "$(readlink -f "$d")" = "$d" ] || { note "left alone (not where it looks): $d"; continue; }
    [ -z "$(fresh "$d")" ] || continue
    [ -z "$(held "$d")" ] || { note "left alone (in use): $d"; continue; }
    sz=$(du -s -B1 "$d" | cut -f1)
    if remove "$d" "$sz" "Blender temporary directory, last write $(stat -c %y "$d" | cut -c1-16)"; then n=$((n + 1)); sum=$((sum + sz)); fi
  done
  for w in "$O"/shard_*/work/gen; do
    [ -d "$w" ] && [ ! -L "$w" ] || continue
    sz=$(du -s -B1 "$w" | cut -f1); [ "${sz:-0}" -gt "$BIG" ] || continue
    k=${w#"$O"/shard_}; k=${k%%/*}; ku=$((10#$k))
    L=$(ls -t "$D"/scene_gen_shard"$ku"_*.log 2>/dev/null | head -n 1)
    if [ -z "$L" ] || ! grep -q -E "complete: ok=[0-9]+ failed=[1-9]" "$L"; then note "left alone (its last run did not end with failed rooms): shard $k"; continue; fi
    if [ -n "$(pipeline "$ku")$(pipeline "$k")" ]; then note "left alone (running): shard $k"; continue; fi
    if [ -n "$(held "$O/shard_$k")" ]; then note "left alone (in use): shard $k"; continue; fi
    if [ -n "$(fresh "$w")" ]; then note "left alone (written in the idle time): $w"; continue; fi
    if remove "$w" "$sz" "work directory of ended shard $k, whose last run ended with failed rooms"; then n=$((n + 1)); sum=$((sum + sz)); fi
  done
  note "pass${DRY:+ (dry)} end: $n item(s), $(gb "$sum") GB; free $(gb "$(free_b)") GB"
}
usage() { echo "usage: room_tmp_cleanup.sh start [MIN_FREE_GB=20] | stop | status | once [force] [dry]"; exit 2; }
floor_ok() { case "$1" in ''|*[!0-9]*) return 1;; esac; [ "$1" -ge 1 ] && [ "$1" -le 100000 ]; }

case "${1:-}" in
  start) [ $# -le 2 ] || usage; [ -z "${2:-}" ] || MIN=$2
    floor_ok "$MIN" || usage
    if [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "runs already, pid $(cat "$PID")"; exit 0; fi
    rm -f "$STOP"
    setsid nohup bash "$0" _loop "$MIN" >> "$OUT" 2>&1 < /dev/null &
    sleep 2
    echo "started on $(hostname -s), pid $(cat "$PID" 2>/dev/null), floor ${MIN} GB, a pass every ${EVERY} s; stop with: bash $0 stop" ;;
  _loop) MIN=${2:-20}; echo $$ > "$PID"
    note "loop start on $(hostname -s): pid $$, floor ${MIN} GB, idle ${IDLE_MIN} min, a pass every ${EVERY} s"
    while [ ! -e "$STOP" ]; do pass; sleep "$EVERY" & wait $!; done
    note "loop end (STOP file)"; rm -f "$PID" ;;
  stop) touch "$STOP"
    if [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then kill "$(cat "$PID")" && note "loop stopped by the stop command"; fi
    rm -f "$PID"; echo "stopped" ;;
  status) if [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "runs on $(hostname -s), pid $(cat "$PID")"; else echo "not running"; fi
    echo "free $(gb "$(free_b)") GB; last lines of the log:"; tail -n 3 "$LOG" 2>/dev/null | cut -c1-220 ;;
  once) shift; for a in "$@"; do case "$a" in force) FORCE=1;; dry) DRY=1;; *) floor_ok "$a" || usage; MIN=$a;; esac; done
    LOUD=1; pass ;;
  *) usage ;;
esac
