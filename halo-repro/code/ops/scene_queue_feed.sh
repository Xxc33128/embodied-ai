#!/bin/bash
# Feeds scene_gen shard numbers into the queue files of the slot runners (ops/scene_shard_queue3.sh, _queue4.sh), so that
# the rooms of the official list keep coming without a hand appending lines (2026-12-09; user: rooms until told to stop).
#   scene_queue_feed.sh QUEUE_FILE:FIRST:STEP [QUEUE_FILE:FIRST:STEP ...] LAST
#   GPU-A:  scene_queue_feed.sh /data/halo/diag/scene_queue_A3.txt:28:4 /data/halo/diag/scene_queue_B4.txt:30:4 299
#   GPU-B:  scene_queue_feed.sh /data/halo/diag/scene_queue_A3.txt:29:4 /data/halo/diag/scene_queue_B3.txt:31:4 299
# Every PERIOD seconds (600) and for each slot: while its queue file holds fewer than AHEAD lines (2), the next number
# of the slot's own sequence FIRST, FIRST + STEP, ... is appended; QUEUE_FILE.hi holds the highest number queued so far
# (made from the queue file at the first round). Nothing is appended past LAST. The four slots of the two hosts start at
# 28, 29, 30, 31 with step 4, so together they take every shard of the list once, in its order.
# It never removes a line and stops for good when /data/halo/diag/scene_queue_feed.STOP exists (the runners then run
# their queues empty). A line is counted as appended only when it is read back from the file a moment later: the runner
# rewrites the file when it takes its first line, and a line written in that instant could be lost.
# One feeder per host (a lock file refuses a second). Start detached, as a script file:
#   setsid nohup bash /data/halo/ops/scene_queue_feed.sh <arguments as above> > /data/halo/diag/scene_queue_feed.log 2>&1 < /dev/null &
set -u
PERIOD=${PERIOD:-600}; AHEAD=${AHEAD:-2}; FD=${FEED_DIR:-/data/halo/diag}     # FEED_DIR: where the lock, pid and stop files live
STOP=$FD/scene_queue_feed.STOP
exec 9> $FD/scene_queue_feed.lock
flock -n 9 || { echo "a feeder runs on this host already (lock held); nothing started"; exit 3; }
[ $# -ge 2 ] || { echo "usage: scene_queue_feed.sh QUEUE_FILE:FIRST:STEP [...] LAST"; exit 2; }
LAST=${!#}; n=$#; args=("${@:1:$((n - 1))}")
say() { echo "$(date '+%m-%d %H:%M:%S') $$ $*"; }
say "feeder started: ${args[*]} last $LAST ahead $AHEAD period $PERIOD"
echo $$ > $FD/scene_queue_feed.pid
while [ ! -e "$STOP" ]; do
  for a in "${args[@]}"; do
    IFS=: read -r Q F S <<< "$a"
    [ -n "$Q" ] && [ -n "$F" ] && [ -n "$S" ] || { say "bad argument $a"; exit 2; }
    if [ -s "$Q.hi" ]; then
      HI=$(tail -n 1 "$Q.hi")
    else                                   # first round: the highest number of the slot's sequence still in the queue file
      HI=$F
      for k in $(cat "$Q" 2>/dev/null); do
        case "$k" in ''|*[!0-9]*) continue;; esac
        if [ "$k" -le "$LAST" ] && [ $(( (k - F) % S )) -eq 0 ] && [ "$k" -gt "$HI" ]; then HI=$k; fi
      done
      echo "$HI" > "$Q.hi"
    fi
    while :; do
      [ -e "$STOP" ] && break
      L=$(grep -c . "$Q" 2>/dev/null || true); L=${L:-0}
      [ "$L" -lt "$AHEAD" ] || break
      [ $(( HI + S )) -le "$LAST" ] || { say "$Q: reached $LAST; nothing more for this slot"; break; }
      HI=$(( HI + S )); ok=0
      for try in 1 2 3; do
        echo "$HI" >> "$Q"; sleep 2
        grep -qx "$HI" "$Q" 2>/dev/null && { ok=1; break; }
        say "$Q: line $HI not read back (try $try); the runner may have rewritten the file"
      done
      echo "$HI" > "$Q.hi"
      say "$Q: queued shard $HI (lines in the file: $(grep -c . "$Q" 2>/dev/null || true)) read-back $([ $ok = 1 ] && echo ok || echo MISSING)"
      [ $ok = 1 ] || break
    done
  done
  sleep "$PERIOD"
done
say "stop file present: feeder ends; the runners run their queues empty"
