#!/bin/bash
# R27, on GPU-A: free data-disk space by deleting old periodic checkpoints when the disk runs low.
#   r27_cleanup.sh [MIN_FREE_GB=18] [TARGET_GB=26] [dry]        detached: setsid -f bash /data/halo/ops/r27_cleanup.sh
# The user allowed this on 2026-12-08 ("可以在磁盘空间不够的时候去清理之前的 checkpoint"). Deletions happen only
# while free space is below MIN_FREE_GB and stop at TARGET_GB. Deleted, oldest first: the periodic (100-iteration)
# checkpoints of the FIRST training line, iteration <= BEFORE (5300, where the line was resumed). Never deleted:
# every replay-boundary checkpoint (199, 699, 1199, ...: the acceptance candidates), the two newest checkpoints (the
# resume points), and the iterations in KEEP (the best evaluated ones, the checkpoint right after the best, and the
# resume start). The periodic
# checkpoints of the resumed line (iteration > BEFORE) are not touched: none has been evaluated yet. A checkpoint
# is also left alone while it is less than an hour old. Every deletion goes to /data/halo/diag/r27/cleanup.log.
# Only GPU-A is handled (the checkpoint's copy in share/ckpt goes with it); GPU-B keeps what it fetched.
. /data/halo/ops/r27_t4_env.sh
MIN=${1:-18}; TARGET=${2:-26}; DRY=${3:-}
RUN=${RUN:-r27_main_s42}; BEFORE=${BEFORE:-5300}; KEEP=${KEEP:-"4600 4700 4800 5000 5300"}
LOGS=$TRK/logs/rsl_rl/motion_tracking_scene_prerl; K=$R27/share/ckpt; LOG=$R27/cleanup.log
free_gb() { df -BG --output=avail /data | tail -1 | tr -dc '0-9'; }
iter_of() { local i=${1##*model_}; echo "${i%.pt}"; }
victims() {                      # "<iteration> <path>" of the deletable checkpoints, oldest first
  local f it newest=""
  mapfile -t ALL < <(ls "$LOGS"/*_"$RUN"/model_*.pt 2>/dev/null | sort -V)
  [ ${#ALL[@]} -ge 2 ] && newest=" $(iter_of "${ALL[-1]}") $(iter_of "${ALL[-2]}") "
  for f in "${ALL[@]}"; do
    it=$(iter_of "$f")
    [ "$it" -le "$BEFORE" ] || continue
    { [ $((it + 1)) -eq 200 ] || [ $(((it + 1 - 200) % 500)) -eq 0 ]; } && continue          # replay boundary
    case "$newest" in *" $it "*) continue;; esac                                        # resume points
    case " $KEEP " in *" $it "*) continue;; esac                                        # best evaluated
    [ -z "$(find "$f" -mmin -60 2>/dev/null)" ] || continue                             # still being written?
    echo "$it $f"
  done
}
echo $$ > "$R27/cleanup.pid"
echo "$(date '+%F %T') cleanup watch start pid=$$ min=${MIN}G target=${TARGET}G before=$BEFORE keep=[$KEEP] free=$(free_gb)G" >> "$LOG"
if [ -n "$DRY" ]; then
  echo "free $(free_gb)G; deletable checkpoints (oldest first):"; victims | while read -r it f; do echo "  model_$it.pt $(du -h "$f" | cut -f1) $(dirname "$f" | xargs basename | cut -c1-16)"; done
  rm -f "$R27/cleanup.pid"
  exit 0
fi
GONE=0
while :; do
  F=$(free_gb)
  if [ "$F" -lt "$MIN" ]; then
    mapfile -t V < <(victims)
    echo "$(date '+%F %T') free ${F}G < ${MIN}G: ${#V[@]} deletable checkpoints" >> "$LOG"
    for line in "${V[@]}"; do
      F=$(free_gb); [ "$F" -ge "$TARGET" ] && break
      set -- $line; SZ=$(du -h "$2" | cut -f1); rm -f "$2" "$K/$(basename "$2")" && GONE=$((GONE + 1)) \
        && echo "$(date '+%F %T') deleted model_$1.pt ($SZ): free $(free_gb)G" >> "$LOG"
    done
    F=$(free_gb)
    [ "$F" -lt "$MIN" ] && echo "$(date '+%F %T') still ${F}G with nothing deletable left: the resumed line's checkpoints are not touched, this needs a decision" >> "$LOG"
  fi
  if ! pgrep -f "r27_driver.s[h]" > /dev/null; then                       # training over: nothing left to watch for
    echo "$(date '+%F %T') no driver: cleanup watch exit ($GONE deleted)" >> "$LOG"; exit 0
  fi
  sleep 600
done
