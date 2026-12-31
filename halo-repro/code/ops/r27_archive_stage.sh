#!/bin/bash
# R27, on GPU-A (2026-12-21): the sending side of the move of the paused line's old runs to the Ascend server.
#   r27_archive_stage.sh manifest   what moves, and its sha256 manifest (reads about 47 GB: start it detached)
#   r27_archive_stage.sh serve      a read-only HTTP directory with only that, on the room network, port 18790
#   r27_archive_stage.sh status | stop
# What moves (the user asked on 2026-12-21 for the whole paused line to go to the Ascend server): every experiment
# directory of the line under the tracker's log folder except the newest segment (2026-12-09_09-24-55_r27_main_s42,
# the resume point the paused driver names in driver_state.json), and the checkpoints published for the second host
# ($R27/share/ckpt and the dry run's r27_dry/share/ckpt; the directories stay: the driver links the resume checkpoint
# into the first). What stays: the control files, the csv and npz the training reads, eval, video, tmp, the earlier
# packages' experiments. The manifest is sha256sum's form, a digest and the absolute path. The served directory holds
# symlinks to exactly the paths of the list and a copy of the manifest, is bound to GPU-A's own address on the room
# network (read from $R27/master_addr) and goes down with "stop". Nothing is deleted here: GPU-A is cleared by
# ops/r27_archive_clear.py, after the Ascend server has every file with the manifest's digest.
set -u
. /data/halo/ops/r27_t4_env.sh
L=$TRK/logs/rsl_rl/motion_tracking_scene_prerl
W=/data/halo/diag/r27_move_20261221; M=$W/manifest.tsv; LIST=$W/move_list.txt; PID=$W/http.pid; PORT=${R27_MOVE_PORT:-18790}
KEEP=2026-12-09_09-24-55_r27_main_s42
items() {   # the top-level paths that move
  local d
  for d in "$L"/*/; do
    d=${d%/}
    case "${d##*/}" in *r27*|2026-12-01_11-02-46_ddp_smoke) [ "${d##*/}" = "$KEEP" ] || echo "$d";; esac
  done
  echo "$R27/share/ckpt"
  echo /data/halo/diag/r27_dry/share/ckpt
}
say() { echo "$(date '+%F %T') $*" | tee -a "$W/stage.log"; }
mkdir -p "$W"
case "${1:-}" in
  manifest)
    items > "$LIST"
    say "manifest start: $(wc -l < "$LIST") top-level items, kept here: $KEEP"
    while read -r it; do [ -d "$it" ] && find "$it" -type f -print0 || say "missing, skipped: $it"; done < "$LIST" \
      | xargs -0 -r -P 8 -n 8 sha256sum > "$M.part"       # eight lines a write, below PIPE_BUF: the writers cannot interleave
    LC_ALL=C sort -k2 "$M.part" > "$M" && rm -f "$M.part"
    say "manifest end: $(wc -l < "$M") files, $(awk '{print $2}' "$M" | tr '\n' '\0' | xargs -0 stat -c %s | awk '{s += $1} END {printf "%.2f GB", s / 1e9}')"
    echo "$(date '+%F %T') sha256 of the manifest: $(sha256sum "$M" | cut -c1-16)" >> "$W/stage.log" ;;
  serve)
    [ -s "$M" ] || { echo "no manifest yet: run manifest first"; exit 2; }
    if [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "serves already, pid $(cat "$PID")"; exit 0; fi
    rm -rf "$W/www"; mkdir -p "$W/www/data/halo/halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl" "$W/www/data/halo/diag/r27/share" "$W/www/data/halo/diag/r27_dry/share"
    while read -r it; do ln -s "$it" "$W/www$it"; done < "$LIST"
    cp "$M" "$W/www/manifest.tsv"
    A=$(tr -d ' \n' < "$R27/master_addr")
    echo "$A" | grep -q -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' || { echo "master_addr does not hold an address"; exit 2; }
    if ss -ltnH | awk '{print $4}' | grep -q -E ":$PORT\$"; then echo "port $PORT is in use"; exit 2; fi
    cd "$W/www"                  # its own line: with "cd … && … &" the & takes the whole list and the pid file names the subshell
    setsid nohup python3 -m http.server "$PORT" --bind "$A" > "$W/http.log" 2>&1 < /dev/null &
    echo $! > "$PID"
    cd /
    sleep 1
    say "serving $(wc -l < "$M") files on port $PORT to the room network, pid $(cat "$PID")" ;;
  status)
    if [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "serves, pid $(cat "$PID"), port $PORT"; else echo "not serving"; fi
    echo "list: $(wc -l < "$LIST" 2>/dev/null) top-level items; manifest: $(wc -l < "$M" 2>/dev/null) files; requests so far: $(grep -c '"GET' "$W/http.log" 2>/dev/null)" ;;
  stop)
    if [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then kill "$(cat "$PID")" && say "server stopped"; fi
    rm -f "$PID"; echo "stopped" ;;
  *) echo "usage: r27_archive_stage.sh manifest | serve | status | stop"; exit 2 ;;
esac
