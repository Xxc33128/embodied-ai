#!/bin/bash
# Free GPU-A of the rooms the farm on NPU-A has pulled and verified (2026-12-03; the release rule the user approved that day).
#   scene_release_gc.sh URL start        every five minutes until scene_release_gc.sh URL stop (pid in scene_share/release_gc.pid)
#   scene_release_gc.sh URL once         one pass
# URL is the list NPU-A serves (ops/vla2_room_release.py list and serve): a room gets onto it only after the farm pulled
# it and every file of it was verified against this host's copy (ops/vla2_room_verify.py). For every room on the list
# that is still a finished room here, the room directory and its pack are removed; the _done markers stay (the official
# shard script needs them to skip finished rooms). Names must look like a room's. Every removal is a line in the log.
# Start detached:  setsid nohup bash /data/halo/ops/scene_release_gc.sh http://.../GPU-A.txt start > /data/halo/diag/scene_release_gc.log 2>&1 < /dev/null &
S=/data/halo_scene_assets/scenes/single; D=/data/halo/diag/scene_share; L=/data/halo/diag/scene_release_gc.log; P=$D/release_gc.pid; STOP=$D/release_gc.stop
URL=$1; [ -n "$URL" ] || { echo "usage: scene_release_gc.sh URL start|stop|once"; exit 2; }
say() { echo "$(date '+%m-%d %H:%M:%S') $*"; }      # the loop's stdout is the log; the other commands tee their line into it
free_gb() { df --output=avail -B1G /data | tail -n 1 | tr -d ' '; }
pass() {
    LIST=$(curl -s -f -m 30 "$URL" 2>/dev/null) || { say "no list from the server"; return; }     # an empty list is a valid answer
    n=0
    while read -r room; do
        echo "$room" | grep -q -E "^scene_[0-9]{6}$" || continue
        if [ -d "$S/$room" ] && [ -e "$S/_done/$room.json" ]; then
            rm -rf -- "$S/$room" && n=$((n + 1)) && say "removed $S/$room ($(free_gb) GB free on /data)"
        fi
        [ -s "$D/$room.tar" ] && rm -f -- "$D/$room.tar" && say "removed pack $D/$room.tar ($(free_gb) GB free on /data)"
    done <<< "$LIST"
    say "pass done, $n room directories removed"
}
case "${2:-once}" in
  start)
    if [ -s "$P" ] && kill -0 "$(cat "$P")" 2>/dev/null; then say "release already running pid $(cat "$P")"; exit 0; fi
    rm -f "$STOP"; setsid nohup bash "$0" "$URL" _loop >> "$L" 2>&1 < /dev/null &
    echo $! > "$P"; sleep 1; say "release started pid $(cat "$P")" | tee -a "$L" ;;
  _loop) while [ ! -e "$STOP" ]; do pass; sleep 300; done; say "stop file seen, exiting" ;;
  stop) touch "$STOP"; [ -s "$P" ] && kill "$(cat "$P")" 2>/dev/null; rm -f "$P"; say "release stopped" | tee -a "$L" ;;
  once) pass ;;
  status) if [ -s "$P" ] && kill -0 "$(cat "$P")" 2>/dev/null; then say "release running pid $(cat "$P")"; else say "release not running"; fi ;;
  *) echo "usage: scene_release_gc.sh URL start|stop|status|once"; exit 2 ;;
esac
