#!/bin/bash
# Hand finished rooms to the Ascend server (2026-12-02): pack the listed rooms and serve the packs read-only over
# HTTP, because GPU-A and NPU-A share no ssh key and the Ascend server reaches this machine only on its known port.
#   scene_share.sh tar SCENE [SCENE ...]     a room is packed only with its _done marker (a half-written room has none)
#   scene_share.sh start PORT [BIND]        python http.server on the pack directory; pid in the pid file
#   scene_share.sh packloop | packstop     pack every newly finished room every five minutes (for the re-render farm)
#   scene_share.sh status | stop
#
# Second form (2026-12-03; a new name, because the first form's loop was running): rooms the farm on NPU-A has verified
# are removed from this disk by ops/scene_release_gc.sh while their _done markers stay; the pack loop leaves such a
# room alone instead of trying to pack it every five minutes. Commands, pid files and ports are those of the first form.
S=/data/halo_scene_assets/scenes/single; D=/data/halo/diag/scene_share; PID=$D/http.pid
mkdir -p $D; rc=0
case "$1" in
  tar) shift
    gone=0
    for s in "$@"; do
      [ -s $S/_done/$s.json ] || { echo "no done marker: $s"; rc=1; continue; }
      [ -d $S/$s ] || { gone=$((gone + 1)); continue; }     # released by ops/scene_release_gc.sh: nothing to pack
      if [ -s $D/$s.tar ] && [ $D/$s.tar -nt $S/_done/$s.json ]; then echo "packed already: $s"; continue; fi
      if tar -cf $D/$s.tar.part -C $S $s && mv $D/$s.tar.part $D/$s.tar; then echo "packed $s $(du -h $D/$s.tar | cut -f1)"; else echo "pack failed: $s"; rc=1; fi
    done; [ "$gone" -gt 0 ] && echo "released rooms not on this disk any more: $gone"; exit $rc ;;
  start) setsid nohup python3 -m http.server "$2" --bind "${3:-0.0.0.0}" --directory $D > $D/http.log 2>&1 < /dev/null &
    echo $! > $PID; sleep 1; echo "serving $D on port $2, pid $(cat $PID)" ;;
  status) if [ -e $PID ] && kill -0 $(cat $PID) 2>/dev/null; then echo "serving, pid $(cat $PID), $(ls $D/*.tar 2>/dev/null | wc -l) packs"; else echo "not serving"; fi ;;
  stop) [ -e $PID ] && kill $(cat $PID) 2>/dev/null; rm -f $PID; echo "stopped" ;;
  packloop)   # pack every room that gets its marker, every five minutes, until packstop
    if [ -s $D/pack.pid ] && kill -0 $(cat $D/pack.pid) 2>/dev/null; then echo "pack loop already running pid $(cat $D/pack.pid)"; exit 0; fi
    setsid nohup bash "$0" _packloop > $D/packloop.log 2>&1 < /dev/null &
    echo $! > $D/pack.pid; sleep 1; echo "pack loop started pid $(cat $D/pack.pid)" ;;
  _packloop)
    while true; do
      L=$(ls $S/_done 2>/dev/null | sed 's/\.json$//')
      [ -n "$L" ] && bash "$0" tar $L
      sleep 300
    done ;;
  packstop) [ -e $D/pack.pid ] && kill $(cat $D/pack.pid) 2>/dev/null; rm -f $D/pack.pid; echo "pack loop stopped" ;;
  *) echo "usage: scene_share.sh tar SCENE... | start PORT [BIND] | status | stop | packloop | packstop"; exit 2 ;;
esac; exit $rc
