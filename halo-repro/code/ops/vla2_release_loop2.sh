#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# The release rule on NPU-A (2026-12-03; the user's approval of the day stands in RUN_DIR/RELEASE-APPROVED): every ten
# minutes verify the rooms the farm pulled (ops/vla2_room_verify.py; a room once a day at most), remove on the second
# T4 host the rooms whose NPU-A copy is verified (ops/vla2_room_release.py GPU-B), and write the list that GPU-A
# fetches (ops/vla2_room_release.py list; ops/scene_release_gc.sh there). Nothing else is removed anywhere; the _done
# markers stay. Log RUN_DIR/release/loop.log, removals in RUN_DIR/release/log/release.log.
#   vla2_release_loop.sh start|stop|status        (second form vla2_release_loop2.sh, 2026-12-09: the run directory is
#                                              VLA2_RUN in the environment, farm5k by default)
R=${VLA2_RUN:-/data/halo/diag/vla2/farm5k}; L=$R/release/loop.log; P=$R/release/loop.pid
case "${1:-start}" in
  start)
    [ -f $R/RELEASE-APPROVED ] || { echo "RELEASE-REFUSED: no RELEASE-APPROVED in $R"; exit 1; }
    if [ -s $P ] && kill -0 "$(cat $P)" 2>/dev/null; then echo "release loop already running pid $(cat $P)"; exit 0; fi
    rm -f $R/RELEASE-STOP; mkdir -p $R/release
    setsid nohup bash "$0" _loop >> $L 2>&1 < /dev/null &
    echo $! > $P; sleep 1; echo "release loop started pid $(cat $P)" ;;
  _loop)
    while [ ! -e $R/RELEASE-STOP ]; do
      echo "$(date -Iseconds) pass start" >> $L
      VLA2_RUN=$R python3 /data/halo/ops/vla2_room_release2.py $R verify >> $L 2>&1
      VLA2_RUN=$R python3 /data/halo/ops/vla2_room_release2.py $R "${GPU_B}" >> $L 2>&1
      VLA2_RUN=$R python3 /data/halo/ops/vla2_room_release2.py $R list >> $L 2>&1
      echo "$(date -Iseconds) pass end" >> $L
      sleep 600
    done
    echo "$(date -Iseconds) stop file seen, release loop ends" >> $L ;;
  stop) touch $R/RELEASE-STOP; rm -f $P; echo "stop file set: the loop ends after its pass" ;;
  status)
    if [ -s $P ] && kill -0 "$(cat $P)" 2>/dev/null; then echo "release loop running pid $(cat $P); $(grep -c 'removed' $R/release/log/release.log 2>/dev/null) removals logged"; else echo "release loop not running"; fi ;;
  *) echo "usage: vla2_release_loop.sh start|stop|status"; exit 2 ;;
esac
