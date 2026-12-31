#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# Host side of NPU-A (2026-12-09): start the extension run of the re-render farm (ops/vla2_farm_ext.py), its release loop
# (ops/vla2_release_loop2.sh) and the read-only server of its release list; a second call reports the state and starts
# nothing that runs already.   vla2_farm_ext_start_host.sh RUN_DIR [PREV_RUN=farm5k] [MAXPROC=40] [PORT=18791]
# The addresses of the T4 hosts are read from the environment of the earlier run's farm loop (never printed); the list
# server binds the address the earlier run's list server has. The earlier run's loop, release loop and list server are
# left alone: stop them with their own scripts once GPU-A's housekeeping fetches the new list.
# Call it as a script file (not through ssh's standard input): it starts processes detached.
set -u
R=${1:?run directory}; P=${2:-/data/halo/diag/vla2/farm5k}; MAXPROC=${3:-40}; PORT=${4:-18791}
O=/data/halo/ops
cd $O || exit 1
[ -s $R/plan.json ] || { echo "no plan.json in $R (vla2_farm_ext.py newrun first)"; exit 1; }
[ -f $R/RELEASE-APPROVED ] || { echo "no RELEASE-APPROVED in $R"; exit 1; }
if [ -s $R/farm.pid ] && kill -0 "$(cat $R/farm.pid)" 2>/dev/null; then
  echo "extension farm loop runs already, pid $(cat $R/farm.pid)"
else
  P5=$(cat $P/farm.pid 2>/dev/null) || { echo "no farm.pid of $P"; exit 1; }
  HTTP=$(tr '\0' '\n' < /proc/$P5/environ | sed -n 's/^SCENE_HTTP=//p')
  H2=$(tr '\0' '\n' < /proc/$P5/environ | sed -n 's/^SCENE_HOST=//p')
  [ -n "$HTTP" ] && [ -n "$H2" ] || { echo "no SCENE_HTTP / SCENE_HOST in the environment of $P's farm loop"; exit 1; }
  rm -f $R/FARM-STOP
  VLA2_RUN=$R SCENE_HTTP="$HTTP" SCENE_HOST="$H2" exec setsid nohup python3 $O/vla2_farm_ext.py loop $R $MAXPROC 180 > $R/loop.log 2>&1 < /dev/null &
  sleep 3
  echo "extension farm loop started $(date +%H:%M:%S): pid $(cat $R/farm.pid 2>/dev/null), max $MAXPROC render processes; packs listed on ${GPU_A}: $(curl -s -m 15 "$HTTP" < /dev/null | grep -o -E 'scene_[0-9]+\.tar' | wc -l); done markers on the second host: $(ssh -o BatchMode=yes -o ConnectTimeout=15 "$H2" 'ls /data/halo_scene_assets/scenes/single/_done | wc -l' < /dev/null)"
fi
VLA2_RUN=$R bash $O/vla2_release_loop2.sh start
SP=$(cat $P/release/http.pid 2>/dev/null) || SP=""
ADDR=$(tr '\0' '\n' < /proc/${SP:-0}/cmdline 2>/dev/null | awk '$0 == "--bind" {getline; print}')
if ss -ltn | grep -q ":$PORT "; then
  echo "port $PORT is taken already: the list server was not started"
else
  [ -n "$ADDR" ] || { echo "no bind address found in the earlier run's list server"; exit 1; }
  VLA2_RUN=$R python3 $O/vla2_room_release2.py $R serve $PORT "$ADDR"
fi
sleep 40
echo "--- loop.log"; tail -n 12 $R/loop.log | cut -c1-220
echo "--- state: farm pid $(cat $R/farm.pid 2>/dev/null) alive $( kill -0 "$(cat $R/farm.pid 2>/dev/null)" 2>/dev/null && echo yes || echo no ); $(VLA2_RUN=$R bash $O/vla2_release_loop2.sh status 2>&1 | head -1); port $PORT listeners $(ss -ltn | grep -c ":$PORT "); room directories taken up: $(ls $R/scene_*/state.json 2>/dev/null | wc -l); render processes in the container: $(timeout 20 docker exec halo-npu ps -eo args < /dev/null 2>/dev/null | grep -c '[r]ender_episodes.py')"
