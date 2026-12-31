#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Mac side: start the render farm of the re-render on NPU-A, detached (2026-12-02).   vla2_farm_start.sh [RUN_DIR] [MAXPROC=64]
# Only after the user has approved the test renders. The farm pulls each finished room from the T4 hosts (GPU-A over
# the pack server's HTTP, GPU-B over ssh with NPU-A's own key), renders the room's clips in shards of one process
# each inside the halo-npu container, checks every clip, replaces the failed ones, and merges the counted clips.
# Addresses are read into shell variables here and on NPU-A and never printed. Stop: touch RUN_DIR/FARM-STOP.
O=$(cd "$(dirname "$0")" && pwd)
W=$HALO_WORKSPACE
RUN=${1:-/data/halo/diag/vla2/farm5k}; MAXPROC=${2:-64}
IP=$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'hostname -I | cut -d" " -f1')
G2=$GPU_B_ADDR
[ -n "$IP" ] && [ -n "$G2" ] || { echo "address not found" >&2; exit 2; }
ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" "test -s $RUN/plan.json || { echo 'no plan.json in $RUN'; exit 1; }; test -e $RUN/farm.pid && kill -0 \$(cat $RUN/farm.pid) 2>/dev/null && { echo 'farm loop already running, pid '\$(cat $RUN/farm.pid); exit 1; }; rm -f $RUN/FARM-STOP; mkdir -p $RUN; echo ready on ${GPU_A}: \$(curl -s -m 15 http://$IP:18765/ | grep -o -E 'scene_[0-9]+\.tar' | wc -l) packed rooms, ${GPU_B} reachable: \$(ssh -o BatchMode=yes -o ConnectTimeout=15 root@$G2 'ls /data/halo_scene_assets/scenes/single/_done | wc -l') done markers; ( cd /data/halo/ops && SCENE_HTTP=http://$IP:18765/ SCENE_HOST=root@$G2 exec setsid nohup python3 /data/halo/ops/vla2_farm.py loop $RUN $MAXPROC 180 ) > $RUN/loop.log 2>&1 < /dev/null & sleep 8; echo \"farm loop pid \$(cat $RUN/farm.pid 2>/dev/null) at \$(date +%H:%M:%S), max $MAXPROC render processes\"; head -n 3 $RUN/loop.log"
