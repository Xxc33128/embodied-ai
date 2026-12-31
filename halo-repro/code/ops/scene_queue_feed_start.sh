#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Mac side: put ops/scene_queue_feed.sh on both T4 hosts and start it there, detached (2026-12-09). A second call deploys
# the script again and reports each host's feeder; a feeder that runs already is left alone (and its lock file keeps a
# second one from starting).   bash ops/scene_queue_feed_start.sh [LAST=299]
# The second host is reached through NPU-A; its address is read from the workspace AGENTS.md and not printed.
# The start on a host is a script passed on standard input (bash -s with the slot arguments), not a list of commands in
# quotes: the launch is backgrounded on its own, and for the second host a quoted list would run partly on NPU-A.
set -u
W=$(cd "$(dirname "$0")/../.." && pwd)
O="$W/halo-repo/ops"; LAST=${1:-299}; D=/data/halo/diag
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
SSH="ssh -o ConnectTimeout=25 -o BatchMode=yes"
IP2=$GPU_B_ADDR
[ -n "$IP2" ] || { echo "GPU_B_ADDR is not set in hosts.env"; exit 2; }
read -r -d '' HOSTSCRIPT <<'HOSTSCRIPT'
# the script of one host (queue files of its two slots, then LAST): the feeder is started only when it does not run
set -u
D=/data/halo/diag
F=$D/scene_queue_feed.pid
if [ -s $F ] && kill -0 "$(cat $F)" 2>/dev/null; then echo "host $(hostname -s): feeder runs already, pid $(cat $F)"
else
  cd $D || exit 1
  setsid nohup bash /data/halo/ops/scene_queue_feed.sh "$@" > $D/scene_queue_feed.log 2>&1 < /dev/null &
  sleep 6; echo "host $(hostname -s): feeder started, pid $(cat $F 2>/dev/null)"
fi
echo "  script sha $(sha256sum /data/halo/ops/scene_queue_feed.sh | cut -c1-12)"
for q in A3 B3 B4; do f=$D/scene_queue_$q.txt; [ -f $f ] && echo "  queue $q: $(tr '\n' ' ' < $f | cut -c1-80) hi $(cat $f.hi 2>/dev/null)"; done
tail -n 4 $D/scene_queue_feed.log 2>/dev/null | cut -c1-170
HOSTSCRIPT
SHA=$(shasum -a 256 "$O/scene_queue_feed.sh" | cut -c1-64)
scp -q -o ConnectTimeout=25 -o BatchMode=yes "$O/scene_queue_feed.sh" "$GPU_A_SSH":/data/halo/ops/scene_queue_feed.sh || { echo "copy to ${GPU_A} failed"; exit 1; }
scp -q -o ConnectTimeout=25 -o BatchMode=yes "$O/scene_queue_feed.sh" "$NPU_A_SSH":/data/halo/ops/scene_queue_feed.sh || { echo "copy to ${NPU_A} failed"; exit 1; }
$SSH "$NPU_A_SSH" "scp -q -o BatchMode=yes -o ConnectTimeout=15 /data/halo/ops/scene_queue_feed.sh root@$IP2:/data/halo/ops/scene_queue_feed.sh < /dev/null" < /dev/null | sed -E "$MASK"
echo "${GPU_A}:"
$SSH "$GPU_A_SSH" "bash -s $D/scene_queue_A3.txt:28:4 $D/scene_queue_B4.txt:30:4 $LAST" <<< "$HOSTSCRIPT" 2>&1 | sed -E "$MASK"
echo "${GPU_B}:"
$SSH "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'bash -s $D/scene_queue_A3.txt:29:4 $D/scene_queue_B3.txt:31:4 $LAST'" <<< "$HOSTSCRIPT" 2>&1 | sed -E "$MASK"
echo "local sha ${SHA:0:12}; stop both feeders with: touch $D/scene_queue_feed.STOP on each host"
