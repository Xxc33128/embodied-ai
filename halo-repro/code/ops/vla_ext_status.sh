#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# Mac side: one screen on the data extension (2026-12-09): rooms on the two T4 hosts, the render farm and the motion
# keeper on the Ascend machines. Read-only; nothing is started or stopped.    bash ops/vla_ext_status.sh [-q]
#   -q   only the lines that need a look (a dead keeper, a feeder or a runner; a disk at its floor; a T4 host with no
#        shard running; every card empty while a drive part is open; cards of ours)
# The second T4 host is reached through NPU-A; its address is read from the workspace AGENTS.md and not printed.
# Internal addresses are masked in everything this prints.
set -u
W=$(cd "$(dirname "$0")/../.." && pwd)
QUIET=${1:-}
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
SSH="ssh -o ConnectTimeout=25 -o BatchMode=yes"
IP2=$GPU_B_ADDR
[ -n "$IP2" ] || { echo "GPU_B_ADDR is not set in hosts.env"; exit 2; }

T4='echo "  $(hostname -s) $(date +%H:%M): load $(cut -d" " -f1 /proc/loadavg) on $(nproc) cores; memory avail $(free -g | awk "/Mem:/ {print \$7}") GB; disk /data $(df -h /data | awk "NR==2 {print \$4}") free, system disk $(df -h / | awk "NR==2 {print \$4}") free"
S=/data/halo_scene_assets/scenes/single
echo "  rooms: done markers $(ls $S/_done 2>/dev/null | wc -l), failed $(ls $S/_failed 2>/dev/null | wc -l), not released on this host $(ls -d $S/scene_000* 2>/dev/null | wc -l); scene_gen shards on the go: $(for p in /proc/[0-9]*; do tr "\0" "\n" 2>/dev/null < $p/environ | sed -n "s/^SHARD_IDX=//p"; done | sort -un | tr "\n" " ")"
Q=""; for q in A3 B3 B4; do f=/data/halo/diag/scene_queue_$q.txt; [ -f $f ] && Q="$Q $q=[$(tr "\n" " " < $f | cut -c1-40)]"; done
echo "  queues:$Q"
F=/data/halo/diag/scene_queue_feed.pid
echo "  feeder: $( [ -s $F ] && kill -0 $(cat $F) 2>/dev/null && echo alive || echo NOT RUNNING ); queue runners alive: $(ps -eo args | grep -c "[s]cene_shard_queue[34].sh"); stop file: $( [ -e /data/halo/diag/scene_queue_feed.STOP ] && echo present || echo absent )"
for l in $(ls -t /data/halo/diag/scene_gen_shard*.log 2>/dev/null | head -2); do echo "  $(basename $l .log): $(tail -n 1 $l | cut -c1-110)"; done'

NPU='echo "  NPU-A $(date +%H:%M): load $(cut -d" " -f1 /proc/loadavg); memory avail $(free -g | awk "/Mem:/ {print \$7}") GB; /data $(df -h /data | awk "NR==2 {print \$4}") free; render processes $(timeout 20 docker exec halo-npu ps -eo args < /dev/null 2>/dev/null | grep -c "[r]ender_episodes.py")"
R=/data/halo/diag/vla2/farm_ext
echo "  release loop: $(VLA2_RUN=$R bash /data/halo/ops/vla2_release_loop2.sh status 2>&1 | head -1 | cut -c1-150)"
tail -n 2 $R/loop.log | cut -c1-190 | sed "s/^/  farm: /"
cd /data/halo/ops && python3 /data/halo/ops/vla3_keeper.py status 2>&1 | cut -c1-330 | sed "s/^/  /"
python3 /data/halo/ops/vla_ext_idle.py 2>&1 | cut -c1-330 | sed "s/^/  /"
# since 2026-12-12: the offload loop and the rooms finished on the T4 hosts that are really still there. The farm'"'"'s
# tick line above counts every done marker of the second host, released rooms included (138 on 12-12 09:00, none of them there).
python3 /data/halo/ops/vla2_offload.py $R status 2>&1 | cut -c1-330 | sed "s/^/  /"'

out=$(mktemp)
{
  echo "=== rooms on the T4 hosts"
  $SSH "$GPU_A_SSH" 'bash -s' <<< "$T4" 2>&1
  $SSH "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'bash -s'" <<< "$T4" 2>&1
  echo "=== farm and motions on the Ascend machines"
  $SSH "$NPU_A_SSH" 'bash -s' <<< "$NPU" 2>&1
} | sed -E "$MASK" | cut -c1-330 > "$out"
if [ "$QUIET" = -q ]; then   # the rooms line is repeated only when no shard is running there (its "failed N" is the count since 12-03, not news)
  grep -E "IDLE:|NOT RUNNING|not running|PAUSED|dead|error|FAILED|STALLED|STOP|shards on the go: *$|still there [1-9]|not on NPU-A [0-9]{2,}|^[0-9a-z-]+ +[0-9:]+ (NPU-A|NPU-B) .*(posted|drive)|keeper host [01]: pid [0-9-]+ (alive|NOT RUNNING)[^;]*; last round ([2-9][0-9]|1[0-9][0-9]) min" "$out" || echo "nothing to look at"
else
  cat "$out"
fi
rm -f "$out"
