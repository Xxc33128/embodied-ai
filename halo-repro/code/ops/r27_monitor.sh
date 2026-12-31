#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): keep watch over the T4 training. One health line per check (every 10 minutes) goes to this
# task's output; the loop EXITS (and so calls the agent back) when a new replay record appears or when something
# looks wrong, so the agent can report or fix and then start the monitor again.
#   r27_monitor.sh [EVALS_SO_FAR]
# Exit status: 0 new replay record, 1 driver failure lines, 2 driver gone, 3 heartbeat stale, 4 training log
# quiet for 15 minutes, 5 disk low, 6 GPU-B unreachable three times in a row, 7 STOP was requested.
W=$HALO_WORKSPACE
IP2=$GPU_B_ADDR
[ -n "$IP2" ] || { echo "GPU_B_ADDR is not set in hosts.env"; exit 2; }
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
LAST=${1:-$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'ls /data/halo/diag/r27/eval/it*.json 2>/dev/null | wc -l' 2>/dev/null)}
G2MISS=0
while :; do
  H=$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'R27=/data/halo/diag/r27 /data/envs/halo-tracker/bin/python /data/halo/ops/r27_health.py' 2>/dev/null)
  G2=$(ssh -o ConnectTimeout=25 -o BatchMode=yes "$NPU_A_SSH" "ssh -o BatchMode=yes -o ConnectTimeout=15 root@$IP2 'cat /data/halo/diag/r27/status/latest.json 2>/dev/null; echo; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'" 2>/dev/null)
  if [ -z "$H" ]; then
    G2MISS=$((G2MISS + 1)); echo "$(date +%H:%M) ${GPU_A} health unreachable ($G2MISS)"
    [ "$G2MISS" -ge 3 ] && { echo "$(date +%H:%M) ALERT ${GPU_A} health unreachable three times"; exit 2; }
    sleep 120; continue
  fi
  G2MISS=0
  LINE=$(echo "$H" | /usr/bin/python3 -c 'import json, sys
j = json.load(sys.stdin)
print("iter={} log_age={} hb={} gpu={} evals={} disk={}/{}GB fails={}".format(
    j["iteration"], j["log_age"], j["hb_age"], j["gpu"], j["evals"], j["disk_root_gb"], j["disk_data_gb"], j["fails"]))')
  echo "$(date +%H:%M) $LINE | ${GPU_B} $(echo "$G2" | head -n 1 | cut -c1-60)" | sed -E "$MASK"
  V=$(echo "$H" | /usr/bin/python3 -c 'import json, sys; j = json.load(sys.stdin); print(j["evals"], j["fails"], j["driver"], j["hb_age"], j["log_age"], j["disk_root_gb"], j["disk_data_gb"], int(j["stop"]))')
  read -r EVALS FAILS DRIVER HB LOGAGE DR DD STOP <<< "$V"
  [ "$STOP" = 1 ] && { echo "$(date +%H:%M) STOP requested on ${GPU_A}"; exit 7; }
  [ "$EVALS" -gt "$LAST" ] && { echo "$(date +%H:%M) new replay record (evals $LAST -> $EVALS)"; exit 0; }
  [ "$FAILS" -gt 0 ] && { echo "$(date +%H:%M) ALERT driver failure lines (fails=$FAILS)"; exit 1; }
  [ "$DRIVER" -eq 0 ] && { echo "$(date +%H:%M) ALERT driver not running"; exit 2; }
  [ "$HB" -gt 180 ] && { echo "$(date +%H:%M) ALERT heartbeat stale ${HB}s"; exit 3; }
  [ "$LOGAGE" -gt 900 ] && { echo "$(date +%H:%M) ALERT training log quiet for ${LOGAGE}s"; exit 4; }
  [ "$DR" -lt 5 ] || [ "$DD" -lt 10 ] && { echo "$(date +%H:%M) ALERT disk low root=$DR data=$DD GB"; exit 5; }
  sleep 600
done
