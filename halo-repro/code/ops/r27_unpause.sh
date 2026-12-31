#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): RESUME the training line from its TEMPORARY stop (the line was paused with PAUSE + STOP through
# ops/r27_pause_after_stop.sh: the driver interrupted the training at a periodic checkpoint and now waits in its
# pause loop). This moves PAUSE aside and restarts the disk guard; the driver then starts the next segment from
# driver_state.json (the checkpoint the line was stopped after). For a line whose driver has exited use
# ops/r27_resume.sh. Run it only when nothing else is using the two T4s (replays, recordings).
W=$HALO_WORKSPACE
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'bash -s' <<'EOF' 2>&1 | sed -E "$MASK"
D=/data/halo/diag/r27
if ! pgrep -f "r27_driver.s[h]" > /dev/null; then echo "no driver running: the line was stopped for good, use ops/r27_resume.sh"; exit 1; fi
[ -e "$D/PAUSE" ] || { echo "no PAUSE flag: nothing to resume"; exit 1; }
[ -e "$D/STOP" ] && { echo "STOP exists as well: not resuming"; exit 1; }
mkdir -p /data/halo/_to_delete
mv "$D/PAUSE" "/data/halo/_to_delete/r27_PAUSE_moved_$(date +%m%d_%H%M)" && echo "PAUSE moved aside"
if ! { [ -s "$D/disk_guard.pid" ] && kill -0 "$(cat "$D/disk_guard.pid")" 2>/dev/null; }; then
  setsid -f bash /data/halo/ops/r27_disk_guard.sh 8 > /dev/null 2>&1 < /dev/null; echo "disk guard restarted (min 8G)"
fi
echo "state: $(tr -d '\n ' < "$D/driver_state.json" | cut -c1-170)"
sleep 45
echo "--- driver.log (last lines):"; tail -n 3 "$D/driver.log" | cut -c1-200
EOF
