#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side): RESUME the training line where it stopped — the driver state and every checkpoint stay as they are
# (r27_start.sh is for a fresh start from random weights only). Run it when no replay is running and GPU-B's worker
# is up (ops/r27_worker_ctl.sh start there): it moves the STOP flag aside, keeps the old driver log, restarts the
# disk guard and starts the driver on GPU-A, which continues from driver_state.json (iteration and checkpoint).
W=$HALO_WORKSPACE
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<ip>/g'
ssh -o ConnectTimeout=25 -o BatchMode=yes "$GPU_A_SSH" 'bash -s' <<'EOF' 2>&1 | sed -E "$MASK"
D=/data/halo/diag/r27
pgrep -f "r27_extra_eva[l]|scripts/rsl_rl/r27_eval.p[y]|scripts/rsl_rl/train.p[y]" > /dev/null && { echo "a replay or a training process is still running: not resuming"; exit 1; }
pgrep -f "r27_driver.s[h]" > /dev/null && { echo "a driver is already running: nothing done"; exit 1; }
[ -s "$D/driver_state.json" ] || { echo "no driver state: this is a fresh start, use r27_start.sh"; exit 1; }
if [ -e "$D/STOP" ]; then mkdir -p /data/halo/_to_delete; mv "$D/STOP" "/data/halo/_to_delete/r27_STOP_moved_$(date +%m%d_%H%M)"; echo "STOP flag moved aside"; fi
[ -e "$D/driver.log" ] && mv "$D/driver.log" "$D/driver.log.until_$(date -d @"$(stat -c %Y "$D/driver.log")" +%m%d_%H%M)" && echo "old driver log kept"
echo "state: $(tr -d '\n ' < "$D/driver_state.json" | cut -c1-120)"
if ! { [ -s "$D/disk_guard.pid" ] && kill -0 "$(cat "$D/disk_guard.pid")" 2>/dev/null; }; then
  setsid -f bash /data/halo/ops/r27_disk_guard.sh 8 > /dev/null 2>&1 < /dev/null; echo "disk guard restarted (min 8G)"
fi
TRAIN_DIRS=$(ls -d /data/halo/data/r27/train_p* | tr '\n' ' ')
setsid -f bash -c "R27=$D NENV=1024 NENV_SINGLE=2048 EVAL_N=40 FIRST_EVAL=200 EVAL_EVERY=500 RUN=r27_main_s42 DATA_ARGS='--motion_data_folder $TRAIN_DIRS' exec bash /data/halo/ops/r27_driver.sh > $D/driver.log 2>&1" < /dev/null
sleep 6
echo "--- driver.log:"; head -n 5 "$D/driver.log" | cut -c1-220
EOF
