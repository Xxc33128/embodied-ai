#!/bin/bash
# R27 (GPU-A): disk guard. Creates the STOP flag (the driver then finishes the current segment, runs the periodic
# replay and goes to the final acceptance instead of starting another segment) when the data disk has less than
# MIN_GB free — a segment needs about 2.6 GB, so 8 GB leaves room to finish cleanly. Deletes nothing.
#   r27_disk_guard.sh [MIN_GB]      run detached: setsid -f bash r27_disk_guard.sh 8
D=/data/halo/diag/r27
MIN=${1:-8}
echo $$ > "$D/disk_guard.pid"
echo "$(date '+%F %T') guard start, min ${MIN}G" >> "$D/disk_guard.log"
while :; do
  free=$(df -BG --output=avail /data | tail -1 | tr -dc '0-9')
  if [ "${free:-99}" -lt "$MIN" ]; then
    touch "$D/STOP"
    echo "$(date '+%F %T') data disk ${free}G < ${MIN}G: STOP created" >> "$D/disk_guard.log"
    exit 0
  fi
  [ -f "$D/STOP" ] && exit 0                       # stopped by the user: nothing more to guard
  sleep 120
done
