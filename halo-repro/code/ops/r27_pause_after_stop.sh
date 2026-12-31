#!/bin/bash
# R27, on GPU-A: TEMPORARY stop of the training line (user 2026-12-09: "先暂时停，保留续训的可能").
#   setsid nohup bash /data/halo/ops/r27_pause_after_stop.sh > /dev/null 2>&1 < /dev/null &      then create PAUSE and STOP
# With STOP present the driver interrupts the training at its next periodic checkpoint and would then go on to the
# automatic final acceptance, which replays the held-out list a second time. This helper moves STOP aside the moment
# the driver logs the interrupt, so the driver skips the acceptance and waits in its PAUSE loop instead: the state
# file, the checkpoints, the worker on GPU-B and the driver itself all stay as they are. Resume: ops/r27_unpause.sh.
D=/data/halo/diag/r27; LOG=$D/driver.log; NOTE=$D/pause_stop.log
for i in $(seq 1 600); do [ -e "$D/STOP" ] && break; sleep 1; done    # started before the flags: wait for STOP
for i in $(seq 1 14400); do                   # up to 4 hours
  if tail -n 60 "$LOG" | grep -q "STOP: interrupting after checkpoint"; then
    mkdir -p /data/halo/_to_delete
    mv "$D/STOP" "/data/halo/_to_delete/r27_STOP_moved_$(date +%m%d_%H%M)" \
      && echo "$(date -Iseconds) STOP moved aside right after the driver's interrupt; PAUSE kept" >> "$NOTE" && exit 0
    echo "$(date -Iseconds) could not move STOP" >> "$NOTE"; exit 1
  fi
  [ -e "$D/STOP" ] || { echo "$(date -Iseconds) STOP is gone without an interrupt" >> "$NOTE"; exit 1; }
  sleep 1
done
echo "$(date -Iseconds) no interrupt within 4 hours" >> "$NOTE"; exit 2
