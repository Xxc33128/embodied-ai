#!/bin/bash
# R22 watchdog, host side of NPU-A, detached: enforces the 32 card-hour cap over all cards and yields
# a card when a process of someone else appears on it. One at a time. The running watchdog is found
# through its pid file and /proc, never through pgrep -f (the pattern would match the caller itself).
#   r22_watch.sh [--tick 30 ...]    start (refuses if one is running)
#   r22_watch.sh --stop             stop the running watchdog (the generation jobs are left alone)
PIDFILE=/data/halo/diag/r22/watch.pid
mkdir -p /data/halo/diag/r22
OLD=$(cat "$PIDFILE" 2>/dev/null)
if [ -n "$OLD" ] && [ -e "/proc/$OLD" ] && tr "\0" " " < "/proc/$OLD/cmdline" | grep -q "r22_watch.py"; then
  RUNNING=$OLD
else
  RUNNING=""
fi
if [ "${1:-}" = "--stop" ]; then
  [ -n "$RUNNING" ] && kill "$RUNNING" && echo "watchdog $RUNNING stopped" || echo "no watchdog running"
  exit 0
fi
if [ -n "$RUNNING" ]; then
  echo "watchdog already running: pid $RUNNING"
  exit 0
fi
setsid nohup python3 /data/halo/ops/r22_watch.py "$@" </dev/null >/data/halo/diag/r22/watch_stdout.log 2>&1 &
sleep 4
NEW=$(cat "$PIDFILE" 2>/dev/null)
if [ -n "$NEW" ] && [ -e "/proc/$NEW" ]; then
  echo "watchdog started pid=$NEW"
else
  echo "watchdog not running:"; cat /data/halo/diag/r22/watch_stdout.log; exit 1
fi
