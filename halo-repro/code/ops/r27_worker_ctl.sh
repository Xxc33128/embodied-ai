#!/bin/bash
# R27, on GPU-B: start / stop the worker daemon (ops/r27_worker.sh) by pid file.   R27=/data/halo/diag/r27 r27_worker_ctl.sh start|stop|status
. /data/halo/ops/r27_t4_env.sh
PIDF=$R27/worker.pid
case "$1" in
  start)
    if [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "worker already running pid $(cat "$PIDF")"; exit 0; fi
    mkdir -p "$R27/logs"
    setsid -f bash -c "R27='$R27' exec bash /data/halo/ops/r27_worker.sh > '$R27/worker.log' 2>&1 </dev/null"
    sleep 2
    P=$(pgrep -f "r27_worker.s[h]" | head -1); [ -n "$P" ] && echo "$P" > "$PIDF"
    echo "worker started pid $(cat "$PIDF" 2>/dev/null)"
    ;;
  stop)
    if [ -s "$PIDF" ]; then kill "$(cat "$PIDF")" 2>/dev/null; rm -f "$PIDF"; echo "worker stopped"; else echo "no pid file"; fi
    ;;
  status)
    echo "pidfile $(cat "$PIDF" 2>/dev/null) alive=$( [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && echo yes || echo no) state=$(cat "$R27/status/latest.json" 2>/dev/null)"
    ;;
  *) echo "usage: r27_worker_ctl.sh start|stop|status"; exit 2 ;;
esac
