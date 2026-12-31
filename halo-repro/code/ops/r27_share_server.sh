#!/bin/bash
# R27, on GPU-A: the read-only HTTP server through which GPU-B's worker reads the control files and the
# checkpoints (/data/halo/diag/r27/share: ctrl/, ckpt/), on port $R27_PORT1 (18775) of GPU-A's LAN address. By pid file.
#   r27_share_server.sh start|stop|status        (R27=... selects the run directory)
. /data/halo/ops/r27_t4_env.sh
PIDF=$R27/http.pid
case "$1" in
  start)
    if [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "share server already running pid $(cat "$PIDF")"; exit 0; fi
    mkdir -p "$R27/share/ctrl" "$R27/logs"
    IP1=$(hostname -I | awk '{print $1}')
    setsid -f bash -c "cd '$R27/share' && exec python3 -m http.server $R27_PORT1 --bind '$IP1' > '$R27/logs/http.log' 2>&1 </dev/null"
    sleep 2
    P=$(ss -ltnp 2>/dev/null | grep ":$R27_PORT1 " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
    [ -n "$P" ] && echo "$P" > "$PIDF" || { echo "share server did not start"; exit 1; }
    echo "share server started pid $P dir=$R27/share"
    ;;
  stop)
    if [ -s "$PIDF" ]; then kill "$(cat "$PIDF")" 2>/dev/null; rm -f "$PIDF"; echo "share server stopped"; else echo "no pid file"; fi
    ;;
  status)
    [ -s "$PIDF" ] && echo "pidfile $(cat "$PIDF") alive=$(kill -0 "$(cat "$PIDF")" 2>/dev/null && echo yes || echo no) listening=$(ss -ltn | grep -c ":$R27_PORT1 ")"
    ;;
  *) echo "usage: r27_share_server.sh start|stop|status"; exit 2 ;;
esac
