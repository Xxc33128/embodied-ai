#!/bin/bash
# R27 NPU watchdog control (host side of NPU-A), by pid file.   r27_watch.sh start|stop|status
R=/data/halo/diag/r27; PIDFILE=$R/watch.pid
case "$1" in
  start)
    if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "watchdog already running pid $(cat "$PIDFILE")"; exit 0; fi
    mkdir -p "$R"
    nohup python3 /data/halo/ops/r27_watch.py > "$R/watch_stdout.log" 2>&1 </dev/null &
    echo $! > "$PIDFILE"
    echo "watchdog started pid $(cat "$PIDFILE")"
    ;;
  stop)
    if [ -s "$PIDFILE" ]; then kill "$(cat "$PIDFILE")" 2>/dev/null; rm -f "$PIDFILE"; echo "watchdog stopped"; else echo "no pidfile"; fi
    ;;
  status)
    [ -s "$PIDFILE" ] && echo "pidfile $(cat "$PIDFILE") alive=$(kill -0 "$(cat "$PIDFILE")" 2>/dev/null && echo yes || echo no)"
    python3 -c "
import json; s = json.load(open('$R/status.json'))
print('uptime_s', s['uptime_s'], 'jobs', len(s['jobs']), 'card_hours', s['card_hours'], 'of cap', round(s['cap'] / 3600, 1), '| peak_aicore', s['peak_aicore'])
for c, v in s['cards'].items(): print('card', c, 'aicore', v['aicore'], 'hbm', v['hbm_mb'], 'ours', v['ours'])"
    ;;
  *) echo "usage: r27_watch.sh start|stop|status"; exit 2 ;;
esac
