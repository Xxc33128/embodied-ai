#!/bin/bash
# VLA NPU watchdog control (host side of NPU-A), by pid file.   vla_watch.sh start [--max-seconds N ...]|stop|status
# The options after start go to vla_watch.py unchanged.
R=/data/halo/diag/vla; PIDFILE=$R/watch.pid
case "$1" in
  start)
    if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "watchdog already running pid $(cat "$PIDFILE")"; exit 0; fi
    mkdir -p "$R"
    nohup python3 /data/halo/ops/vla_watch.py "${@:2}" > "$R/watch_stdout.log" 2>&1 </dev/null &
    echo $! > "$PIDFILE"
    echo "watchdog started pid $(cat "$PIDFILE")"
    ;;
  stop)
    if [ -s "$PIDFILE" ]; then kill "$(cat "$PIDFILE")" 2>/dev/null; rm -f "$PIDFILE"; echo "watchdog stopped"; else echo "no pidfile"; fi
    ;;
  status)
    [ -s "$PIDFILE" ] && echo "pidfile $(cat "$PIDFILE") alive=$(kill -0 "$(cat "$PIDFILE")" 2>/dev/null && echo yes || echo no)"
    python3 /data/halo/ops/r25_used.py "$R/card_seconds.jsonl" --per-card 2>/dev/null
    [ -f "$R/watch_status.json" ] && python3 -c "
import json; s = json.load(open('$R/watch_status.json'))
print('tick', s['ticks'], 'uptime_s', s['uptime_s'], 'jobs', s['jobs'], 'peak_aicore', s['peak_aicore'])
for c, v in s['cards'].items(): print('card', c, 'aicore', v['aicore'], 'hbm', v['hbm_mb'], 'ours', v['ours'])"
    ;;
  *) echo "usage: vla_watch.sh start|stop|status"; exit 2 ;;
esac
