#!/bin/bash
# Watchdog control for the second batch and the second machine (by pid file in D, the per-host drive directory).
#   vla2_watch.sh D start [--cap N --max-seconds N ...]|stop|status
D=$1; shift; PIDFILE=$D/watch.pid
case "$1" in
  start)
    if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "watchdog already running pid $(cat "$PIDFILE")"; exit 0; fi
    mkdir -p "$D"
    VLA_WATCH_DIR=$D nohup python3 /data/halo/ops/vla2_watch.py "${@:2}" > "$D/watch_stdout.log" 2>&1 </dev/null &
    echo $! > "$PIDFILE"; echo "watchdog started pid $(cat "$PIDFILE") dir $D" ;;
  stop)
    if [ -s "$PIDFILE" ]; then kill "$(cat "$PIDFILE")" 2>/dev/null; rm -f "$PIDFILE"; echo "watchdog stopped"; else echo "no pidfile"; fi ;;
  status) [ -s "$PIDFILE" ] && echo "pidfile $(cat "$PIDFILE") alive=$(kill -0 "$(cat "$PIDFILE")" 2>/dev/null && echo yes || echo no)"; python3 -c "
import json, sys
s = json.load(open(sys.argv[1]))
print('ticks', s['ticks'], 'jobs', len(s['jobs']), 'used', s['card_seconds_used'], 'cap', s['cap'])
for c, v in sorted(s['cards'].items()): print('card', c, 'aicore', v['aicore'], 'hbm_mb', v['hbm_mb'], 'ours', v['ours'])
" "$D/watch_status.json" 2>/dev/null ;;
  *) echo "usage: vla2_watch.sh D start|stop|status"; exit 2 ;;
esac
