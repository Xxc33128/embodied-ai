#!/bin/bash
f="${HALO_HOSTS:-$(dirname "$0")/hosts.env}"; [ -r "$f" ] || { echo "hosts.env is missing next to the scripts (code/README.md section 2)" >&2; exit 2; }; . "$f"   # operator side: ssh targets and addresses from hosts.env (hosts.env.example)
# R27 (Mac side, 2026-12-21): bring back to GPU-A what ops/r27_archive_clear.py removed there, before the paused line
# is resumed or an acceptance run over the old segments runs.
#   bash ops/r27_archive_restore.sh start [all | a prefix of a path, as many as wanted]     default: all
#   bash ops/r27_archive_restore.sh status
#   bash ops/r27_archive_restore.sh finish     when the end line says no failure: the pointer files of directories
#                                               that are complete again go, and the server on NPU-A stops
#   bash ops/r27_archive_restore.sh stop        the server on NPU-A
# On NPU-A the archive (/data/halo/data/r27_from_GPU-A_20261221) is served read-only over HTTP for the time of the
# transfer, on the address NPU-A has on the network it shares with GPU-A: found there with "ip route get" to GPU-A's
# address, which is read from the running farm loop's environment (SCENE_HTTP). Neither address is printed here.
# On GPU-A ops/r27_archive_pull.py --in-place stores every file of the manifest at its old absolute path and checks
# its digest; start it again for what failed, a file in place with the right digest is left alone. Nothing on NPU-A
# is changed.
set -u
O=$(cd "$(dirname "$0")" && pwd)
PORT=18793          # 18791 is the room line's release listing on NPU-A: the first try of this script took it and could not start
MASK='s/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/<addr>/g'
SSH="ssh -o ConnectTimeout=25 -o BatchMode=yes"
mode=${1:-start}; [ $# -eq 0 ] || shift
on_npu() { local s=${ON_NPU//r27_from_GPU-A_20261221/r27_from_${GPU_A}_20261221}; $SSH "$NPU_A_SSH" 'bash -s' <<< "$s" 2>&1; }
on_gpu() { local s=${ON_GPU//r27_from_GPU-A_20261221/r27_from_${GPU_A}_20261221}; $SSH "$GPU_A_SSH" "bash -s -- $*" <<< "$s" 2>&1 | sed -E "$MASK"; }

case "$mode" in
  start)
    sel=""; [ $# -gt 0 ] && sel="--only $(printf '%s\n--only ' "$@")" && sel=${sel%--only }
    [ "${1:-all}" = all ] && sel=""
    read -r -d '' ON_NPU <<'EOF'
set -u
A=/data/halo/data/r27_from_GPU-A_20261221; PID=$A/restore_http.pid; R=/data/halo/diag/vla2/farm_ext
[ -s $A/MANIFEST.tsv ] || { echo "NOARCHIVE"; exit 2; }
if ! { [ -s $PID ] && kill -0 "$(cat $PID)" 2>/dev/null; }; then
  ss -ltnH | awk '{print $4}' | grep -q -E ':18793$' && { echo "PORTINUSE"; exit 2; }
  rm -f $PID
  G1=$(tr '\0' '\n' < /proc/$(cat $R/farm.pid)/environ | grep -m1 '^SCENE_HTTP=' | cut -d= -f2- | sed -E 's#^https?://##; s#[:/].*##')
  SRC=$(ip -o route get "$G1" 2>/dev/null | grep -o 'src [0-9.]*' | cut -d' ' -f2)
  echo "$SRC" | grep -q -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' || { echo "NOADDR"; exit 2; }
  ( cd $A; setsid nohup python3 -m http.server 18793 --bind "$SRC" > $A/restore_http.log 2>&1 < /dev/null & echo $! > $PID )   # cd on its own line: with "&&" the background subshell would hold this connection
  sleep 2
fi
kill -0 "$(cat $PID 2>/dev/null)" 2>/dev/null || { echo "NOSERVE"; sed -E 's/[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+/<addr>/g' $A/restore_http.log | tail -n 2; rm -f $PID; exit 2; }
SRC=$(tr '\0' ' ' < /proc/$(cat $PID)/cmdline | grep -o 'bind [0-9.]*' | cut -d' ' -f2)
echo "COUNT $(wc -l < $A/MANIFEST.tsv)"
echo "BASE http://$SRC:18793"
EOF
    out=$(on_npu)
    case "$out" in
      *BASE\ http://*) ;;
      *) echo "NPU-A: $(echo "$out" | sed -E "$MASK" | head -n 3)"; exit 1 ;;
    esac
    BASE=$(echo "$out" | sed -n 's/^BASE //p' | head -n 1)
    echo "NPU-A serves the archive ($(echo "$out" | sed -n 's/^COUNT //p' | head -n 1) files in its manifest)"
    read -r -d '' ON_GPU <<'EOF'
set -u
BASE=$1; shift
case "$BASE" in http://[0-9]*:[0-9]*) ;; *) echo "NPU-A gave no usable address for its archive: nothing started"; exit 2 ;; esac
W=/data/halo/diag/r27_move_20261221
[ -s $W/manifest.tsv ] || { echo "no manifest here: nothing was moved from this host"; exit 2; }
if pgrep -f 'r27_archive_pul[l].py --in-place' > /dev/null; then echo "a restore runs already"; exit 0; fi
setsid nohup python3 /data/halo/ops/r27_archive_pull.py --in-place --base "$BASE" --manifest "$BASE/MANIFEST.tsv" --workers 4 \
  --summary $W/restore_summary.json "$@" > $W/restore.out 2>&1 < /dev/null &
sleep 3; sleep 4; echo "started on $(hostname -s): $(tail -n 1 $W/restore.out 2>/dev/null | cut -c1-160)"
EOF
    on_gpu "$BASE" $sel ;;
  status)
    read -r -d '' ON_GPU <<'EOF'
set -u
W=/data/halo/diag/r27_move_20261221
if pgrep -f 'r27_archive_pul[l].py --in-place' > /dev/null; then echo "GPU-A: a restore runs"; else echo "GPU-A: no restore runs"; fi
[ -s $W/restore.out ] && { echo "last lines:"; tail -n 4 $W/restore.out | cut -c1-200 | sed 's/^/  /'; } || echo "no restore has run here"
EOF
    on_gpu
    read -r -d '' ON_NPU <<'EOF'
set -u
A=/data/halo/data/r27_from_GPU-A_20261221
if [ -s $A/restore_http.pid ] && kill -0 "$(cat $A/restore_http.pid)" 2>/dev/null; then echo "NPU-A: serving the archive"; else echo "NPU-A: not serving"; fi
EOF
    on_npu | sed -E "$MASK" ;;
  finish)
    read -r -d '' ON_GPU <<'EOF'
set -u
W=/data/halo/diag/r27_move_20261221
pgrep -f 'r27_archive_pul[l].py --in-place' > /dev/null && { echo "a restore still runs here"; exit 1; }
tail -n 12 $W/restore.out | grep -q '^   failed:' && { echo "the last restore ended with failures: run start again"; exit 1; }
tail -n 12 $W/restore.out | grep -q '^end: ' || { echo "no restore has ended here"; exit 1; }
python3 /data/halo/ops/r27_archive_clear.py unpoint
EOF
    on_gpu
    bash "$0" stop ;;
  stop)
    read -r -d '' ON_NPU <<'EOF'
set -u
A=/data/halo/data/r27_from_GPU-A_20261221
if [ -s $A/restore_http.pid ] && kill -0 "$(cat $A/restore_http.pid)" 2>/dev/null; then kill "$(cat $A/restore_http.pid)"; echo "NPU-A: server stopped"; else echo "NPU-A: not serving"; fi
rm -f $A/restore_http.pid
EOF
    on_npu | sed -E "$MASK" ;;
  *) echo "usage: r27_archive_restore.sh start [all | prefix …] | status | finish | stop"; exit 2 ;;
esac
