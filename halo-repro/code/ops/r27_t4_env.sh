# R27 on a T4 host (GPU-A, GPU-B), shared by the conversion, training and replay wrappers (no docker there).
R27=${R27:-/data/halo/diag/r27}; export R27          # override for a dry run in its own directory
R27_PORT1=${R27_PORT1:-18775}; export R27_PORT1      # GPU-A's share server port (18765 was taken by another line on 2026-12-02)
PY_DIR=/data/envs/halo-tracker/bin
TRK=/data/halo/halo-repo/tracker
PY=/data/envs/halo-tracker/bin/python
R27_TMPDIR=$R27/tmp                 # Isaac leaves about 45 MB per start in TMPDIR: keep it on the data disk
r27_used(){ sed 's/.*"seconds": \([0-9]*\).*/\1/' "$R27/logs/seconds.jsonl" 2>/dev/null | awk '{s+=$1} END {print s+0}'; }
r27_busy(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
r27_free_mb(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | awk -F', ' '{print $1 - $2}'; }
r27_monitor(){ # PID LOGFILE: GPU memory, utilization and the compute apps every 5 s while PID lives; prints the peak MiB
  local PEAK=0 LINE M
  while kill -0 "$1" 2>/dev/null; do
    LINE=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
    M=${LINE%%,*}
    [ "${M:-0}" -gt "$PEAK" ] 2>/dev/null && PEAK=$M
    echo "$(date +%s) mem_util=$LINE apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr -d ' ' | tr '\n' ';')" >> "$2"
    sleep 5
  done
  echo "$PEAK"
}
