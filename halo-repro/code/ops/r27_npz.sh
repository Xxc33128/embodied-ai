#!/bin/bash
# R27 (GPU-A): CSV -> NPZ with the repository converter, in one Isaac Sim launch per 50 clips.
#   r27_npz.sh CSV_DIR NPZ_DIR [CHUNK]
# Clips whose NPZ exists are skipped, so the call repeats safely while CSVs keep arriving. GPU memory and
# utilization are sampled every 5 s; T4 seconds go to logs/seconds.jsonl (the union of this job's interval).
. /data/halo/ops/r27_t4_env.sh
CSVD=$1; NPZD=$2; CHUNK=${3:-50}
mkdir -p "$NPZD" "$R27/logs" "$R27/tmp"
cd "$TRK" || exit 1
OTHERS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$OTHERS" -eq 0 ] || { echo "NPZ: $OTHERS other process(es) on the GPU, not started"; exit 3; }
N_IN=$(ls "$CSVD"/*.csv 2>/dev/null | wc -l)
N_HAVE=$(ls "$NPZD"/*.npz 2>/dev/null | wc -l)
T0=$(date +%s)
echo "NPZ-T0 $(date -Iseconds) csv=$N_IN npz_before=$N_HAVE dir=$NPZD"
env OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp "$PY" data/scripts/batch_process.py --input-dir "$CSVD" --output-dir "$NPZD" \
  --headless --chunk_size "$CHUNK" --skip-existing > "$R27/logs/npz_$(date +%H%M%S).log" 2>&1 &
PID=$!
PEAK=$(r27_monitor "$PID" "$R27/logs/mon_npz.log" | tail -n 1)
wait "$PID"; RC=$?
T1=$(date +%s)
N_AFTER=$(ls "$NPZD"/*.npz 2>/dev/null | wc -l)
echo "{\"host\": \"$(hostname)\", \"kind\": \"npz\", \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"peak_mb\": \"$PEAK\", \"rc\": $RC, \"csv\": $N_IN, \"npz_before\": $N_HAVE, \"npz_after\": $N_AFTER}" >> "$R27/logs/seconds.jsonl"
echo "NPZ-DONE rc=$RC seconds=$((T1 - T0)) peak_mb=$PEAK npz $N_HAVE -> $N_AFTER (csv $N_IN)"
grep -a "batch_process\]" "$R27"/logs/npz_*.log | tail -n 4 | cut -c1-200
exit $RC
