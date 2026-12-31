#!/bin/bash
# R27 (a T4 host): ONE share of the CSV -> NPZ conversion with the repository converter (PART of NPROC shares of the
# sorted clip names; one Isaac Sim launch per CHUNK clips). Several shares run side by side on one T4 (each launch
# peaks at about 2.4 GB). Clips whose NPZ exists are skipped.  r27_npz_part.sh CSV_DIR NPZ_DIR PART NPROC [CHUNK]
. /data/halo/ops/r27_t4_env.sh
CSVD=$1; NPZD=$2; PART=$3; NPROC=$4; CHUNK=${5:-100}
mkdir -p "$NPZD" "$R27/logs" "$R27/tmp"
cd "$TRK" || exit 1
NAMES=$(ls "$CSVD"/*.csv 2>/dev/null | xargs -n1 basename | sed 's/\.csv$//' | sort | awk -v p="$PART" -v n="$NPROC" 'NR % n == p')
N_IN=$(echo "$NAMES" | grep -c .)
LOG=$R27/logs/npz_part${PART}of${NPROC}_$(date +%m%d_%H%M%S).log
T0=$(date +%s)
echo "NPZ-T0 part=$PART/$NPROC clips=$N_IN chunk=$CHUNK host=$(hostname)"
# shellcheck disable=SC2086
env OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$R27/tmp "$PY" data/scripts/batch_process.py --input-dir "$CSVD" --output-dir "$NPZD" \
  --motion_names $NAMES --headless --chunk_size "$CHUNK" --skip-existing > "$LOG" 2>&1 &
PID=$!
PEAK=$(r27_monitor "$PID" "$LOG.mon" | tail -n 1)
wait "$PID"; RC=$?
T1=$(date +%s)
N_OK=$(for n in $NAMES; do [ -s "$NPZD/$n.npz" ] && echo x; done | wc -l)
echo "{\"host\": \"$(hostname)\", \"kind\": \"npz\", \"part\": $PART, \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"peak_mb\": \"$PEAK\", \"rc\": $RC, \"clips\": $N_IN, \"written\": $N_OK}" >> "$R27/logs/seconds.jsonl"
echo "NPZ-DONE part=$PART/$NPROC host=$(hostname) rc=$RC seconds=$((T1 - T0)) peak_mb=$PEAK clips $N_IN written $N_OK"
grep -a "batch_process\] .*failed\|chunk exit" "$LOG" | tail -n 3 | cut -c1-200
exit $RC
