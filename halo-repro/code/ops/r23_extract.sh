#!/bin/bash
# R23 step A (GPU-A): the 12 R23 CSVs -> NPZ with the repository converter, ONE Isaac launch, paired
# --input / --output lists, 30 -> 50 Hz. The output directory must not exist (nothing is overwritten).
# T4 seconds are printed and count against the package's 2 T4 card-hours.
IN=/data/halo/diag/r23/inputs_v1
OUT=/data/halo/diag/r23/npz_v1
LOG=/data/halo/diag/r23/logs/extract_v1.log
[ -d "$OUT" ] && { echo "EXTRACT: $OUT exists already, not overwritten"; exit 1; }
N=$(ls "$IN"/labsofa_*.csv 2>/dev/null | wc -l)
[ "$N" -eq 12 ] || { echo "EXTRACT: expected 12 CSVs in $IN, found $N"; exit 1; }
mkdir -p "$OUT" "$(dirname "$LOG")"
INPUTS=""; OUTPUTS=""
for c in $(ls "$IN"/labsofa_*.csv | sort); do INPUTS="$INPUTS $c"; OUTPUTS="$OUTPUTS $OUT/$(basename "${c%.csv}").npz"; done
cd /data/halo/halo-repo/tracker || exit 1
unset MOTION_PIN_START_FRAME MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB MOTION_RESAMPLE_STATS
T0=$(date +%s); echo "EXTRACT-T0 $(date -Iseconds)"
# shellcheck disable=SC2086  (paired word lists)
timeout 20m env OMNI_KIT_ACCEPT_EULA=YES /data/envs/halo-tracker/bin/python data/scripts/extract_sequences.py \
  --input $INPUTS --output $OUTPUTS --input_fps 30 --output_fps 50 --headless > "$LOG" 2>&1
RC=$?
T1=$(date +%s)
echo "EXTRACT rc=$RC seconds=$((T1 - T0)) npz=$(ls "$OUT"/*.npz 2>/dev/null | wc -l)/12"
grep -a "\[MotionLoader\]\|saved\|Traceback\|Error" "$LOG" | cut -c1-200 | tail -40
cd "$OUT" && sha256sum *.npz > /data/halo/diag/r23/logs/npz_v1.sha256
echo "EXTRACT-DONE"
