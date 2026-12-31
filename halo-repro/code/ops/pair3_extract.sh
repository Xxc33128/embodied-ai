#!/bin/bash
# Pairing test (2026-12-09), on a T4 host: the 20 tracker CSVs -> NPZ with the repository converter, ONE Isaac
# launch, paired --input / --output lists, 30 -> 50 Hz (the route of R23 step A). The output directory must not
# exist. Isaac's temporary files go to the data disk. The T4 seconds go to logs/seconds.jsonl.
#   bash /data/halo/ops/pair3_extract.sh
D=/data/halo/diag/pair3
IN=$D/csv; OUT=$D/npz; LOG=$D/logs/extract.log
[ -d "$OUT" ] && { echo "EXTRACT: $OUT exists already, not overwritten"; exit 1; }
N=$(ls "$IN"/labsofa_*.csv 2>/dev/null | wc -l)
[ "$N" -eq 20 ] || { echo "EXTRACT: expected 20 CSVs in $IN, found $N"; exit 1; }
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || { echo "EXTRACT: another process on the GPU, not started"; exit 3; }
INPUTS=""; OUTPUTS=""
for c in $(ls "$IN"/labsofa_*.csv | sort); do INPUTS="$INPUTS $c"; OUTPUTS="$OUTPUTS $OUT/$(basename "${c%.csv}").npz"; done
mkdir -p "$OUT" "$D/tmp"
cd /data/halo/halo-repo/tracker || exit 1
unset MOTION_PIN_START_FRAME MOTION_PIN_START_FRAME_IDX MOTION_PIN_START_PROB MOTION_RESAMPLE_STATS
T0=$(date +%s); echo "EXTRACT-T0 $(date -Iseconds) host=$(hostname)"
# shellcheck disable=SC2086  (paired word lists)
timeout 20m env OMNI_KIT_ACCEPT_EULA=YES TMPDIR=$D/tmp /data/envs/halo-tracker/bin/python data/scripts/extract_sequences.py \
  --input $INPUTS --output $OUTPUTS --input_fps 30 --output_fps 50 --headless > "$LOG" 2>&1
RC=$?
T1=$(date +%s)
echo "{\"host\": \"$(hostname)\", \"kind\": \"extract\", \"name\": \"pair3\", \"t0\": $T0, \"t1\": $T1, \"seconds\": $((T1 - T0)), \"rc\": $RC}" >> "$D/logs/seconds.jsonl"
echo "EXTRACT rc=$RC seconds=$((T1 - T0)) npz=$(ls "$OUT"/*.npz 2>/dev/null | wc -l)/20"
grep -a "\[MotionLoader\]\|Traceback\|Error" "$LOG" | cut -c1-200 | tail -n 24
[ -d "$OUT" ] && (cd "$OUT" && sha256sum *.npz > "$D/logs/npz.sha256")
df -h / | tail -1 | awk '{print "system disk free " $4}'; du -sh "$D/tmp" 2>/dev/null | cut -f1 | sed 's/^/Isaac tmp on the data disk: /'
echo "EXTRACT-DONE"
