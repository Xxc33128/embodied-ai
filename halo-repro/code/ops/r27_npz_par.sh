#!/bin/bash
# R27 (a T4 host): the CSV -> NPZ conversion in NPROC shares side by side on the T4 (each about 2.4 GB at peak).
#   r27_npz_par.sh CSV_DIR NPZ_DIR [NPROC] [CHUNK]        background; progress in /data/halo/diag/r27/logs/npz_par.log
. /data/halo/ops/r27_t4_env.sh
CSVD=$1; NPZD=$2; NPROC=${3:-3}; CHUNK=${4:-100}
OTHERS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$OTHERS" -eq 0 ] || { echo "NPZ-PAR: $OTHERS compute process(es) already on the GPU, not started"; exit 3; }
mkdir -p "$R27/logs"
{
  echo "NPZ-PAR-T0 $(date -Iseconds) host=$(hostname) csv=$(ls "$CSVD"/*.csv 2>/dev/null | wc -l) have=$(ls "$NPZD"/*.npz 2>/dev/null | wc -l) nproc=$NPROC chunk=$CHUNK"
  for P in $(seq 0 $((NPROC - 1))); do
    bash /data/halo/ops/r27_npz_part.sh "$CSVD" "$NPZD" "$P" "$NPROC" "$CHUNK" &
  done
  wait
  echo "NPZ-PAR-DONE $(date -Iseconds) host=$(hostname) npz=$(ls "$NPZD"/*.npz 2>/dev/null | wc -l) csv=$(ls "$CSVD"/*.csv 2>/dev/null | wc -l)"
} >> "$R27/logs/npz_par_$(date +%m%d_%H%M%S).log" 2>&1 &
echo "NPZ-PAR started in the background on $(hostname): nproc=$NPROC chunk=$CHUNK dir=$NPZD log=$R27/logs/npz_par_*"
