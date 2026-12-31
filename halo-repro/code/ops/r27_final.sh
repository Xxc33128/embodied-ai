#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# R27 final acceptance on GPU-A (the driver calls it after STOP):    r27_final.sh      env RUN=r27_main_s42
. /data/halo/ops/r27_t4_env.sh
RUN=${RUN:-r27_main_s42}; DATA=${DATA:-/data/halo/data/r27}; OUT=$R27/final
IP2=$(cat "$R27/${GPU_B}_addr" 2>/dev/null)
mkdir -p "$OUT"
[ -n "$IP2" ] && curl -s -m 30 -o "$OUT/seconds_${GPU_B}.jsonl" "http://$IP2:18766/seconds.jsonl"
echo "FINAL-T0 $(date -Iseconds) run=$RUN"
"$PY" /data/halo/ops/r27_final.py --run "$RUN" --trk "$TRK" --data "$DATA" --out "$OUT" --job_base 5000 2>&1 | tee -a "$OUT/final.log"
echo "FINAL-DONE $(date -Iseconds)"
