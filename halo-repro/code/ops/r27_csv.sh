#!/bin/bash
# R27 (NPU-A host): the accepted candidates to tracker CSVs with the repository converter (NumPy only, in the
# halo-npu container) plus ops/r27_meta.py's record for the split. The chair of each episode is put on the sofa of
# labsofa.urdf and one second of seated hold is appended (30 fps). Safe to repeat: CSVs are overwritten.
#   r27_csv.sh          -> /data/halo/diag/r27/csv/*.csv, csv/manifest.json, /data/halo/diag/r27/meta_r27.json
R27=/data/halo/diag/r27
mkdir -p "$R27/csv" "$R27/log"
T0=$(date +%s)
docker exec -e PYTHONPATH=/data/halo/halo-repo/generator halo-npu bash -c "
  cd /data/halo/halo-repo/tracker && /data/halo/envs/gen-venv/bin/python data/scripts/datagen_to_csv.py \
    --specs /data/halo/data/motion/r27_cand --accepted_only --out $R27/csv 2>&1 | grep -v '^\[skip\]' | tail -n 5
  /data/halo/envs/gen-venv/bin/python /data/halo/ops/r27_meta.py /data/halo/data/motion/r27_cand $R27/meta_r27.json $R27/meta_rejected.json
"
echo "CSV-DONE $(date -Iseconds) seconds=$(( $(date +%s) - T0 )) csv=$(ls $R27/csv/*.csv 2>/dev/null | wc -l) size=$(du -sh $R27/csv | cut -f1)"
