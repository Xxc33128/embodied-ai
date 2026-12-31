#!/bin/bash
# Playback demo renders, all items of a selection (2026-12-09): inside the halo-npu container, CPU only.
# One render process an item, at most PAR at a time (one item is about 230 s on one core). Logs in OUT_DIR/logs/:
# <index>.log an item with a PLAYBACK-OK line, run.log this script's own (it ends with ALL-DONE).
#   vla_playback_run.sh SELECTION.json OUT_DIR [PAR] [EXTRA ARGS of ops/vla_playback.py]
SEL=$1; OUT=$2; PAR=${3:-10}; shift 3
export MUJOCO_GL=osmesa PYTHONUNBUFFERED=1
# one render is about one core; without these limits the numeric libraries of every worker start one thread per core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1 LP_NUM_THREADS=1
mkdir -p "$OUT/logs"; cd /data/halo/halo-repo/datagen || exit 1
echo "START $(date '+%m-%d %H:%M:%S') selection=$SEL out=$OUT par=$PAR extra=$*"
N=$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$SEL")
for i in $(seq 0 $((N - 1))); do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 3; done
  python /data/halo/ops/vla_playback.py --sel "$SEL" --out "$OUT" --index "$i" "$@" </dev/null > "$OUT/logs/$(printf %03d "$i").log" 2>&1 &
done
wait
echo "ALL-DONE $(date '+%m-%d %H:%M:%S') items=$N ok=$(grep -l -s "PLAYBACK-OK" "$OUT"/logs/[0-9]*.log | wc -l) records=$(ls "$OUT"/*/record.json 2>/dev/null | wc -l)"
