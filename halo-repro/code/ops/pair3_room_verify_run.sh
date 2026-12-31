#!/bin/bash
# Pairing test (2026-12-09): "pair3_room.py verify" (the first-frame check and the frame count) over every close-up
# render of plan.json,
# Container, CPU only. One python process an item (about 15 seconds), at most PAR at a time.
#   bash pair3_room_verify_run.sh WORK_DIR [PAR]  (WORK_DIR holds plan.json from "pair3_room.py build")
# Logs in WORK_DIR/logs_verify/: <index>.log an item with a VERIFY-OK line, run.log this script's own (ends with ALL-DONE).
WORK=$1; PAR=${2:-10}
export MUJOCO_GL=osmesa PYTHONUNBUFFERED=1
# one render is about one core; without these limits the numeric libraries of every worker start one thread per core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1 LP_NUM_THREADS=1
mkdir -p "$WORK/logs_verify" || exit 1
cd /data/halo/halo-repo/datagen || exit 1
echo "START $(date '+%m-%d %H:%M:%S') work=$WORK par=$PAR"
N=$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))['items']))" "$WORK/plan.json")
for i in $(seq 0 $((N - 1))); do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 2; done
  python /data/halo/ops/pair3_room.py verify --out "$WORK" --index "$i" </dev/null > "$WORK/logs_verify/$(printf %03d "$i").log" 2>&1 &
done
wait
echo "ALL-DONE $(date '+%m-%d %H:%M:%S') items=$N ok=$(grep -l -s "VERIFY-OK" "$WORK"/logs_verify/[0-9]*.log | wc -l) records=$(ls "$WORK"/zoom/*/record.json 2>/dev/null | wc -l)"
