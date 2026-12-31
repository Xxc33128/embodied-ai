#!/bin/bash
# Pairing test (2026-12-09): the close-up room renders ("zoom") of the tracker's execution, all items of plan.json,
# container, CPU only. One python process an item (about 1.5 s a frame with thirty together), at most PAR at a time.
#   bash pair3_room_zoom_run.sh WORK_DIR [PAR]   (WORK_DIR holds plan.json from "pair3_room.py build")
# Logs in WORK_DIR/logs_zoom/: <index>.log an item with a ROOM-OK line, run.log this script's own (ends with ALL-DONE).
WORK=$1; PAR=${2:-10}
export MUJOCO_GL=osmesa PYTHONUNBUFFERED=1
# one render is about one core; without these limits the numeric libraries of every worker start one thread per core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM=1 LP_NUM_THREADS=1
mkdir -p "$WORK/logs_zoom" || exit 1
cd /data/halo/halo-repo/datagen || exit 1
echo "START $(date '+%m-%d %H:%M:%S') work=$WORK par=$PAR"
N=$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))['items']))" "$WORK/plan.json")
for i in $(seq 0 $((N - 1))); do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 2; done
  python /data/halo/ops/pair3_room.py zoom --out "$WORK" --index "$i" </dev/null > "$WORK/logs_zoom/$(printf %03d "$i").log" 2>&1 &
done
wait
echo "ALL-DONE $(date '+%m-%d %H:%M:%S') items=$N ok=$(grep -l -s "ROOM-OK" "$WORK"/logs_zoom/[0-9]*.log | wc -l) records=$(ls "$WORK"/zoom/*/record.json 2>/dev/null | wc -l)"
