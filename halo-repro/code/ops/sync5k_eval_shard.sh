#!/bin/bash
# One piece of an evaluation, INSIDE the halo-npu container (2026-12-08; started by ops/sync5k_final.sh with docker exec -d,
# so it survives a lost link of the operator's machine and the host's process daemon):
#   sync5k_eval_shard.sh LOG RC_FILE SOURCES_FILE --manifest MAN --out OUT --weights NAME=CHECKPOINT
# runs ops/vla_eval.py (the formal evaluation entry, unchanged) over the clips listed in SOURCES_FILE (one episode id a
# line), its output into LOG and its exit status into RC_FILE. Several pieces may write into one --out tree at the same
# time: a piece makes the episode directories of its own clips only, and the DONE and preflight files, which every piece
# writes for its own part, are replaced by ops/sync5k_final.sh once all the pieces are done. A prediction's noise is
# noise_for(seed, start, episode) (ops/r22_eval.py): it does not depend on which other clips the process evaluates.
LOG=$1; RC=$2; SRC=$3; shift 3
cd /data/halo/halo-repo/generator || exit 2
export PYTHONPATH=. HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
/data/halo/envs/gen-venv/bin/python /data/halo/ops/vla_eval.py "$@" --sources $(tr '\n' ' ' < "$SRC") > "$LOG" 2>&1
echo $? > "$RC"
