#!/bin/bash
# R22 evaluator / reporter, inside the halo-npu container, one card. Same environment as the R19-R21
# evaluations.   r22_eval.sh CARD r22_eval.py|r22_report.py [arguments ...]
# Evaluation time is not part of the 32 card-hour generation cap; it is reported on its own.
cd /data/halo/halo-repo/generator || exit 1
export ASCEND_RT_VISIBLE_DEVICES="$1" PYTHONPATH=. HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
CARD=$1; TOOL=$2; shift 2
PY=/data/halo/envs/gen-venv/bin/python
T0=$(date +%s)
echo "R22-TOOL-START $TOOL card=$CARD $(date -Iseconds)"
"$PY" "/data/halo/ops/$TOOL" "$@"
RC=$?
echo "R22-TOOL-EXIT $TOOL rc=$RC card=$CARD seconds=$(( $(date +%s) - T0 ))"
exit $RC
