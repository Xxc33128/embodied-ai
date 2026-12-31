#!/bin/bash
# R27 (a T4 host): start one more share of the CSV -> NPZ conversion as soon as no converter runs on this host any
# more.   nohup r27_npz_chain.sh PART NPROC > log 2>&1 &
R27=${R27:-/data/halo/diag/r27}
while pgrep -f "extract_sequence[s]" > /dev/null; do sleep 10; done
exec bash /data/halo/ops/r27_npz_part.sh "$R27/csv" "$R27/npz" "$1" "$2" 200
