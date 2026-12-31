#!/bin/bash
. "$(dirname "${BASH_SOURCE[0]}")/host_roles.sh"   # role names of the machines: code/README.md
# Second trajectory batch, after the fix-up drive: audit both drives, re-check the accepted episodes on disk, then
# build the motion pool of the re-render (host side of NPU-A, 2026-12-02).   vla2_after_gen.sh [RUN_DIR]
# Waits (up to two hours) for the GEN-DONE marker of both drives first. The 64 motions of the test pass are excluded
# from the pool: they count toward the quota of their rooms through the test renders (ops/vla2_farm.py).
R=${1:-/data/halo/diag/vla2/run5k}; mkdir -p $R
for i in $(seq 1 480); do [ -e /data/halo/diag/vla2/$NPU_A/GEN-DONE ] && [ -e /data/halo/diag/vla2/$NPU_B/GEN-DONE ] && break; sleep 15; done
[ -e /data/halo/diag/vla2/$NPU_A/GEN-DONE ] && [ -e /data/halo/diag/vla2/$NPU_B/GEN-DONE ] || { echo "drives not done after two hours"; exit 1; }
echo "$(date -Iseconds) drives done: $(cut -c1-110 /data/halo/diag/vla2/$NPU_A/GEN-DONE) | $(cut -c1-110 /data/halo/diag/vla2/$NPU_B/GEN-DONE)"
python3 /data/halo/ops/vla2_gen_audit3.py /data/halo/diag/vla2/$NPU_A 2
python3 /data/halo/ops/vla2_gen_audit3.py /data/halo/diag/vla2/$NPU_B 2
bash /data/halo/ops/vla2_gen_audit.sh
cat /data/halo/diag/vla2/test/gids_[0-7].txt > $R/exclude.txt
echo "$(date -Iseconds) re-check of the accepted episodes (32 processes)"
bash /data/halo/ops/vla2_recheck.sh 32
python3 /data/halo/ops/vla2_pool.py $R
echo "$(date -Iseconds) AFTER-GEN-DONE"
