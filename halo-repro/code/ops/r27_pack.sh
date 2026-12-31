#!/bin/bash
# R27: pack GPU-A's tracker environment for GPU-B (which has no Isaac environment and no copy of the repository)
# into /data/halo/diag/r27/xfer and start a temporary read-only HTTP server there, bound to GPU-A's LAN address,
# so GPU-B can pull the files over the LAN. The server stops itself after 6 hours; stop it earlier with
#   pkill -f "http.server 18765"        (it is the only process with that command line on GPU-A)
#   env.tar    /data/envs/halo-tracker, the conda environment as it is (its scripts name that absolute path, so
#              GPU-B extracts it to the same path)
#   repo.tar   repository parts Isaac needs at run time (tracker/training without its logs, data scripts, assets)
#   test.tar   c1000 checkpoint and the 38 converted sample clips, for the parity test on GPU-B
set -e
cd /data/halo
X=/data/halo/diag/r27/xfer
mkdir -p "$X"
[ -s "$X/env.tar" ] || tar -cf "$X/env.tar" -C /data/envs halo-tracker
tar -cf "$X/repo.tar" --exclude='__pycache__' --exclude='*.pyc' --exclude='halo-repo/tracker/logs' \
    halo-repo/tracker/training halo-repo/tracker/data/scripts halo-repo/tracker/data/g1_processed/robot-terrain \
    halo-repo/tracker/README.md halo-repo/assets/objects halo-repo/assets/robots ops
tar -cf "$X/test.tar" diag/r27/conv_test/npz diag/r27/test \
    halo-repo/tracker/logs/rsl_rl/motion_tracking_scene_prerl/2026-11-20_10-19-06_labsofa_c1000/model_499.pt
( cd "$X" && rm -f SHA256SUMS && sha256sum env.tar repo.tar test.tar > SHA256SUMS )
echo "TARS-DONE $(date -Iseconds)"
ls -la "$X"
IP=$(hostname -I | awk '{print $1}')
cd "$X" && nohup timeout 21600 python3 -m http.server 18765 --bind "$IP" </dev/null > "$X/http.log" 2>&1 &
sleep 2
echo "HTTP-UP $(date -Iseconds) port=18765 files=$(ls "$X" | tr '\n' ' ')"
