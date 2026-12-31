#!/bin/bash
# R27, on GPU-B: unpack what r27_gpu_b_pull.sh fetched and verified (it refuses to run otherwise), then report.
# The conda environment goes to the path it had on GPU-A (/data/envs/halo-tracker): its scripts name that path.
set -e
X=/data/halo/diag/r27/xfer
cd "$X"
grep -q "PULL-DONE .* rc=0" pull.log || { echo "pull.log does not show a verified pull:"; cat pull.log; exit 1; }
[ -d /data/envs/halo-tracker ] && { echo "/data/envs/halo-tracker exists already"; exit 1; }
[ -d /data/halo/halo-repo ] && { echo "/data/halo/halo-repo exists already"; exit 1; }
mkdir -p /data/envs /data/halo/diag/r27/tmp /data/halo/diag/r27/logs
echo "EXTRACT-T0 $(date -Iseconds) host=$(hostname)"
tar -xf env.tar -C /data            # entries are envs/halo-tracker/... (packed relative to /data)
tar -xf repo.tar -C /data/halo
tar -xf test.tar -C /data/halo
echo "EXTRACT-DONE $(date -Iseconds)"
du -sh /data/envs/halo-tracker /data/halo/halo-repo /data/halo/ops
ls /data/halo/diag/r27/conv_test/npz | wc -l
/data/envs/halo-tracker/bin/python -c "import torch, isaacsim, isaaclab, rsl_rl, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'isaacsim', isaacsim.__version__, 'isaaclab', isaaclab.__version__, 'rsl_rl', rsl_rl.__version__, 'numpy', numpy.__version__)"
df -h / /data | tail -2
