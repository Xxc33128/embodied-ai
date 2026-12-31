#!/usr/bin/env bash
# HALO tracker env installer v2 — GPU-A, /data disk.
# v2: conda via TUNA mirror (repo.anaconda.com flaky), retries, full run incl. halo_tracker + list_envs.
set -o pipefail
{
date
echo "== apt deps (Isaac Sim renderer libs) =="
apt-get install -y libgl1 libglu1-mesa libxt6
echo "== conda env (TUNA mirror, retry x3) =="
source /data/miniconda3/etc/profile.d/conda.sh
for i in 1 2 3; do
  conda create -y -p /data/envs/halo-tracker \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/ \
    --override-channels python=3.11 && break
  echo "conda create attempt $i failed; retrying after 10s"; sleep 10
done
conda activate /data/envs/halo-tracker
python --version || { echo "FATAL: env not created"; exit 1; }
echo "== torch 2.7.0 cu128 =="
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
echo "== flatdict prereq (needs pkg_resources) =="
pip install "setuptools<80" wheel
pip install --no-build-isolation flatdict==4.0.1
echo "== isaacsim 5.1.0 + isaaclab 2.3.2 (long: extscache) =="
pip install "isaacsim[all,extscache]==5.1.0" "isaaclab[isaacsim,all]==2.3.2" --extra-index-url https://pypi.nvidia.com
echo "== rsl-rl 5.5 + pyarrow (isaaclab version-conflict warning expected) =="
pip install "rsl-rl-lib>=5.5.1,<5.6" pyarrow
echo "== halo_tracker extension =="
cd /data/halo/halo-repo/tracker || exit 1
pip install -e training/source/halo_tracker
echo "== list_envs (first isaacsim boot, slow) =="
export OMNI_KIT_ACCEPT_EULA=YES
python training/scripts/list_envs.py 2>&1 | grep -i -E "halo|error" | head -20
echo "== DONE-PART1 =="
date
} >> /data/halo/logs/install_tracker.log 2>&1
