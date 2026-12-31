#!/usr/bin/env bash
# The frozen HALO generator training recipe (R21 sign-off, 2026-11-26): default for the next stage.
#
# Three training sources (10000 / 11000 / 11001), the R16 frozen mirror views on the 428-key R15
# uniform order, batch 16, tail-copy loss weight 0, 60 epochs over that order = 1,620 updates and
# 25,680 exposures, the original 2,000-step cosine schedule (final LR about 9.56e-5), the last
# 12-sample batch of every pass kept. The five weights trained this way are
#   h3_m_t0_s42 bf5f77e0389aecbd5146509292b65622eefff1ce53088bd883e2a2be2f226893
#   h3_m_t0_s43 ae8ec2021f4bf96789e684e88c9abe9cbff79338f94dfac3f1ea00963af9c751
#   h3_m_t0_s44 e966a4b8c5eb3dfa120647c3e7d90c20c41b45901ad1da283168d8a9123ba339
#   h3_m_t0_s45 ff6d006b978bb7134510297fbbd4e5ff9f19919fd3c1435d803df1b0eb58cd05
#   h3_m_t0_s46 cc477300353caaa10a3a9c27e1c616d99fa9743a7dadbc4b9ba002515da22a3e
# Usage (inside the halo-npu container, repo generator/ on PYTHONPATH), one card per run:
#   ASCEND_RT_VISIBLE_DEVICES=<card> bash ops/r22_recipe/train_r21_recipe.sh <seed> <checkpoint_dir>
# $1 = training seed (default 42), $2 = checkpoint directory (default /data/halo/diag/r22/recipe_s<seed>)
SEED=${1:-42}
CKPT=${2:-/data/halo/diag/r22/recipe_s${SEED}}
CFG=$(mktemp /tmp/r21_recipe_s${SEED}_XXXXXX.yaml)
sed -e "s/^seed: 42$/seed: ${SEED}/" -e "s#^  checkpoint_dir: .*#  checkpoint_dir: \"${CKPT}\"#" \
    "$(dirname "$0")/r21_recipe.yaml" > "$CFG"
cd /data/halo/halo-repo/generator || exit 1
export PYTHONPATH=. HF_HOME=/data/halo/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/data/halo/envs/gen-venv/bin/python scripts/train.py --config "$CFG" --device npu:0 \
    --train-episodes 10000,11000,11001 --val-episodes "" --eval-every 0 \
    --r16-fx /data/halo/diag/r16_mirror_fx --r16-view mirrored \
    --r15-uniform-manifest /data/halo/diag/r15_sw/manifest_uniform.json --r16-batch-size 16 \
    --arm "h3_m_t0_s${SEED}" --tail-loss-weight 0 --checkpoint-dir "$CKPT"
rc=$?
rm -f "$CFG"
exit $rc
