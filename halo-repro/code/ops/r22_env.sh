# Sourced by the R22 generation scripts. Production environment of the sit-trajectory generator
# (the one used for qual01-qual06), inside the halo-npu container, one card per process.
# $1 = physical card; the process sees it as npu:0.
export ASCEND_RT_VISIBLE_DEVICES="$1"
export CHECKPOINT_DIR=/tmp/kimodo_ckpt HALO_S3_ROOT=/data/halo/data
export HF_HOME=/data/halo/hf-cache HF_HUB_CACHE=/data/halo/hf-cache/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TEXT_ENCODERS_DIR=/data/halo/weights/encoders TEXT_ENCODER_MODE=local LOCAL_CACHE=true PYTHONUNBUFFERED=1
export TEXT_ENCODER_DEVICE=npu:0 PYTHONPATH=.
cd /data/halo/halo-repo/datagen || exit 1
mkdir -p /tmp/kimodo_ckpt
KSNAP=$(dirname "$(find /data/halo/hf-cache/hub/models--nvidia--Kimodo-G1-RP-v1/snapshots -name config.yaml | head -1)")
ln -sfn "$KSNAP" /tmp/kimodo_ckpt/Kimodo-G1-RP-v1
R22=/data/halo/diag/r22
mkdir -p "$R22" /data/halo/data/motion
