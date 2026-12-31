"""Fast-path launcher of the sit-trajectory generator (R22 second batch).

The production script, unchanged, with PyTorch's fused transformer-encoder fast path switched off
before the model is built. On torch_npu that fused op (aten::_transformer_encoder_layer_fwd) is not
supported, so every encoder layer of the Kimodo denoiser fell back to one CPU core: the card sat idle
and a batch-16 denoising step took about 300 s. With the fast path off the denoiser runs on the NPU,
about 3 s per step. The output is not bitwise equal to the production path (other kernels); on the 12
historical ids of qual01-qual06 the formal gate gave the same verdict 12 times out of 12 with the same
blocking items (ops/perf_eq_report.py).

Started with the production environment (ops/r22_env.sh: cwd datagen, PYTHONPATH=.):
    python /data/halo/ops/fast/motion_gen/generate_sit_traj.py <the generator's arguments>
"""
import os
import runpy
import sys

import torch

torch.backends.mha.set_fastpath_enabled(False)
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if p and os.path.abspath(p) != _here]      # nothing of ours on the import path
runpy.run_path("/data/halo/halo-repo/datagen/motion_gen/generate_sit_traj.py", run_name="__main__")
