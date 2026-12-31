"""R27: write GPU-B's half of a replay job (the JSON GPU-A publishes for its worker).

    python r27_eval_job.py DEV_LIST EVAL_N JOB_N CHECKPOINT_NAME SHA256 TAG OUT_JSON
"""
import os as _os
GPU_A = _os.environ.get("GPU_A", "gpu-a")   # role names of the two T4 hosts: code/README.md
GPU_B = _os.environ.get("GPU_B", "gpu-b")
import json
import os
import sys

dev_list, n_eval, job_n, ckpt, sha, tag, out = sys.argv[1:8]
r27 = os.environ.get("R27", "/data/halo/diag/r27")
clips = [line.strip() for line in open(dev_list) if line.strip()][: int(n_eval)]
half = len(clips) - len(clips) // 2
json.dump({"n": int(job_n), "kind": "eval", "eval_ckpt": ckpt, "eval_sha": sha,
           "eval_out": f"{r27}/eval/{tag}_{GPU_B}", "eval_clips": clips[half:]},
          open(out, "w"), indent=0)
