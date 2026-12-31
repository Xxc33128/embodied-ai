#!/usr/bin/env python3
"""The control of a split evaluation (2026-12-08; ops/sync5k_final.sh; inside the container, it needs torch).

  python /data/halo/ops/sync5k_final_control.py EVAL_TREE CONTROL_TREE NAME [NAME ...] EPISODE

For every NAME: the predictions of EPISODE under CONTROL_TREE/NAME/EPISODE (made by a process that evaluated that clip
alone) against the same files under EVAL_TREE/NAME/EPISODE (made by the process that evaluated its piece of the set):
same file names, and pred, gt and noise equal bit for bit. Writes CONTROL_TREE/control.json.
"""
import glob
import json
import os
import sys

import torch

main, ctrl, names, ep = sys.argv[1], sys.argv[2], sys.argv[3:-1], sys.argv[-1]
res = {}
for n in names:
    a = sorted(glob.glob(f"{main}/{n}/{ep}/natural__*.pt")); b = sorted(glob.glob(f"{ctrl}/{n}/{ep}/natural__*.pt"))
    same = bool(a) and [os.path.basename(x) for x in a] == [os.path.basename(x) for x in b]
    for x, y in zip(a, b):
        p, q = torch.load(x, weights_only=False), torch.load(y, weights_only=False)
        same = same and all(torch.equal(p[k], q[k]) for k in ("pred", "gt", "noise"))
    res[n] = {"episode": int(ep), "files": len(a), "control_files": len(b), "same": same}
    print(f"CONTROL {n}: episode {ep}, {len(a)} files against {len(b)}: {'the same bit for bit' if same else 'DIFFERENT'}")
json.dump(res, open(f"{ctrl}/control.json", "w"), indent=1)
sys.exit(0 if all(v["same"] for v in res.values()) else 1)
