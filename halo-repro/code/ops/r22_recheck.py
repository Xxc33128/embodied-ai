"""R22 on-disk re-check: the formal gate (motion_check, tier industry, MuJoCo) once more on the file
that was actually written, for every episode of the batch that has one.

  r22_recheck.py GID=EPISODE_DIR [GID=EPISODE_DIR ...] [--out=PATH]   (inside the halo-npu container)

Prints, by id order, the generator's verdict and the verdict on the saved g1_qpos.npy (float32 on
disk; the generator checked the array before the cast). A source enters the evaluation only if the
generator accepted it and the re-check accepts it too. The episodes are only read; the result rows
are merged by id into /data/halo/diag/r22/recheck.json.
"""
import json
import os
import sys
import time

REPO = "/data/halo/halo-repo" if os.path.isdir("/data/halo/halo-repo/datagen") else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/datagen")

import numpy as np

from motion_gen.check_worker import check_one


def main():
    rows = []
    default_out = "/data/halo/diag/r22/recheck.json"
    out_path = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--out=")), default_out)
    for arg in sorted((x for x in sys.argv[1:] if not x.startswith("--")), key=lambda x: int(x.split("=")[0])):
        gid, ep_dir = int(arg.split("=")[0]), arg.split("=", 1)[1]
        files = {f: os.path.getsize(os.path.join(ep_dir, f)) for f in ("g1_qpos.npy", "meta.json", "episode_spec.json", "plan.npy")
                 if os.path.isfile(os.path.join(ep_dir, f))}
        if "g1_qpos.npy" not in files or "meta.json" not in files:
            rows.append({"id": gid, "episode_dir": ep_dir, "present": False, "files": files})
            print(f"ep{gid}: no episode written under {ep_dir}")
            continue
        q = np.load(os.path.join(ep_dir, "g1_qpos.npy"))
        m = json.load(open(os.path.join(ep_dir, "meta.json")))
        t0 = time.time()
        rep = check_one((0, q, m["phases"], m.get("tier") or "industry"))
        row = {"id": gid, "episode_dir": ep_dir, "present": True, "files": files, "shape": list(q.shape), "dtype": str(q.dtype),
               "frames_meta": m.get("total_frames"), "generator_accepted": bool(m.get("final_gen_accepted")),
               "generator_blocking": m.get("kept_blocking"), "generator_score": m.get("kept_score"), "rounds_used": m.get("rounds_used"),
               "recheck_passed": rep["passed"], "recheck_blocking": rep["blocking"], "recheck_score": rep["score"],
               "recheck_seconds": round(time.time() - t0, 1), "steps": [m.get("steps"), m.get("turn_steps"), m.get("sit_steps")]}
        rows.append(row)
        print(f"ep{gid}: frames {q.shape[0]} {q.dtype} (meta {m.get('total_frames')}) rounds={m.get('rounds_used')} "
              f"steps={row['steps']} | generator accepted={row['generator_accepted']} blocking={row['generator_blocking']} "
              f"score={row['generator_score']} | re-check passed={rep['passed']} blocking={rep['blocking']} "
              f"score={rep['score']:.4f} ({row['recheck_seconds']}s) -> {ep_dir}", flush=True)
    path = out_path                                          # merged by id: ids may be re-checked as they finish
    if os.path.isdir(os.path.dirname(path)):
        try:
            known = {r["id"]: r for r in json.load(open(path))}
        except (OSError, ValueError):
            known = {}
        known.update({r["id"]: r for r in rows})
        json.dump([known[k] for k in sorted(known)], open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
