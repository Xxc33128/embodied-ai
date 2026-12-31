"""VLA data-scale wave: the nested training subsets of the rendered episodes (CPU only; inside the halo-npu container
with the generator's python, because the completeness check reads the frame tensor and the parquet).

  docker exec halo-npu /data/halo/envs/gen-venv/bin/python /data/halo/ops/vla_scale_subsets.py

An episode counts as usable when the generator accepted it, the on-disk re-check passed, its render holds the
frame tensor and the parquet, and the render is complete: at least one frame per trajectory frame and a parquet as
long as the episode's stated length. The loader indexes the frames by trajectory frame, so a shorter render is a
certain crash (four renders of 2026-12-02 held 12 to 154 frames for 199 to 247 trajectory frames and stopped the
1,000-episode arms at their first sample of such an episode). The ids are sorted, permuted with seed 42, and taken
in that order: the first 100 form the 100-episode set, the first 1,000 the 1,000-episode set, all of them the
largest set (so each smaller set lies inside every larger one). Episodes with an incomplete render are dropped
from the order after the permutation, which keeps the sets prefixes and the 100-episode set unchanged when such an
episode is found. Writes the source lists ops/vla_merge.py reads, and the planned composition of each set from the
scenario scan.
"""
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, "/data/halo/halo-repo/generator")

from data.dataset import read_episode_parquet  # noqa: E402
from data.traj_extract import JOINT_KEY  # noqa: E402

V = "/data/halo/diag/vla"
R = "/data/halo/data/renders/vla5k"
SIZES = (100, 1000, 5000)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def refusal(g):
    """Why episode g is not usable, or None. The checks run in order, cheapest first."""
    ds = f"{R}/ep_{g}/dataset"
    frames_path = f"{ds}/frames/observation.images.fpv_cam/episode_{g:06d}.pt"
    parquet_path = f"{ds}/data/episode_{g:06d}.parquet"
    if not (os.path.isfile(frames_path) and os.path.isfile(parquet_path)):
        return "render incomplete"
    rc = f"{V}/post/recheck_{g}.json"
    if not os.path.isfile(rc):
        return "no re-check"
    rows = [r for r in load_json(rc) if r.get("id") == g]
    if not (rows and rows[0].get("generator_accepted") and rows[0].get("recheck_passed")):
        return "re-check refused"
    with open(f"{ds}/meta/episodes.jsonl") as f:
        meta = json.loads(f.readline())
    e, length = int(meta["episode_index"]), int(meta["length"])
    frames = torch.load(f"{ds}/frames/observation.images.fpv_cam/episode_{e:06d}.pt", map_location="cpu",
                        weights_only=True, mmap=True).shape[0]
    if frames < length:
        return f"frames shorter than trajectory ({frames} < {length})"
    if len(read_episode_parquet(f"{ds}/data/episode_{e:06d}.parquet")[JOINT_KEY]) != length:
        return f"parquet shorter than the stated length ({length})"
    return None


def main():
    scan = {}
    for f in sorted(os.listdir(f"{V}/scan")):
        if f.startswith("candidate_scan_") and f.endswith(".json"):
            for r in load_json(f"{V}/scan/{f}"):
                if "error" not in r:
                    scan[r["gid"]] = r
    eps = sorted(int(d[3:]) for d in os.listdir(R) if d.startswith("ep_"))
    with ThreadPoolExecutor(32) as pool:          # every check waits on the network disk: one thread per episode in flight
        reasons = dict(zip(eps, pool.map(refusal, eps)))
    # The order is the permutation of every episode that holds a render and passed the re-check (4,925 on 2026-12-02,
    # the list of the first run); episodes with an incomplete render are dropped from that order, so each set is still
    # a prefix of it and the 100-episode set is the one of the first run.
    held = [g for g in eps if reasons.get(g) is None or reasons[g].startswith(("frames", "parquet"))]
    order = [g for g in (held[i] for i in np.random.default_rng(42).permutation(len(held))) if reasons.get(g) is None]
    usable, why, refused = order, Counter(), {}
    for g, reason in reasons.items():
        if reason is not None:
            kind = reason.split(" (")[0]
            why[kind] += 1
            refused.setdefault(kind, []).append({"gid": g, "detail": reason})

    cls = lambda g: scan[g]["first_class"] if g in scan else "unknown"
    side = lambda g: "L" if cls(g).startswith("L") else "R" if cls(g).startswith("R") else "invalid"
    out = {"usable": len(usable), "refused_or_incomplete": dict(why), "refused": refused, "permutation_size": len(held),
           "order_sha_rule": "sorted ids holding a render that passed the re-check, numpy default_rng(42).permutation, then the incomplete renders dropped",
           "sets": {}}
    os.makedirs(f"{V}/scale", exist_ok=True)
    for size in SIZES:
        ids = order[:size]
        out["sets"][str(size)] = {"episodes": len(ids), "complete": len(ids) == size, "first": ids[:3], "last": ids[-3:],
                                  "planned_first_window": dict(Counter(side(g) for g in ids)),
                                  "planned_class": dict(Counter(cls(g) for g in ids))}
        with open(f"{V}/scale/sources_d{size}.txt", "w") as f:
            f.write("".join(f"{R}/ep_{g}/dataset\n" for g in ids))
    json.dump({"usable": len(usable), "sets": {k: v["episodes"] for k, v in out["sets"].items()}, "ids": {str(s): order[:s] for s in SIZES}, "order": order},
              open(f"{V}/scale/subsets.json", "w"))
    json.dump(out, open(f"{V}/scale/subsets_summary.json", "w"), indent=1)
    print(f"usable episodes {len(usable)}; refused or incomplete {dict(why)}")
    for kind, rows in refused.items():
        if kind.startswith(("frames", "parquet")):
            for r in rows:
                print(f"  refused: gid {r['gid']} {r['detail']}")
    for s in SIZES:
        x = out["sets"][str(s)]
        print(f"  d{s}: {x['episodes']} episodes (complete: {x['complete']}) planned first window {x['planned_first_window']} classes {x['planned_class']}")


if __name__ == "__main__":
    main()
