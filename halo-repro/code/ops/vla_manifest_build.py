"""Sample order and mirror flags of one training set, for generator/scripts/train.py --sample-manifest. CPU only.

  PYTHONPATH=<generator> python /data/halo/ops/vla_manifest_build.py OUT_JSON --dataset DIR --batch 16 --seed 42
                                      [--episodes 10000,11000,11001] [--mirror-tag TAG]

Every window of the listed episodes is one position: MotionDataset's sample index, i.e. every frame plus the
cold-start windows of each episode. The order is one seeded permutation of all positions, which then repeats
for as long as the update budget lasts. Written: ``ordered_keys`` (the keys in consumption order) and
``batches_local`` (what train.py reads: local dataset indices in that order), ``mirror_flags`` (R16's rule over
the order, one of every two positions, stored one flag per local index), and the composition by episode, by
window type and by the GT direction class of R22 on the nominal windows. The dataset is opened without
normalization and without loading frames.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("PYTHONPATH", "/data/halo/halo-repo/generator") if os.environ.get("PYTHONPATH") else "/data/halo/halo-repo/generator")

from data.dataset import MotionDataset  # noqa: E402
from data.mirror_augment import mirror_flags  # noqa: E402
from data.traj_extract import JOINT_KEY, extract_sample_trajectory_vectorized, sample_real_length  # noqa: E402

T, P = 150, 15
CLASSES = ("L_clear", "R_clear", "L_near", "R_near", "backward", "invalid")


def window_class(fwd, lat):
    if math.hypot(fwd, lat) < 0.10 or abs(lat) < 0.05:
        return "invalid"
    if fwd < 0:
        return "backward"
    return ("L" if lat > 0 else "R") + ("_clear" if abs(math.degrees(math.atan2(lat, fwd))) >= 15 else "_near")


def keys_sha(keys):
    return hashlib.sha256(json.dumps([list(k) for k in keys], separators=(",", ":")).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episodes", default=None, help="comma-separated episode ids (default: every episode of the dataset)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mirror-tag", default="halo-vla-mirror")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    ds = MotionDataset(data_dir=a.dataset, image_size=(224, 224), trajectory_length=T, normalize_motion=False,
                       cache_frames=False, fit_normalizer=False, prev_chunk_frames=P, cold_start_augment=True)
    wanted = None if a.episodes is None else [int(x) for x in a.episodes.split(",")]
    samples = [tuple(int(v) for v in s) for s in ds.samples]
    if wanted is not None:
        missing = sorted(set(wanted) - {s[0] for s in samples})
        assert not missing, f"episodes not in the dataset: {missing}"
        samples = [s for s in samples if s[0] in set(wanted)]
    n = len(samples)
    perm = [int(i) for i in np.random.default_rng(a.seed).permutation(n)]     # position p of the order holds local index perm[p]
    order = [samples[i] for i in perm]
    # train.py reads batches_local as LOCAL indices of the training Subset, in consumption order
    batches = [perm[i:min(i + a.batch, n)] for i in range(0, n, a.batch)]
    # the rule picks one of every two consecutive positions of the order; MirrorAugment reads one flag per local index
    flags_order = mirror_flags(n, a.seed, a.mirror_tag)
    flags = [0] * n
    for p, loc in enumerate(perm):
        flags[loc] = flags_order[p]
    assert sorted(i for b in batches for i in b) == list(range(n))
    by_ep, by_class, by_type, real_hist = {}, {c: 0 for c in CLASSES}, {"normal": 0, "cold_start": 0}, {"full_150": 0, "tail_padded": 0}
    cache = {}
    for ep, start, cold in order:
        by_ep[ep] = by_ep.get(ep, 0) + 1
        by_type["cold_start" if cold >= 0 else "normal"] += 1
        if ep not in cache:
            cache[ep] = ds._read_parquet(ds.local_dir / "data" / f"episode_{ep:06d}.parquet")
        data = cache[ep]
        real = sample_real_length(len(data[JOINT_KEY]), start, cold, T, P)
        real_hist["full_150" if real == T else "tail_padded"] += 1
        g = extract_sample_trajectory_vectorized(data, start, cold, T, P).numpy()[real - 1, 29:32]
        by_class[window_class(float(g[0]), float(g[1]))] += 1
    man = {"dataset_dir": os.path.abspath(a.dataset), "episodes": sorted(by_ep), "positions": n, "batch_size": a.batch,
           "batches": len(batches), "seed": a.seed, "note": a.note,
           "ordered_keys": [list(k) for k in order], "ordered_keys_sha256": keys_sha(order),
           "batches_local": batches, "mirror_flags": flags, "mirror_tag": a.mirror_tag,
           "conventions": {"ordered_keys": "one key per position of the order, in consumption order",
                           "batches_local": "local indices of the training Subset (MotionDataset.samples), in consumption order",
                           "mirror_flags": "one flag per local index; 1 = the mirrored view is used"},
           "mirror_flagged_positions": int(sum(flags)), "mirror_flags_sha256": hashlib.sha256(bytes(flags)).hexdigest(),
           "composition": {"by_episode": {str(k): v for k, v in sorted(by_ep.items())}, "by_type": by_type,
                           "by_gt_direction": by_class, "by_real_length": real_hist},
           "key_fields": ["episode_id", "start_frame", "cold_k"]}
    json.dump(man, open(a.out, "w"))
    c = man["composition"]
    print(f"{len(by_ep)} episodes, {n} positions, {len(batches)} batches of {a.batch}; mirrored {sum(flags)} ({100 * sum(flags) / n:.1f}%)")
    print("type:", c["by_type"], "| GT direction of the nominal windows:", c["by_gt_direction"], "| real length:", c["by_real_length"])
    print("ordered_keys sha256", man["ordered_keys_sha256"][:16], "| flags sha256", man["mirror_flags_sha256"][:16], "->", a.out)


if __name__ == "__main__":
    main()
