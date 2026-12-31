#!/usr/bin/env python3
"""R27: split the converted clips into the training, development and held-out sets, by complete source.

    python r27_split.py --npz DIR --meta META_JSON --out /data/halo/data/r27 [--seed 2700] [--n_eval 100]

A clip counts when its gate record says accepted AND its NPZ exists and reads back well (50 fps, finite, the frame
count the converter owes for its CSV length, standing at the first frame and low at the last). The accepted ids are
sorted and shuffled with the seed; the first n_eval go to the held-out set ("test"), the next n_eval to the
development set ("dev"), the rest to training in leaf directories of at most 1,000 clips (train_p0, train_p1, ...)
because the loader caps a leaf folder there. Links, not copies: every set directory holds symlinks into --npz.
Writes: split.json (ids per set, the checks, the coverage of each set), dev_list.txt, test_list.txt (absolute
paths), phases.json ({clip basename: {walk_end, turn_end, sit_end}} in 50 Hz frames of the clip, from the 30 Hz
phase ends of the gate record: frame = index * 5 / 3).
"""
import argparse
import json
import os
import random

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--meta", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=2700)
ap.add_argument("--n_eval", type=int, default=100)
ap.add_argument("--leaf", type=int, default=1000)
ap.add_argument("--tag", default="labsofa_datagen_episode_")
a = ap.parse_args()

meta = json.load(open(a.meta))
files = {int(p[len(a.tag):-4]): os.path.join(a.npz, p) for p in sorted(os.listdir(a.npz)) if p.endswith(".npz")}
ids, rejected_check, stats = [], [], {"root_z_first": [], "root_z_last": [], "frames50": [], "frames30": []}
for gid in sorted(files):
    why = []
    m = meta.get(str(gid))
    if m is None:
        why.append("not accepted in the gate record")
    p = files[gid]
    try:
        z = np.load(p, allow_pickle=True)
        n = int(z["joint_pos"].shape[0])
        if int(z["fps"]) != 50:
            why.append(f"fps {int(z['fps'])}")
        for k in ("joint_pos", "body_pos_w", "root_pos", "root_quat", "joint_vel"):
            if not np.isfinite(z[k]).all():
                why.append(f"{k} not finite")
        w, t, s = m["phases30"] if m else [0, 0, 0]
        expect = (s + 30 - 1) * 5 / 3 if m else 0
        if m and abs(n - expect) > 1.01:
            why.append(f"frames {n} vs {expect:.1f}")
        z0, z1 = float(z["root_pos"][0, 2]), float(z["root_pos"][-1, 2])
        if z0 < 0.55:
            why.append(f"starts low (root z {z0:.2f})")
        if z1 > 0.62:
            why.append(f"ends high (root z {z1:.2f})")
        if m:
            stats["root_z_first"].append(z0)
            stats["root_z_last"].append(z1)
            stats["frames50"].append(n)
            stats["frames30"].append(s)
    except Exception as e:
        why.append(repr(e)[:80])
    (rejected_check if why else ids).append((gid, why) if why else gid)
print(f"[split] {len(files)} NPZ on disk, {len(ids)} count, {len(rejected_check)} not: {rejected_check[:10]}")

order = list(ids)
random.Random(a.seed).shuffle(order)
test, dev, train = order[: a.n_eval], order[a.n_eval : 2 * a.n_eval], order[2 * a.n_eval :]
for d in ("test", "dev"):
    os.makedirs(f"{a.out}/{d}", exist_ok=True)
for p in os.listdir(a.out):
    if p.startswith("train_p"):
        for l in os.listdir(f"{a.out}/{p}"):
            os.unlink(f"{a.out}/{p}/{l}")
        os.rmdir(f"{a.out}/{p}")
leaves = [train[i : i + a.leaf] for i in range(0, len(train), a.leaf)]
sets = {"test": ("test", test), "dev": ("dev", dev)}
for k, chunk in enumerate(leaves):
    sets[f"train_p{k}"] = (f"train_p{k}", chunk)


def hist(v, edges, fmt="{:.0f}"):
    return {(fmt.format(x) + ".." + fmt.format(y)): int(sum(1 for q in v if x <= q < y)) for x, y in zip(edges[:-1], edges[1:])}


def coverage(gids):
    ms = [meta[str(g)] for g in gids if str(g) in meta]
    turn = [m["pelvis_turn_deg"] for m in ms]
    return {"clips": len(gids), "spawn_distance_m": hist([m["spawn_distance_m"] for m in ms], [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], "{:.1f}"),
            "spawn_heading_deg": hist([m["spawn_heading_deg"] for m in ms], [-180, -70, -35, 0, 35, 70, 180]),
            "pelvis_turn_deg": hist(turn, [-200, -135, -90, -45, -15, 15, 45, 90, 135, 200]),
            "turn_side": {"left(>+15deg)": sum(1 for x in turn if x > 15), "right(<-15deg)": sum(1 for x in turn if x < -15),
                          "under_15deg": sum(1 for x in turn if abs(x) <= 15)},
            "turn_magnitude_deg_median": float(np.median([abs(x) for x in turn])) if turn else None,
            "frames30": hist([m["total_frames"] for m in ms], [0, 150, 200, 250, 300, 400], "{:.0f}"),
            "rounds_used": hist([m["rounds_used"] for m in ms], [1, 2, 3, 4, 5, 6, 7], "{:.0f}")}


phases, split = {}, {"seed": a.seed, "n_eval": a.n_eval, "counted": len(ids), "not_counted": rejected_check, "sets": {}}
for name, (d, gids) in sets.items():
    os.makedirs(f"{a.out}/{d}", exist_ok=True)
    for gid in sorted(gids):
        os.symlink(files[gid], f"{a.out}/{d}/{os.path.basename(files[gid])}")
    split["sets"][name] = {"dir": f"{a.out}/{d}", "clips": len(gids), "ids": sorted(gids), "coverage": coverage(gids)}
for gid in ids:                                   # phase ends for every clip of every set (50 Hz frames)
    w, t, s = meta[str(gid)]["phases30"]
    phases[os.path.basename(files[gid])] = {"walk_end": round(w * 5 / 3), "turn_end": round(t * 5 / 3), "sit_end": round((s - 1) * 5 / 3)}
for name in ("dev", "test"):
    with open(f"{a.out}/{name}_list.txt", "w") as f:
        f.writelines(f"{a.out}/{name}/{os.path.basename(files[g])}\n" for g in sorted(sets[name][1]))
json.dump(phases, open(f"{a.out}/phases.json", "w"), indent=0, sort_keys=True)
split["root_z_first_percentiles"] = [round(float(x), 3) for x in np.percentile(stats["root_z_first"], [0, 5, 50, 95, 100])] if ids else None
split["root_z_last_percentiles"] = [round(float(x), 3) for x in np.percentile(stats["root_z_last"], [0, 5, 50, 95, 100])] if ids else None
json.dump(split, open(f"{a.out}/split.json", "w"), indent=1)
print("[split] " + json.dumps({k: {"clips": v["clips"], "dir": v["dir"]} for k, v in split["sets"].items()}))
print("[split] root z first p0/5/50/95/100:", split["root_z_first_percentiles"], " last:", split["root_z_last_percentiles"])
for k, v in split["sets"].items():
    print(f"[split] {k}: {json.dumps(v['coverage'])}")
