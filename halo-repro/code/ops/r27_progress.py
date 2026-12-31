#!/usr/bin/env python3
"""R27 candidate batch: what is on disk.   python r27_progress.py [OUT_DIR]

Per shard (= card): episode directories, those with a gate record (meta.json), accepted / rejected, and the
distance, heading and turn-side coverage of the accepted ones read from their specs."""
import glob
import json
import math
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/halo/data/motion/r27_cand"
rows = {"shards": {}, "accepted": 0, "rejected": 0, "no_meta": 0, "total": 0, "coverage": {}}
import numpy as np


def yaw_wxyz(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


dist, head, turn, length, rounds = [], [], [], [], []
for d in sorted(glob.glob(os.path.join(OUT, "episode_*"))):
    gid = int(os.path.basename(d).split("_")[1])
    s = rows["shards"].setdefault(str(gid // 1000), {"total": 0, "accepted": 0, "rejected": 0, "no_meta": 0})
    s["total"] += 1
    rows["total"] += 1
    mp = os.path.join(d, "meta.json")
    if not os.path.isfile(mp):
        s["no_meta"] += 1
        rows["no_meta"] += 1
        continue
    m = json.load(open(mp))
    ok = m.get("final_gen_accepted") is True
    s["accepted" if ok else "rejected"] += 1
    rows["accepted" if ok else "rejected"] += 1
    if not ok:
        continue
    sp = json.load(open(os.path.join(d, "episode_spec.json")))
    x0, y0, _ = sp["target_xyz"] if "target_xyz" in sp else sp["seat_target_xyz"]
    p0 = sp["path_xy"][0] if sp.get("path_xy") else [float("nan"), float("nan")]
    dist.append(math.hypot(p0[0], p0[1]))
    head.append(math.degrees(math.atan2(p0[1], p0[0])))
    try:                                    # the turn the pelvis actually makes from the end of WALK to the seated pose
        q = np.load(os.path.join(d, "g1_qpos.npy"))
        wf = int(m["phases"]["WALK"][1])
        turn.append(math.degrees(wrap(yaw_wxyz(q[-1, 3:7]) - yaw_wxyz(q[wf, 3:7]))))
    except Exception:
        pass
    length.append(int(m.get("total_frames", 0)))
    rounds.append(int(m.get("rounds_used", 0)))


def hist(v, edges, fmt="{:.0f}"):
    out = {}
    for a, b in zip(edges[:-1], edges[1:]):
        out[(fmt.format(a) + ".." + fmt.format(b))] = sum(1 for x in v if a <= x < b)
    return out


if dist:
    rows["coverage"] = {
        "spawn_distance_m": hist(dist, [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], "{:.1f}"),
        "spawn_heading_deg": hist(head, [-180, -70, -35, 0, 35, 70, 180]),
        "pelvis_turn_deg": hist(turn, [-200, -135, -90, -45, -15, 15, 45, 90, 135, 200]),
        "turn_side": {"left(>+15deg)": sum(1 for t in turn if t > 15), "right(<-15deg)": sum(1 for t in turn if t < -15),
                      "under_15deg": sum(1 for t in turn if abs(t) <= 15)},
        "turn_magnitude_deg_median": sorted(abs(t) for t in turn)[len(turn) // 2] if turn else None,
        "frames": hist(length, [0, 150, 200, 250, 300, 400, 1000]),
        "rounds_used": hist(rounds, [0, 1, 2, 3, 4, 5, 6, 7])}
print(json.dumps(rows, indent=1))
