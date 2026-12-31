#!/usr/bin/env python3
"""R27: one record per ACCEPTED candidate episode, for the split and the replay phase boundaries.

    python r27_meta.py OUT_DIR META_JSON        (NPU-A, in the halo-npu container: needs numpy)

Reads every episode_<id>/ with a gate record; keeps final_gen_accepted = true; writes
    {id: {"csv": "labsofa_datagen_episode_<id>.csv", "phases30": [walk_end, turn_end, sit_end], "total_frames": N,
          "rounds_used": k, "spawn_distance_m": d, "spawn_heading_deg": h, "pelvis_turn_deg": t, "path_m": L}}
phases30 are 30 Hz frame indices: WALK covers [0, walk_end), TURN [walk_end, turn_end), SIT [turn_end, sit_end);
sit_end is the episode's frame count (the CSV appends the seated hold after it). With a REJECTS_JSON argument the
rejected ids are listed there as well (for the count in the receipt).
"""
import glob
import json
import math
import os
import sys

import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/halo/data/motion/r27_cand"
DST = sys.argv[2] if len(sys.argv) > 2 else "/data/halo/diag/r27/meta_r27.json"


def yaw_wxyz(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


rec, rejected, bad = {}, [], []
for d in sorted(glob.glob(os.path.join(OUT, "episode_*"))):
    gid = int(os.path.basename(d).split("_")[1])
    mp = os.path.join(d, "meta.json")
    if not os.path.isfile(mp):
        continue
    m = json.load(open(mp))
    if m.get("final_gen_accepted") is not True:
        rejected.append(gid)
        continue
    try:
        sp = json.load(open(os.path.join(d, "episode_spec.json")))
        q = np.load(os.path.join(d, "g1_qpos.npy"))
        ph = m["phases"]
        w, t, s = int(ph["WALK"][1]), int(ph["TURN"][1]), int(ph["SIT"][1])
        target = sp["target_xyz"] if "target_xyz" in sp else sp["seat_target_xyz"]
        path = sp["path_xy"]
        p0 = path[0]
        turn = math.degrees(wrap(yaw_wxyz(q[-1, 3:7]) - yaw_wxyz(q[w, 3:7])))
        plen = sum(math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]) for i in range(len(path) - 1))
        if q.ndim != 2 or q.shape[1] != 36 or s != len(q) or not (0 < w < t < s) or not np.isfinite(q).all():
            raise ValueError(f"shape {q.shape} phases {ph}")
        rec[gid] = {"csv": f"labsofa_datagen_episode_{gid}.csv", "phases30": [w, t, s], "total_frames": int(s),
                    "rounds_used": int(m.get("rounds_used", 0)), "spawn_distance_m": round(math.hypot(p0[0], p0[1]), 4),
                    "spawn_heading_deg": round(math.degrees(math.atan2(p0[1], p0[0])), 2), "pelvis_turn_deg": round(turn, 2),
                    "path_m": round(plen, 3)}
    except Exception as e:
        bad.append([gid, repr(e)[:120]])
json.dump(rec, open(DST, "w"), indent=0, sort_keys=True)
print(f"[r27-meta] accepted {len(rec)} rejected {len(rejected)} bad {len(bad)} -> {DST}")
if len(sys.argv) > 3:
    json.dump({"rejected": rejected, "bad": bad}, open(sys.argv[3], "w"))
for b in bad[:10]:
    print("bad", b)
