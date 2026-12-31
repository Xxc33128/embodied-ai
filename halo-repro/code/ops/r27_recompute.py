"""R27: recompute a replay record from its per-step arrays with the corrected episode-end accounting.

    python r27_recompute.py RECORD.json
The first version of r27_eval.py counted a clip that the robot played through as "not failed" but read the
reference frame AFTER the automatic reset, so every not-failed environment showed last_reference_frame 0 and no
phase as reached. The per-step arrays were always right; this script redoes the per-environment analysis from
them (the episode's last step is the step before the first frame-0 reset) and rewrites the record, keeping the
original as RECORD_v0.json. Thresholds and phase boundaries come from the record itself.
"""
import json
import os
import sys

import numpy as np

path = sys.argv[1]
r = json.load(open(path))
z = np.load(path + ".npz")
frame = z["frame"]
rule = z["rule"]
value = z["value"]
force = z["force"]
T = z["play_terms"]
names = [str(n) for n in z["play_term_names"]]
rule_names = list(r["rules"].keys())
seat_n = float(r["thresholds"]["seat_n"])
foot_n = float(r["thresholds"]["foot_n"])
n_seat = len(r["seat_bodies"])
S, K = frame.shape
res = []
for i, old in enumerate(r["results"]):
    L = old["clip_frames"]
    f = frame[:, i].astype(int)
    reset = np.flatnonzero((f[1:] == 0) & (f[:-1] > 0))
    end = int(reset[0]) + 1 if len(reset) else S        # steps of the first pass (reset[0] is its last step)
    f_steps = np.flatnonzero(T[:end, i].any(axis=1))
    first_fail = int(f_steps[0]) + 1 if len(f_steps) else None
    if first_fail is not None:
        play_steps = min(first_fail - 1, L)
    elif end < S:
        play_steps = min(end, L)                          # the clip ended first
    else:
        play_steps = min(S, L)
    r_idx = np.flatnonzero(rule[:play_steps, i].any(axis=1))
    first_rule = int(r_idx[0]) + 1 if len(r_idx) else None
    strict_steps = min(first_rule - 1 if first_rule else S, play_steps)
    frames = f[:play_steps]
    last = int(frames[-1]) if len(frames) else -1
    w_end, t_end, s_end = old["phases"]["walk_end"], old["phases"]["turn_end"], old["phases"]["sit_end"]
    seat = np.linalg.norm(force[:play_steps, i, :n_seat], axis=-1).sum(axis=1)
    loaded = (seat >= seat_n) & (np.linalg.norm(force[:play_steps, i, n_seat:], axis=-1) < foot_n).all(axis=1)
    best, run = 0, 0
    for v in loaded:
        run = run + 1 if v else 0
        best = max(best, run)
    k_rule = int(np.argmax(rule[first_rule - 1, i])) if first_rule else None
    res.append({
        "env": old["env"], "clip": old["clip"], "clip_frames": L, "phases": old["phases"],
        "play_steps": int(play_steps), "play_failed": first_fail is not None,
        "first_play_term": next((n for j, n in enumerate(names) if T[first_fail - 1, i, j]), None) if first_fail else None,
        "strict_steps": int(strict_steps), "first_rule": rule_names[k_rule] if k_rule is not None else None,
        "reached_walk_end": bool(w_end is not None and last >= w_end),
        "reached_turn_end": bool(t_end is not None and last >= t_end),
        "reached_sit_end": bool(s_end is not None and last >= s_end),
        "last_reference_frame": last,
        "seat_loaded_s": round(best / 50.0, 3), "max_seat_force_n": round(float(seat.max()), 1) if len(seat) else None,
        "reward": old["reward"],
        "max_value_before_strict_end": old["max_value_before_strict_end"],
    })
all_ = [x for x in res if x["env"] < len(res)]
sit_ok = [x for x in all_ if x["reached_sit_end"]]
summ = {
    "clips": len(all_), "play_reached_clip_end": sum(1 for x in all_ if not x["play_failed"]),
    "reached_walk_end": sum(1 for x in all_ if x["reached_walk_end"]),
    "reached_turn_end": sum(1 for x in all_ if x["reached_turn_end"]),
    "reached_sit_end": len(sit_ok),
    "sit_stable": sum(1 for x in sit_ok if x["seat_loaded_s"] >= 0.5),
    "mean_play_steps": round(float(np.mean([x["play_steps"] for x in all_])), 2),
    "mean_strict_steps": round(float(np.mean([x["strict_steps"] for x in all_])), 2),
    "mean_reward": round(float(np.mean([x["reward"] for x in all_])), 4),
    "first_rule_counts": {n: sum(1 for x in all_ if x["first_rule"] == n) for n in rule_names},
    "first_play_term_counts": {n: sum(1 for x in all_ if x["first_play_term"] == n) for n in names},
    "fail_stage_counts": {
        "before_walk_end": sum(1 for x in all_ if x["play_failed"] and not x["reached_walk_end"]),
        "walk_end_to_turn_end": sum(1 for x in all_ if x["play_failed"] and x["reached_walk_end"] and not x["reached_turn_end"]),
        "turn_end_to_sit_end": sum(1 for x in all_ if x["play_failed"] and x["reached_turn_end"] and not x["reached_sit_end"]),
        "not_failed": sum(1 for x in all_ if not x["play_failed"]),
    },
    "median_seat_loaded_s_of_reached": float(np.median([x["seat_loaded_s"] for x in sit_ok])) if sit_ok else None,
}
if not os.path.exists(path + ".v0.json"):
    json.dump(r, open(path + ".v0.json", "w"), indent=1)
r["summary"] = summ
r["results"] = res
r["recomputed"] = True
json.dump(r, open(path, "w"), indent=1)
print(f"[recompute] {os.path.basename(path)}: " + json.dumps(
    {k: summ[k] for k in ("clips", "play_reached_clip_end", "reached_walk_end", "reached_turn_end",
                          "reached_sit_end", "sit_stable", "mean_play_steps", "mean_strict_steps", "mean_reward")}))
