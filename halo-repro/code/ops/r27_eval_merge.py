"""R27: merge the halves of one replay (GPU-A's and GPU-B's) into a record and append a line to progress.jsonl.

    python r27_eval_merge.py OUT.json GPU01_HALF.json GPU02_HALF.json ITERATION CHECKPOINT_PATH
A half that does not exist (GPU-B did not answer) is left out and named in the record.
"""
import json
import os
import sys

import numpy as np

out, a, b = sys.argv[1:4]
iteration, ckpt = (int(sys.argv[4]) if sys.argv[4].isdigit() else None), sys.argv[5]
recs, halves = [], []
for p in (a, b):
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        recs.append(json.load(open(p)))
        halves.append(p)
    else:
        halves.append(None)
rs = [r for rec in recs for r in rec["results"]]
rule_names = list((recs[0]["rules"] if recs else {}).keys())
term_names = list((recs[0]["summary"]["first_play_term_counts"] if recs else {}).keys())
sit_ok = [r for r in rs if r["reached_sit_end"]]


def mean(v):
    return round(float(np.mean(v)), 3) if len(v) else None


summ = {
    "clips": len(rs),
    "play_reached_clip_end": sum(1 for r in rs if not r["play_failed"]),
    "reached_walk_end": sum(1 for r in rs if r["reached_walk_end"]),
    "reached_turn_end": sum(1 for r in rs if r["reached_turn_end"]),
    "reached_sit_end": len(sit_ok),
    "sit_stable": sum(1 for r in sit_ok if r["seat_loaded_s"] >= 0.5),
    "mean_play_steps": mean([r["play_steps"] for r in rs]),
    "mean_strict_steps": mean([r["strict_steps"] for r in rs]),
    "mean_reward": mean([r["reward"] for r in rs]),
    "first_rule_counts": {n: sum(1 for r in rs if r["first_rule"] == n) for n in rule_names},
    "first_play_term_counts": {n: sum(1 for r in rs if r["first_play_term"] == n) for n in term_names},
    "fail_stage_counts": {
        "before_walk_end": sum(1 for r in rs if r["play_failed"] and not r["reached_walk_end"]),
        "walk_end_to_turn_end": sum(1 for r in rs if r["play_failed"] and r["reached_walk_end"] and not r["reached_turn_end"]),
        "turn_end_to_sit_end": sum(1 for r in rs if r["play_failed"] and r["reached_turn_end"] and not r["reached_sit_end"]),
        "not_failed": sum(1 for r in rs if not r["play_failed"]),
    },
}
json.dump({"iteration": iteration, "checkpoint": ckpt, "halves": halves, "summary": summ, "results": rs},
          open(out, "w"), indent=1)
line = {"iter": iteration, "ckpt": os.path.basename(ckpt), "time": os.popen("date -Iseconds").read().strip(), **summ,
        "halves": [os.path.basename(h) if h else None for h in halves]}
if os.path.basename(out).startswith("it"):
    with open(os.path.join(os.environ.get("R27", "/data/halo/diag/r27"), "progress.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")
print("[r27-eval-merged] " + json.dumps({k: v for k, v in line.items() if k not in ("first_rule_counts", "first_play_term_counts", "fail_stage_counts", "halves")}))
