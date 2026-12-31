"""R27: dump the training curves (TensorBoard scalars of every segment's run) and the replay summaries as one JSON
on stdout, so the caller needs a single connection per machine.

    python r27_reward_dump.py RUN_GLOB EVAL_DIR
"""
import glob
import json
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run_glob, eval_dir = sys.argv[1], sys.argv[2]
WANT = ("mean_reward", "mean_episode_length", "mean_noise_std", "value_loss", "surrogate", "dist_entropy",
        "Episode_Reward", "Loss/")
runs, series = [], {}
for run in sorted(glob.glob(run_glob)):
    events = sorted(glob.glob(os.path.join(run, "events.out.tfevents.*")))
    if not events:
        continue
    name = os.path.basename(run)
    runs.append({"run": name, "events": [os.path.basename(e) for e in events]})
    for ev in events:
        ea = EventAccumulator(ev, size_guidance={"scalars": 0, "tensors": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        for tag in tags:
            if not any(w in tag for w in WANT):
                continue
            pts = [[s.step, round(float(s.value), 5), int(s.wall_time)] for s in ea.Scalars(tag)]
            series.setdefault(tag, {}).setdefault(name, []).extend(pts)
evals = []
for p in sorted(glob.glob(os.path.join(eval_dir, "it*.json")),
                key=lambda q: int(os.path.basename(q)[2:-5]) if os.path.basename(q)[2:-5].isdigit() else 0):
    b = os.path.basename(p)
    if not b[2:-5].isdigit():
        continue
    r = json.load(open(p))
    s = r.get("summary") or {}
    rew = sorted(x["reward"] for x in r.get("results", []) if "reward" in x)
    evals.append({"it": int(b[2:-5]), "ckpt": os.path.basename(str(r.get("checkpoint"))), "mean": s.get("mean_reward"),
                  "median": (rew[len(rew) // 2] + rew[(len(rew) - 1) // 2]) / 2 if rew else None,
                  "n": len(rew), "play": s.get("mean_play_steps"), "strict": s.get("mean_strict_steps"),
                  "full": s.get("play_reached_clip_end"), "sit_end": s.get("reached_sit_end"),
                  "stable": s.get("sit_stable"), "recomputed": bool(r.get("recomputed"))})
json.dump({"runs": runs, "tags": sorted(series), "series": series, "evals": evals}, sys.stdout)
