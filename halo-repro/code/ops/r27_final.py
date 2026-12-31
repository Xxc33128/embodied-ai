"""R27 final acceptance, on GPU-A (run by the driver after STOP, or by hand through r27_final.sh).

    python r27_final.py --run r27_main_s42 --trk /data/halo/halo-repo/tracker --data /data/halo/data/r27 --out DIR

1. Candidates: the checkpoint of every replay record (iterations 200, 700, 1200, ...: read from progress.jsonl)
   and, if newer, the last complete checkpoint of the run.
2. Development selection: every candidate on the WHOLE development list (100 clips, half on each T4 through
   ops/r27_eval_run.sh). Rank: complete-and-stable sits, then clips whose reference reached the seated pose, then
   mean strict steps, then mean reward.
3. The chosen checkpoint on the held-out list ONCE.
4. final.json: the ranking, the choice, the held-out result (complete sit rate, failures by stage), cumulative
   control steps and T4 seconds from the ledgers (/data/halo/diag/r27/logs/seconds.jsonl on both hosts).
"""
import os as _os
GPU_A = _os.environ.get("GPU_A", "gpu-a")   # role names of the two T4 hosts: code/README.md
GPU_B = _os.environ.get("GPU_B", "gpu-b")
import argparse
import glob
import json
import os
import re
import subprocess
import time
import zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--trk", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dev", default=None)
ap.add_argument("--test", default=None)
ap.add_argument("--job_base", type=int, default=5000)
a = ap.parse_args()
R27 = os.environ.get("R27", "/data/halo/diag/r27")
os.makedirs(a.out, exist_ok=True)


def complete(path):
    try:
        return os.path.getsize(path) > 1_000_000 and zipfile.ZipFile(path).testzip() is None
    except Exception:
        return False


def replay(ckpt, listing, tag, job):
    out = f"{R27}/eval/{tag}.json"
    if not os.path.isfile(out):
        rc = subprocess.run(["bash", "/data/halo/ops/r27_eval_run.sh", ckpt, listing, "100000", tag, str(job)]).returncode
        if rc != 0 or not os.path.isfile(out):
            return None
    return json.load(open(out))


# 1. candidates: iteration -> checkpoint path
cand = {}
for line in open(f"{R27}/progress.jsonl") if os.path.isfile(f"{R27}/progress.jsonl") else []:
    if line.strip():
        j = json.loads(line)
        if j.get("ckpt") and os.path.isfile(j.get("checkpoint", "")):
            cand[int(j["iter"])] = j["checkpoint"]
for d in glob.glob(os.path.join(a.trk, "logs/rsl_rl/motion_tracking_scene_prerl", f"*_{a.run}")):
    for p in glob.glob(os.path.join(d, "model_*.pt")):
        m = re.fullmatch(r"model_(\d+)\.pt", os.path.basename(p))
        if m and complete(p):
            cand.setdefault(int(m.group(1)), p)
# keep the replay checkpoints and every 500th; drop the ones between (periodic saves at 100-steps)
keep = {}
last = max(cand) if cand else None
for it, p in sorted(cand.items()):
    if it + 1 == 200 or (it + 1 - 200) % 500 == 0 or it == last:     # the replay checkpoints, and the last one
        keep[it] = p
print(f"[final] {len(cand)} complete checkpoints, {len(keep)} candidates: {sorted(keep)}", flush=True)

# 2. development selection
dev_list = a.dev or f"{a.data}/dev_list.txt"
test_list = a.test or f"{a.data}/test_list.txt"
rank = []
job = a.job_base
for it, p in sorted(keep.items()):
    rec = replay(p, dev_list, f"dev_it{it + 1}", job)
    job += 1
    if rec is None:
        rank.append({"iter": it + 1, "checkpoint": p, "error": "replay failed"})
        continue
    s = rec["summary"]
    rank.append({"iter": it + 1, "checkpoint": p, "clips": s["clips"], "sit_stable": s["sit_stable"],
                 "reached_sit_end": s["reached_sit_end"], "mean_strict_steps": s["mean_strict_steps"],
                 "mean_reward": s["mean_reward"], "mean_play_steps": s["mean_play_steps"],
                 "fail_stage_counts": s["fail_stage_counts"], "halves": rec["halves"]})
    print(f"[final] dev it={it + 1}: sit_stable {s['sit_stable']}/{s['clips']} reached_sit_end {s['reached_sit_end']} "
          f"strict {s['mean_strict_steps']} reward {s['mean_reward']}", flush=True)
ok = [r for r in rank if "error" not in r]
ok.sort(key=lambda r: (-r["sit_stable"], -r["reached_sit_end"], -(r["mean_strict_steps"] or 0), -(r["mean_reward"] or 0)))
best = ok[0] if ok else None

# 3. held-out, once
held = replay(best["checkpoint"], test_list, "test_final", job) if best else None

# 4. ledgers
steps, seconds = 0, {}
for host, path in ((GPU_A, f"{R27}/logs/seconds.jsonl"), (GPU_B, f"{R27}/final/seconds_{GPU_B}.jsonl")):
    if not os.path.isfile(path):
        continue
    for line in open(path):
        try:
            j = json.loads(line)
        except Exception:
            continue
        kind = j.get("kind", "")
        if kind.startswith("train") and "iters" in j:
            steps += int(j["iters"]) * int(j.get("num_envs", 0)) * 24
        seconds[host] = seconds.get(host, 0) + int(j.get("seconds", 0))
final = {"run": a.run, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "rule": "dev: sit_stable, then reached_sit_end, then mean strict steps, then mean reward",
         "ranking": rank, "chosen": best, "held_out": None if held is None else {"clips": held["summary"]["clips"], **held["summary"],
                                                                                    "checkpoint": best["checkpoint"], "results": held["results"]},
         "control_steps_all_attempts": steps, "t4_seconds": seconds,
         "t4_card_hours": {h: round(s / 3600, 2) for h, s in seconds.items()}}
json.dump(final, open(f"{a.out}/final.json", "w"), indent=1)
print("[final] " + json.dumps({k: final[k] for k in ("chosen", "control_steps_all_attempts", "t4_card_hours")}), flush=True)
if held:
    print("[final] held-out: " + json.dumps({k: v for k, v in held["summary"].items() if k != "first_rule_counts"}), flush=True)
