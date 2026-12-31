#!/usr/bin/env python3
"""Held-out-room evaluation set of the re-render (host side of NPU-A, standard library only; 2026-12-03).

  python3 /data/halo/ops/vla2_eval_set.py RUN_DIR [MAX_ROOMS] [SEEDS]

The complete held-out rooms of the plan in plan order, at most MAX_ROOMS (default all): one single-episode view per
counted clip (stage/eval/v<K>/clips/<gid>, K = the number of rooms: the shard output's meta rows of that one episode
and links to its data and frames; ops/vla_eval.py opens one dataset directory per source), the clip list with room and
class, and the evaluation manifest stage/eval/v<K>/manifest.json, made inside the container by ops/vla2_eval_manifest.py
(the eight-window rule and the GT registration of R22; SEEDS defaults to 11,22,33,1, the first four of the registered
list). A version is built once and left alone: rooms that finish later go into the next version, so an evaluation made
on an earlier one stays valid. Held-out clips never go into training (ops/vla2_staged_subsets.py skips these rooms).
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, "/data/halo/ops")
import vla2_farm as f  # noqa: E402
from vla2_staged_subsets import room_clips  # noqa: E402

PY = "/data/halo/envs/gen-venv/bin/python"
G = "/data/halo/halo-repo/generator"


def main():
    run, max_rooms = sys.argv[1].rstrip("/"), int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    seeds = sys.argv[3] if len(sys.argv) > 3 else "11,22,33,1"
    plan = f.load(f"{run}/plan.json")
    rooms = []
    for room in plan["rooms"]:
        pr = plan["per_room"][room]
        st = f.load(f"{run}/{room}/state.json")
        if pr["eval"] and st and st["complete"]:
            rooms.append((room, pr, st))
    held = [r for r in plan["rooms"] if plan["per_room"][r]["eval"]]
    k = min(len(rooms), max_rooms)
    if not k:
        raise SystemExit(f"EVAL-SET-NOT-READY: none of the {len(held)} held-out rooms of the plan is complete yet")
    f.say(f"held-out rooms of the plan {len(held)}, complete {len(rooms)}: {[r[0][-3:] for r in rooms]}; building version v{k}")
    d = f"{run}/stage/eval/v{k}"
    man_path = f"{d}/manifest.json"
    if os.path.isfile(man_path):
        f.say(f"v{k}: manifest exists already, {man_path}")
        return
    os.makedirs(f"{d}/clips", exist_ok=True)
    lines, by_room = [], {}
    for room, pr, st in rooms[:k]:
        for x in room_clips(run, room, pr, st):
            ds, v = x["dataset"], f"{d}/clips/{x['gid']}"
            os.makedirs(f"{v}/meta", exist_ok=True)
            rows = [json.loads(l) for l in open(f"{ds}/meta/episodes.jsonl").read().splitlines() if l.strip()]
            rows = [r for r in rows if int(r["episode_index"]) == x["gid"]]
            if len(rows) != 1 or not os.path.isfile(f"{ds}/data/episode_{x['gid']:06d}.parquet"):
                raise SystemExit(f"EVAL-SET-FAILED: clip {x['gid']} of {room} is not one episode of {ds}")
            open(f"{v}/meta/episodes.jsonl", "w").write(json.dumps(rows[0]) + "\n")
            for name in ("info.json", "tasks.jsonl"):
                if os.path.isfile(f"{ds}/meta/{name}") and not os.path.exists(f"{v}/meta/{name}"):
                    os.symlink(os.path.realpath(f"{ds}/meta/{name}"), f"{v}/meta/{name}")
            for name in ("data", "frames", "videos", "episode_specs"):
                if os.path.isdir(f"{ds}/{name}") and not os.path.exists(f"{v}/{name}"):
                    os.symlink(os.path.realpath(f"{ds}/{name}"), f"{v}/{name}")
            lines.append(f"{x['gid']} {room} {x['class']}\n")
            by_room[room] = by_room.get(room, 0) + 1
    open(f"{d}/clips.txt", "w").write("".join(lines))
    cmd = ["docker", "exec", "-e", f"PYTHONPATH={G}", "-w", G, "halo-npu", PY, "/data/halo/ops/vla2_eval_manifest.py", man_path, d, seeds]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-1500:])
    if r.returncode != 0 or not os.path.isfile(man_path):
        raise SystemExit("EVAL-SET-FAILED: no manifest")
    f.say(f"v{k}: {len(lines)} clips of {k} held-out rooms {by_room}; manifest {man_path}")


if __name__ == "__main__":
    main()
