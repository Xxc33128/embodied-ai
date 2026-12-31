#!/usr/bin/env python3
"""Staged nested training sets of the re-render (host side of NPU-A, standard library only).

  python3 /data/halo/ops/vla2_staged_subsets.py RUN_DIR SIZE [SIZE ...]        (SIZE 3, 100, 1000, 5000)

The sets nest by room order (the user's choice of 2026-12-03 00:30, staged training): the training rooms of the plan
in plan order (held-out rooms left out), each room's counted clips in the dealing order (L_clear, R_clear, L_near,
R_near, then the second of each class, ...; a replacement takes the place of the clip it replaced). dN is the first
N clips of that sequence, so d3 lies inside d100 inside d1000 inside d5000. Only complete rooms that precede every
incomplete training room can contribute, otherwise a room finishing later would insert clips into a set that exists
already; a size the complete rooms cannot fill is reported and left for a later run.
A room the official flow cannot make (2026-12-03: scene_000018 fails in Infinigen's compose_indoors on every run, the
T4 queue gave it up) is left out of the sequence for good when RUN_DIR/failed/<room>.json exists (the evidence of the
day is in that file); the rooms after it then contribute, and buffer rooms appended to the plan (ops/vla2_farm.py extend)
keep the training rooms enough for 5,000 clips.

Per size: one view per shard output holding only the set's episodes of that output, the source list ops/vla_merge.py
reads, the merged dataset (links) and the ordered clip list. A size whose dataset exists already is left alone.
"""
import json
import os
import sys

sys.path.insert(0, "/data/halo/ops")
import vla2_farm as f  # noqa: E402

CLASSES = f.CLASSES


def room_clips(run, room, pr, st):
    """The room's counted clips in the dealing order, with the dataset directory each lies in."""
    where = {}
    for rnd in st["rounds"]:
        roots = [rnd["root"]] if rnd["round"] < 0 else [f.shard_dir(run, room, rnd["round"], i) for i in range(len(rnd["shards"]))]
        for root in roots:
            ds = f"{root}/{room}/dataset"
            if os.path.isfile(f"{ds}/meta/episodes.jsonl"):
                for line in open(f"{ds}/meta/episodes.jsonl").read().splitlines():
                    if line.strip():
                        where[int(json.loads(line)["episode_index"])] = ds
    ok = st["ok"]
    planned = {g: i for i, g in enumerate(pr["pre"] + pr["farm"])}
    by_class = {c: [] for c in CLASSES}
    for pos, g in enumerate(ok):
        by_class[pr["class"].get(str(g), "L_clear")].append((0 if g in planned else 1, planned.get(g, 0), pos, g))
    for c in CLASSES:
        by_class[c].sort()
    out = []
    for k in range(max((len(v) for v in by_class.values()), default=0)):
        for c in CLASSES:
            if k < len(by_class[c]):
                g = by_class[c][k][3]
                out.append({"gid": g, "class": c, "room": room, "dataset": where[g]})
    return out


def build(run, size, seq):
    """Views, source list and merged dataset of the first `size` clips of the sequence."""
    d = f"{run}/stage/data/d{size}"      # the training side reads {run}/stage/data/d{size}/dataset (ops/vla2_scale_cfg.py)
    out = f"{d}/dataset"
    if os.path.isfile(f"{out}/SOURCES.json"):
        n = sum(1 for l in open(f"{out}/meta/episodes.jsonl") if l.strip())
        f.say(f"d{size}: dataset exists already, {n} episodes")
        return out
    take = seq[:size]
    keep = {}      # dataset dir -> gids of the set
    for x in take:
        keep.setdefault(x["dataset"], []).append(x["gid"])
    sources = []
    for ds, gids in keep.items():
        parts = ds.rstrip("/").split("/")
        v = f"{d}/views/{parts[-2]}__{parts[-4]}_{parts[-3]}"      # <room>__<round>_<shard>, or <room>__vla2_test for the test pass
        rows = [json.loads(l) for l in open(f"{ds}/meta/episodes.jsonl").read().splitlines() if l.strip()]
        rows = [r for r in rows if int(r["episode_index"]) in set(gids)]
        os.makedirs(f"{v}/meta", exist_ok=True)
        open(f"{v}/meta/episodes.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
        for name in ("info.json", "tasks.jsonl"):
            if os.path.isfile(f"{ds}/meta/{name}") and not os.path.exists(f"{v}/meta/{name}"):
                os.symlink(os.path.realpath(f"{ds}/meta/{name}"), f"{v}/meta/{name}")
        for name in ("data", "frames", "videos", "episode_specs"):
            if os.path.isdir(f"{ds}/{name}") and not os.path.exists(f"{v}/{name}"):
                os.symlink(os.path.realpath(f"{ds}/{name}"), f"{v}/{name}")
        sources.append(v)
    lst = f"{d}/sources.txt"
    open(lst, "w").write("".join(s + "\n" for s in sources))
    r = f.sh(["python3", "/data/halo/ops/vla_merge.py", out, "--source-list", lst, "--no-hash", "--note",
              f"re-render on official rooms, staged nested training set of {size} episodes (room order; ops/vla2_staged_subsets.py)"])
    f.say((r.stdout + r.stderr).strip()[-300:])
    if not os.path.isfile(f"{out}/SOURCES.json"):
        raise SystemExit(f"MERGE-FAILED d{size}")
    return out


def main():
    run, sizes = sys.argv[1].rstrip("/"), [int(x) for x in sys.argv[2:]]
    plan = f.load(f"{run}/plan.json")
    failed = [r for r in plan["rooms"] if os.path.isfile(f"{run}/failed/{r}.json") and not plan["per_room"][r]["eval"]]
    seq, rooms_used, blocked = [], [], None
    for room in plan["rooms"]:
        pr = plan["per_room"][room]
        if pr["eval"] or room in failed:
            continue
        st = f.load(f"{run}/{room}/state.json")
        if not st or not st["complete"]:
            blocked = room
            break
        seq += room_clips(run, room, pr, st)
        rooms_used.append(room)
    f.say(f"sequence: {len(seq)} clips of {len(rooms_used)} complete training rooms" + (f"; next room {blocked} not complete yet" if blocked else "; every training room complete")
          + (f"; {len(failed)} room(s) left out for good: {' '.join(failed)}" if failed else ""))
    for size in sizes:
        if len(seq) < size:
            f.say(f"d{size}: not yet, the complete rooms hold {len(seq)} clips")
            continue
        out = build(run, size, seq)
        n = sum(1 for l in open(f"{out}/meta/episodes.jsonl") if l.strip())
        head = seq[:size]
        cls = {c: sum(1 for x in head if x["class"] == c) for c in CLASSES}
        f.say(f"d{size}: {n} episodes in {len(set(x['room'] for x in head))} rooms; classes {cls}")
        if n != size:
            raise SystemExit(f"d{size}: merged {n} episodes, expected {size}")
        open(f"{run}/stage/data/d{size}/clips.txt", "w").write("".join(f"{x['gid']} {x['room']} {x['class']}\n" for x in head))


if __name__ == "__main__":
    main()
