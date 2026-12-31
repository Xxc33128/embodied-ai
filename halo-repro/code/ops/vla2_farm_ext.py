#!/usr/bin/env python3
"""Extension of the re-render farm (host side of NPU-A, standard library only; 2026-12-09, user: “继续渲染、生成更多的房间”):
rooms of the official list behind the rooms of an earlier run, with the motions that run left over and those of new
batches. The running of the rooms is ops/vla2_farm.py's (loop, tick, status, finish are its functions).

  python3 /data/halo/ops/vla2_farm_ext.py newrun  RUN PREV [N_ROOMS] [EVAL_EVERY]   first plan of an extension run
  python3 /data/halo/ops/vla2_farm_ext.py addpool RUN POOL_FILE [POOL_FILE ...]     motions of a new batch: "gid class dir" per line
  python3 /data/halo/ops/vla2_farm_ext.py addrooms RUN [N_ROOMS]                    rooms behind the plan's last room
  python3 /data/halo/ops/vla2_farm_ext.py loop|tick|status|finish RUN ...           as ops/vla2_farm.py

Motions. RUN/pool.txt starts as what PREV will never render: every motion of PREV/pool.txt that is not dealt to a room
of PREV's plan (its own clips, its test clips, or the spares of a room that is not complete with its full quota); the
spares of a room complete with its full quota are free. Each class has a queue (RUN/queue.json) in a seeded order;
addpool appends new motions to the queues in a seeded order of their own, so what was queued first keeps its place.
A room takes quota/4 motions of each class and spares/4 of each class as its own replacements, from the front of the
queues; every motion is rendered in one room only.
Rooms. The first room is the one after PREV's last in the order of the official list; later rooms come after it. Every
EVAL_EVERY-th room of the new sequence is held out whole (0: none), at the same positions whatever the plan's size.
The plan stops at the last room the queues can fill. addrooms replays the dealing of the planned rooms first and must
get what the plan holds for them (nothing dealt already changes), as ops/vla2_farm.py extend does.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, "/data/halo/ops")
import vla2_farm as f  # noqa: E402

SEED = 20261209
CLASSES = f.CLASSES


def order_rooms():
    doc = json.load(open(f.MANIFEST))
    by = {e["idx"]: e["name"] for e in doc["scenes"]}
    return [by[i] for shard in doc["shard_members"] for i in shard]


def read_pool(path):
    """{class: [(gid, dir)]} of a pool file; motions of no class of ours are left out."""
    pool = {c: [] for c in CLASSES}
    for line in open(path):
        g, c, d = line.split()
        if c in pool:
            pool[c].append((int(g), d))
    return pool


def deal(queues, cursor, quota, spares):
    """(farm, spares) of one room; Short when a queue cannot give what the room needs (cursor is not moved then)."""
    farm, spare, take = [], [], {}
    for ci, c in enumerate(CLASSES):
        k = quota // 4 + (1 if ci < quota % 4 else 0)
        want = k + spares // 4
        got = queues[c][cursor[c]:cursor[c] + want]
        if len(got) < want:
            raise IndexError(f"{want - len(got)} motions of {c} short for the next room")
        take[c] = len(got)
        farm += got[:k]
        spare += got[k:]
    for c in CLASSES:
        cursor[c] += take[c]
    return farm, spare


class Short(Exception):
    pass


def replay(plans, queues, cursor):
    """Deal the planned rooms again; stop unless the plan holds exactly what comes out."""
    for room in plans["rooms"]:
        pr = plans["per_room"][room]
        farm, spare = deal(queues, cursor, plans["quota"], plans["spares"])
        if sorted(farm) != sorted(pr["farm"]) or sorted(spare) != sorted(pr["spares"]):
            raise SystemExit(f"ADDROOMS-STOPPED: the replayed deal of {room} is not what the plan holds")
    return cursor


def link_motion(gid, d):
    """One motion root for the render: /data/halo/data/motion/vla2_pool/episode_<gid> is a symlink to the motion."""
    lp = f"{f.POOL_LINK}/episode_{gid}"
    if not os.path.islink(lp) and not os.path.exists(lp):
        os.symlink(d, lp)


def class_table():
    import vla2_pool
    return {str(g): c for g, c in vla2_pool.classes().items() if c in CLASSES}


def addrooms(run, n_rooms):
    plans = f.load(f"{run}/plan.json")
    queues = f.load(f"{run}/queue.json")
    cursor = replay(plans, queues, {c: 0 for c in CLASSES})
    order, start, every = order_rooms(), plans["start"], plans["eval_every"]
    rooms, per = plans["rooms"], plans["per_room"]
    table = class_table()
    added = []
    for j in range(len(rooms), len(rooms) + n_rooms):
        room = order[start + j]
        try:
            farm, spare = deal(queues, cursor, plans["quota"], plans["spares"])
        except IndexError as ex:
            f.say(f"addrooms stops before {room}: {ex}")
            break
        if room in per:
            raise SystemExit(f"ADDROOMS-STOPPED: {room} is in the plan already")
        # the classes of the room's own motions only: they are the only ones looked up for it (vla2_farm.py count_rows
        # and the replacement of a round). The whole table went into every room until 2026-12-11: 605 KB a room, and the
        # plan of 153 rooms was 92.5 MB to read and write for every round. ops/vla2_plan_shrink.py trims the old rooms.
        per[room] = {"index": start + j, "eval": every > 0 and (j + 1) % every == 0, "quota": plans["quota"], "pre": [],
                     "farm": farm, "spares": spare,
                     "class": {str(g): table[str(g)] for g in farm + spare if str(g) in table}}
        rooms.append(room)
        added.append(room)
    f.save(f"{run}/plan.json", dict(plans, added=(plans.get("added") or []) + [{"rooms": added, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}]))
    left = {c: len(queues[c]) - cursor[c] for c in CLASSES}
    f.say(f"addrooms: +{len(added)} rooms {[r[-3:] for r in added]}; the plan holds {len(rooms)} rooms "
          f"({sum(1 for r in rooms if per[r]['eval'])} held out); motions left in the queues {left}")


def addpool(run, files):
    pool, queues = f.load(f"{run}/pool.json"), f.load(f"{run}/queue.json")
    if pool is None or queues is None:
        raise SystemExit("ADDPOOL-STOPPED: the run has no pool.json and queue.json yet (newrun first)")
    have = {g for gs in pool.values() for g, _ in gs}
    new = {c: [] for c in CLASSES}
    for fn in files:
        for g, c, d in (l.split() for l in open(fn) if l.strip()):
            g = int(g)
            if c in CLASSES and g not in have:
                have.add(g)
                new[c].append((g, d))
                pool[c].append((g, d))
    rng = random.Random(SEED + sum(len(v) for v in queues.values()))
    n = 0
    for c in CLASSES:                       # the new motions go behind the ones queued already, in a seeded order of their own
        rng.shuffle(new[c])
        queues[c] += [g for g, _ in new[c]]
        for g, d in new[c]:
            link_motion(g, d)
        n += len(new[c])
    f.save(f"{run}/pool.json", pool)
    f.save(f"{run}/queue.json", queues)
    write_pool_txt(run, pool)
    f.say(f"addpool: +{n} motions {dict((c, len(new[c])) for c in CLASSES)}; the queues hold {dict((c, len(queues[c])) for c in CLASSES)}")


def write_pool_txt(run, pool):
    with open(f"{run}/pool.txt", "w") as fh:
        for c in CLASSES:
            for g, d in pool[c]:
                fh.write(f"{g} {c} {d}\n")


def newrun(run, prev, n_rooms, eval_every):
    if os.path.exists(f"{run}/plan.json"):
        raise SystemExit(f"NEWRUN-STOPPED: {run} holds a plan already")
    pp = json.load(open(f"{prev}/plan.json"))
    committed = set()
    for room in pp["rooms"]:
        pr, st = pp["per_room"][room], f.load(f"{prev}/{room}/status.json")
        full = bool(st) and st.get("missing") == 0
        committed.update(pr["farm"])
        committed.update(pr["pre"])
        if not full:                       # its spares may still be needed for its replacements
            committed.update(pr["spares"])
    left = {c: [] for c in CLASSES}
    for c, gs in read_pool(f"{prev}/pool.txt").items():
        left[c] += [(g, d) for g, d in gs if g not in committed]
    os.makedirs(run, exist_ok=True)
    f.save(f"{run}/pool.json", left)
    rng = random.Random(SEED)
    queues = {}
    for c in CLASSES:
        rng.shuffle(left[c])
        queues[c] = [g for g, _ in left[c]]
        for g, d in left[c]:
            link_motion(g, d)
    f.save(f"{run}/queue.json", queues)
    write_pool_txt(run, left)
    f.save(f"{run}/plan.json", {"rooms": [], "quota": pp["quota"], "eval_every": eval_every, "spares": pp["spares"], "per_room": {},
                                "start": len(pp["rooms"]), "prev": prev, "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    f.say(f"newrun: {sum(len(v) for v in left.values())} motions left over by {prev} {dict((c, len(left[c])) for c in CLASSES)}; "
          f"the first room is number {len(pp['rooms']) + 1} of the official list, {order_rooms()[len(pp['rooms'])]}")
    addrooms(run, n_rooms)


def main():
    cmd, run = sys.argv[1], sys.argv[2].rstrip("/")
    if cmd == "newrun":
        newrun(run, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 400, int(sys.argv[5]) if len(sys.argv) > 5 else 10)
    elif cmd == "addpool":
        addpool(run, sys.argv[3:])
    elif cmd == "addrooms":
        addrooms(run, int(sys.argv[3]) if len(sys.argv) > 3 else 25)
    elif cmd == "tick":
        f.tick(run, int(sys.argv[3]) if len(sys.argv) > 3 else 48)
    elif cmd == "status":
        f.status(run)
    elif cmd == "finish":
        f.finish(run, sys.argv[3] if len(sys.argv) > 3 else f"{run}/dataset_train", sys.argv[4] if len(sys.argv) > 4 else f"{run}/dataset_eval")
    elif cmd == "loop":
        f.loop(run, int(sys.argv[3]) if len(sys.argv) > 3 else 48, int(sys.argv[4]) if len(sys.argv) > 4 else 180)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
