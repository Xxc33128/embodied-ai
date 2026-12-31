#!/usr/bin/env python3
"""Re-render farm on official rooms (host side of NPU-A, standard library only; 2026-12-02).

  python3 /data/halo/ops/vla2_farm.py plan   RUN_DIR N_ROOMS QUOTA EVAL_EVERY SPARES
  python3 /data/halo/ops/vla2_farm.py extend RUN_DIR N_MORE                  append the next rooms of the list as training rooms
  python3 /data/halo/ops/vla2_farm.py tick   RUN_DIR [MAXPROC]          one pass: pull what is ready, collect, launch, top up
  python3 /data/halo/ops/vla2_farm.py status RUN_DIR
  python3 /data/halo/ops/vla2_farm.py finish RUN_DIR [TRAIN_OUT EVAL_OUT]    merge the complete rooms
  python3 /data/halo/ops/vla2_farm.py loop   RUN_DIR [MAXPROC SECONDS]       tick until RUN_DIR/FARM-STOP (pid file)

Rules (HALO-VLA第二批-官方房间重渲染预登记-20261202.md):
- Rooms: the first N of the official list in shard order (shard_members of scene_gen/spec/scenes_single.json); every
  EVAL_EVERY-th room is held out whole, its clips never go into training.
- Motions: the pool (pool.txt of ops/vla2_pool.py). Per class a queue in a seeded order; a room takes QUOTA/4 of each
  class (the render order interleaves the classes) and SPARES/4 of each class as its own replacements. Clips the test
  pass rendered into the first eight rooms (ops/vla2_test_gids.py) count toward those rooms' quota.
- Render: ops/vla2_render_scene.sh, one call per shard of a round, SHARDS shards by position, each in its own output
  directory; a room has at most MAX_ROUNDS rounds of its own (the test pass does not count).
- A clip counts when its check row is ok, its placement was not the fallback, and the robot's clearance from the
  furniture over the whole motion is not negative (ops/vla2_clearance.py; a missing clearance counts as unknown = ok,
  which is the case for the test pass). Every other clip is replaced in the next round by one of the room's spares of
  the same class; when spares or rounds run out the room is complete with what it has (status.json says how many are
  missing).
- Rooms are pulled when their _done marker exists on a T4 host: from GPU-A over its read-only HTTP pack server
  (SCENE_HTTP in the environment), from the second host over ssh (SCENE_HOST in the environment).
"""
import os as _os
GPU_A = _os.environ.get("GPU_A", "gpu-a")   # role names of the two T4 hosts: code/README.md
GPU_B = _os.environ.get("GPU_B", "gpu-b")
import json
import os
import random
import re
import subprocess
import sys
import time

MANIFEST = "/data/halo/halo-repo/datagen/scene_gen/spec/scenes_single.json"
SCENES = "/data/halo/data/scenes/vla2"
REMOTE = "/data/halo_scene_assets/scenes/single"
POOL_LINK = "/data/halo/data/motion/vla2_pool"
TEST = "/data/halo/diag/vla2/test"
CLASSES = ("L_clear", "R_clear", "L_near", "R_near")
# 2026-12-03 04:40: one clip of a baked room takes 600-900 s in one process (the 82 s of R22-B was for the old scenes), so four
# shards meant two and a half hours per room; 28 shards of two clips finish a room in about half an hour. A render process
# holds 14-19 GB (the baked textures), so the slots are bounded by memory: 64 at most (ops/vla2_farm_start.sh).
SHARDS, MAX_ROUNDS, STALL_S, SEED = 28, 4, 2 * 3600, 20261202
TEST_WAIT_S = 3 * 3600      # a test pass that has not started this long after the farm took up the room is rendered by the farm
FAILED_KEYS = ("RENDER-FAILED", "STITCH-FAILED", "CHECK-FAILED")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def now():
    return time.strftime("%H:%M:%S")


def load(path, default=None):
    return json.load(open(path)) if os.path.isfile(path) else default


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


_LIVE = {"t": 0.0, "lines": []}


def live_args():
    """Command lines of the render processes in the container (polled at most every 30 s)."""
    if time.time() - _LIVE["t"] > 30:
        out = sh(["docker", "exec", "halo-npu", "ps", "-eo", "args"]).stdout
        _LIVE["lines"] = [l for l in out.splitlines() if "render_episodes.py" in l or "vla2_render_scene" in l]
        _LIVE["t"] = time.time()
    return _LIVE["lines"]


def running_renders():
    return sum(1 for l in live_args() if "render_episodes.py" in l)


def render_live(path):
    """Is a process working in this output root (the render script, or its render process)?"""
    return any(f" {path}" in l or l.startswith(path) for l in live_args())


# ---------------------------------------------------------------- plan
def plan(run, n_rooms, quota, eval_every, spares):
    import vla2_pool
    doc = json.load(open(MANIFEST))
    by = {e["idx"]: e["name"] for e in doc["scenes"]}
    rooms = [by[i] for shard in doc["shard_members"] for i in shard][:n_rooms]
    pool = {c: [] for c in CLASSES}
    for line in open(f"{run}/pool.txt"):
        g, c, _ = line.split()
        if c in pool:
            pool[c].append(int(g))
    every_class = {str(g): c for g, c in vla2_pool.classes().items() if c in CLASSES}   # the test clips are not in the pool file; a failed one still needs a spare of its class
    rng = random.Random(SEED)
    for c in CLASSES:
        rng.shuffle(pool[c])
    cursor = {c: 0 for c in CLASSES}
    per_room = {}
    for i, room in enumerate(rooms):
        pre = [int(x) for x in open(f"{TEST}/gids_{i}.txt").read().split()] if i < 8 and os.path.isfile(f"{TEST}/gids_{i}.txt") else []
        need = max(0, quota - len(pre))
        farm, spare = [], []
        for ci, c in enumerate(CLASSES):
            k = need // 4 + (1 if ci < need % 4 else 0)
            take = pool[c][cursor[c]:cursor[c] + k + spares // 4]
            farm += take[:k]
            spare += take[k:]
            cursor[c] += k + spares // 4
        per_room[room] = {"index": i, "eval": (i + 1) % eval_every == 0, "quota": quota, "pre": pre, "farm": farm, "spares": spare,
                          "class": every_class}
    save(f"{run}/plan.json", {"rooms": rooms, "quota": quota, "eval_every": eval_every, "spares": spares, "per_room": per_room})
    short = {c: cursor[c] - len(pool[c]) for c in CLASSES if cursor[c] > len(pool[c])}
    say(f"plan: {len(rooms)} rooms ({sum(1 for r in per_room.values() if r['eval'])} held out), quota {quota}, spares {spares}; "
        f"pool used {sum(cursor.values())} of {sum(len(v) for v in pool.values())}; beyond the pool: {short or 'none'}")


def extend(run, n_more):
    """Append the next n rooms of the official list to the plan as training rooms (2026-12-03: buffer rooms behind the
    100 of the plan, for the case that rooms end with fewer than their quota: scene_001198 counted 26 of 56, since a
    dense bedroom takes fewer than half of the sit motions). Their motions come from the rest of the pool and then from
    the spares of complete rooms that count their full quota and so will never need them; every motion stays in one
    room. The dealing of the existing rooms is replayed first and must reproduce what the plan holds for them, so
    nothing dealt already changes. Buffer rooms are training rooms and come after the plan's in the room order."""
    import vla2_pool
    doc = json.load(open(MANIFEST))
    by = {e["idx"]: e["name"] for e in doc["scenes"]}
    order = [by[i] for shard in doc["shard_members"] for i in shard]
    plans = load(f"{run}/plan.json")
    rooms, quota, eval_every, spares, per_room = plans["rooms"], plans["quota"], plans["eval_every"], plans["spares"], plans["per_room"]
    pool = {c: [] for c in CLASSES}
    for line in open(f"{run}/pool.txt"):
        g, c, _ = line.split()
        if c in pool:
            pool[c].append(int(g))
    rng = random.Random(SEED)
    for c in CLASSES:
        rng.shuffle(pool[c])
    cursor = {c: 0 for c in CLASSES}

    def deal(need, free):
        farm, spare = [], []
        for ci, c in enumerate(CLASSES):
            k = need // 4 + (1 if ci < need % 4 else 0)
            want = k + spares // 4
            got = pool[c][cursor[c]:cursor[c] + want]
            cursor[c] += len(got)
            while len(got) < want and free[c]:          # then the spares of complete, full rooms
                room, g = free[c].pop(0)
                per_room[room]["spares"].remove(g)
                freed.append(g)
                got.append(g)
            if len(got) < want:
                raise SystemExit(f"EXTEND-STOPPED: {want - len(got)} motions of class {c} short for the next room")
            farm += got[:k]
            spare += got[k:]
        return farm, spare

    for room in rooms:
        pr = per_room[room]
        farm, spare = deal(max(0, quota - len(pr["pre"])), {c: [] for c in CLASSES})
        if sorted(farm) != sorted(pr["farm"]) or sorted(spare) != sorted(pr["spares"]):
            raise SystemExit(f"EXTEND-STOPPED: the replayed deal of {room} is not what the plan holds")
    every_class = {str(g): c for g, c in vla2_pool.classes().items() if c in CLASSES}
    new = order[len(rooms):len(rooms) + n_more]
    if len(new) < n_more:
        raise SystemExit(f"EXTEND-STOPPED: only {len(new)} rooms left in the official list")
    free = {c: [] for c in CLASSES}
    full = 0
    for room in rooms:
        pr, st = per_room[room], load(f"{run}/{room}/status.json")
        if st and st["missing"] == 0 and pr["spares"]:      # status.json exists for complete rooms only
            full += 1
            for g in pr["spares"]:
                free[pr["class"][str(g)]].append((room, g))
    freed = []
    for j, room in enumerate(new):
        if room in per_room:
            raise SystemExit(f"EXTEND-STOPPED: {room} is in the plan already")
        farm, spare = deal(quota, free)
        per_room[room] = {"index": len(rooms) + j, "eval": False, "quota": quota, "pre": [], "farm": farm, "spares": spare, "class": every_class}
        rooms.append(room)
    save(f"{run}/plan.json", {"rooms": rooms, "quota": quota, "eval_every": eval_every, "spares": spares, "per_room": per_room,
                              "extended": (plans.get("extended") or []) + [{"rooms": new, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                                             "spares_taken_from_full_rooms": len(freed)}]})
    say(f"extend: +{len(new)} training rooms {[r[-3:] for r in new]}; the plan now holds {len(rooms)} rooms; "
        f"{len(freed)} motions were spares of complete full rooms ({full} such rooms had spares); "
        f"pool used {sum(cursor.values())} of {sum(len(v) for v in pool.values())}")


# ---------------------------------------------------------------- remote rooms
def remote_done():
    done = {GPU_A: set(), GPU_B: set()}
    http, host = os.environ.get("SCENE_HTTP"), os.environ.get("SCENE_HOST")
    if http:
        done[GPU_A] = set(re.findall(r"href=\"(scene_\d+)\.tar\"", sh(["curl", "-s", "-m", "15", http + "/"]).stdout))
    if host:
        out = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, "ls", f"{REMOTE}/_done"]).stdout
        done[GPU_B] = set(x[:-5] for x in out.split() if x.endswith(".json"))
    return done


def projection_complete(room_dir):
    """The official shard script ships the plain bake, and still marks the room done, when its projection step left no
    proj1/scan.obj: the last line of a complete projection is "[pg] wrote ... texels measured" (2026-12-03: the step of
    scene_000181 was killed for lack of memory and the room arrived with unrefined textures and a done marker)."""
    try:
        last = [l for l in open(f"{room_dir}/logs/project.log", errors="replace").read().splitlines() if l.strip()][-1]
    except (OSError, IndexError):
        return False
    return last.startswith("[pg] wrote")


def marker_time(room, where):
    """Time of the room's done marker on its host: the second host's file itself; on GPU-A the pack, made right after."""
    from email.utils import parsedate_to_datetime
    if where == GPU_B and os.environ.get("SCENE_HOST"):
        out = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", os.environ["SCENE_HOST"], "stat", "-c", "%Y",
                  f"{REMOTE}/_done/{room}.json"]).stdout.strip()
        return float(out) if out.isdigit() else None
    if where == GPU_A and os.environ.get("SCENE_HTTP"):
        for l in sh(["curl", "-s", "-I", "-m", "20", f"{os.environ['SCENE_HTTP']}{room}.tar"]).stdout.splitlines():
            if l.lower().startswith("last-modified:"):
                return parsedate_to_datetime(l.split(":", 1)[1].strip()).timestamp()
    return None


def pull(run, room, where):
    os.makedirs(SCENES, exist_ok=True)
    tar, dst = f"{SCENES}/{room}.tar", f"{SCENES}/{room}"
    part = tar + ".part"
    if where == GPU_A:
        r = sh(["curl", "-s", "-f", "-m", "1800", "-o", part, f"{os.environ['SCENE_HTTP']}/{room}.tar"])
    else:
        with open(part, "wb") as fh:
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", os.environ["SCENE_HOST"],
                                f"tar -cf - -C {REMOTE} {room}"], stdout=fh)
    if r.returncode == 0:
        os.replace(part, tar)
        r = sh(["tar", "-xf", tar, "-C", SCENES])
    ok = r.returncode == 0 and os.path.isfile(f"{dst}/scene_analysis.json") and os.path.isfile(f"{dst}/asset/scan.obj")
    if ok and not projection_complete(dst):
        # not a room of the official flow: set it aside with what was pulled, remember the time, and take it up again only
        # when the host has made it anew (a later done marker)
        q = f"/data/halo/data/_to_delete/farm_rejected/{room}_{time.strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(q, exist_ok=True)
        os.replace(dst, f"{q}/{room}")
        if os.path.isfile(tar):
            os.replace(tar, f"{q}/{room}.tar")
        last = [l for l in open(f"{q}/{room}/logs/project.log", errors="replace").read().splitlines() if l.strip()][-1:]
        os.makedirs(f"{run}/rejected", exist_ok=True)
        save(f"{run}/rejected/{room}.json", {"room": room, "host": where, "rejected": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                            "marker_time": marker_time(room, where), "project_log_last": last})
        say(f"PULL-REJECTED {room} from {where}: projection not complete (last line {str(last)[:80]})")
        return False
    say(("pulled " if ok else "PULL-FAILED ") + f"{room} from {where}")
    return ok


# ---------------------------------------------------------------- one room
def shard_dir(run, room, rnd, i):
    return f"{run}/{room}/r{rnd}/s{i}"


def read_shard(root, room):
    """(finished, rows by gid) of one output root: finished when its scene log holds a final marker. The rows are the
    check's, with the clearance of logs/clearance.json added where the farm form of the render wrote it."""
    so = f"{root}/{room}"
    slog = f"{so}/logs/scene.log"
    if not os.path.isfile(slog):
        return False, {}
    text = open(slog, errors="replace").read()
    finished = "SCENE-DONE" in text or any(k in text for k in FAILED_KEYS)
    rows = {int(r["gid"]): dict(r) for r in load(f"{so}/logs/check.json", [])}
    for g, c in load(f"{so}/logs/clearance.json", {}).items():
        if int(g) in rows:
            rows[int(g)]["clearance_m"] = c.get("clearance_m")
    return finished, rows


def launch_shard(run, room, rnd, i, gids):
    out_root = shard_dir(run, room, rnd, i)
    os.makedirs(out_root, exist_ok=True)
    inner = (f"setsid nohup bash /data/halo/ops/vla2_render_scene2.sh {SCENES}/{room} {out_root} {POOL_LINK} "
             f"{' '.join(str(g) for g in gids)} </dev/null >{out_root}/../s{i}_wrap.log 2>&1 &")
    subprocess.run(["docker", "exec", "-d", "halo-npu", "bash", "-c", inner])


def count_rows(state, gids, rows, tag):
    for gid in gids:
        r = rows.get(gid, {"gid": gid, "ok": False})
        if gid in state["ok"]:
            continue
        penetrates = r.get("clearance_m") is not None and r["clearance_m"] < 0
        if r.get("ok") and not r.get("fallback") and not penetrates:
            state["ok"].append(gid)
        elif gid not in state["bad"]:
            state["bad"].append(gid)
            why = ("fallback placement" if r.get("fallback") else f"robot overlaps furniture by {-r['clearance_m']:.2f} m" if penetrates
                   else "unreadable: " + str(r.get("error", "no check row"))[:80])
            state["log"].append(f"{now()} {tag}: {gid} not counted ({why})")


def process(run, room, pr, free):
    q = f"{run}/{room}/state.json"
    st = load(q) or {"room": room, "ok": [], "bad": [], "spares": list(pr["spares"]), "rounds": [], "complete": False, "log": []}
    if st["complete"]:
        return free
    rounds = st["rounds"]
    # the test pass counts as round -1 once finished
    if pr["pre"] and not any(r["round"] == -1 for r in rounds):
        rounds.append({"round": -1, "root": TEST, "gids": pr["pre"], "started": [0], "collected": False, "since": time.time()})
    # round 0: the room's own motions, SHARDS shards by position
    if pr["farm"] and not any(r["round"] == 0 for r in rounds):
        parts = [s for s in (pr["farm"][i::SHARDS] for i in range(SHARDS)) if s]
        rounds.append({"round": 0, "gids": pr["farm"], "shards": parts, "started": [0] * len(parts), "collected": False})
    # launch the shards that are waiting (the test pass has none)
    for rnd in rounds:
        if rnd["round"] < 0:
            continue
        for i, g in enumerate(rnd["shards"]):
            if g and not rnd["started"][i] and free > 0:
                launch_shard(run, room, rnd["round"], i, g)
                rnd["started"][i] = time.time()
                free -= 1
                st["log"].append(f"{now()} launched r{rnd['round']} shard {i}: {len(g)} clips")
    # collect the finished rounds
    for rnd in rounds:
        if rnd["collected"]:
            continue
        roots = [rnd["root"]] if rnd["round"] < 0 else [shard_dir(run, room, rnd["round"], i) for i in range(len(rnd["shards"]))]
        if rnd["round"] >= 0 and not all(rnd["started"]):
            continue
        res = [read_shard(root, room) for root in roots]
        if all(f for f, _ in res):
            rows = {}
            for _, r in res:
                rows.update(r)
            count_rows(st, rnd["gids"], rows, f"r{rnd['round']}")
            rnd["collected"] = True
        elif rnd["round"] < 0 and time.time() - rnd.get("since", time.time()) > TEST_WAIT_S:
            # the room's test pass never started, or stopped without a final marker and nothing is running for it:
            # its clips are rendered here instead (the relaunch of a test render that is alive is left to its chain)
            slog = f"{TEST}/{room}/logs/scene.log"
            age = time.time() - os.path.getmtime(slog) if os.path.isfile(slog) else TEST_WAIT_S + 1
            if age > 3600 and not render_live(f"{TEST}/{room}"):
                number = max([r["round"] for r in rounds if r["round"] >= 0] + [0]) + 1
                parts = [s for s in (rnd["gids"][i::SHARDS] for i in range(SHARDS)) if s]
                rounds.append({"round": number, "gids": rnd["gids"], "shards": parts, "started": [0] * len(parts), "collected": False})
                rnd["collected"], rnd["abandoned"] = True, True
                st["log"].append(f"{now()}: test pass of {room} {'never started' if not os.path.isfile(slog) else 'stopped without a final marker'} "
                                 f"{TEST_WAIT_S // 3600} h after the farm took up the room; rendering its {len(rnd['gids'])} clips here as round {number}")
        elif rnd["round"] >= 0 and min(t for t in rnd["started"]) and time.time() - min(rnd["started"]) > STALL_S:
            if not rnd.get("stalled"):
                rnd["stalled"] = True
                st["log"].append(f"{now()} r{rnd['round']} not finished {STALL_S // 3600} h after launch: stalled")
            # a shard past the stall time with no live process and no final marker is started again, once; the clips
            # it finished are kept by the render script (already rendered), so only the rest is rendered again
            again = rnd.setdefault("relaunched", [False] * len(roots))
            for i, root in enumerate(roots):
                if res[i][0] or again[i] or render_live(root):
                    continue
                launch_shard(run, room, rnd["round"], i, rnd["shards"][i])
                again[i], rnd["started"][i] = True, time.time()
                st["log"].append(f"{now()} r{rnd['round']} shard {i}: no process and no final marker {STALL_S // 3600} h after launch; started again")
    # a new round with replacements when everything is collected
    own = [r for r in rounds if r["round"] >= 0]
    if all(r["collected"] for r in rounds) and len(st["ok"]) < pr["quota"] and st["bad"] and st["spares"] and len(own) < MAX_ROUNDS:
        repl, dropped = [], 0
        for gid in st["bad"]:
            c = pr["class"].get(str(gid))
            same = [s for s in st["spares"] if pr["class"].get(str(s)) == c]
            if same:
                repl.append(same[0])
                st["spares"].remove(same[0])
            else:
                dropped += 1
        number = max([r["round"] for r in own] + [0]) + 1
        st["log"].append(f"{now()} round {number}: {len(repl)} replacements for {len(st['bad'])} clips, no spare of the class for {dropped}")
        st["bad"] = []
        if repl:
            parts = [s for s in (repl[i::SHARDS] for i in range(SHARDS)) if s]
            rounds.append({"round": number, "gids": repl, "shards": parts, "started": [0] * len(parts), "collected": False})
    # complete: everything collected, nothing waiting to be launched, nothing left to replace
    waiting = any(r["round"] >= 0 and not all(r["started"]) for r in rounds)
    if all(r["collected"] for r in rounds) and not waiting and not (st["bad"] and st["spares"] and len(own) < MAX_ROUNDS):
        st["complete"] = True
        save(f"{run}/{room}/status.json", {"room": room, "eval": pr["eval"], "quota": pr["quota"], "clips": len(st["ok"]),
                                           "missing": max(0, pr["quota"] - len(st["ok"])), "own_rounds": len(own),
                                           "stalled": any(r.get("stalled") for r in own), "log": st["log"]})
        say(f"COMPLETE {room}: {len(st['ok'])} of {pr['quota']} clips, {len(own)} own rounds")
    save(q, st)
    return free


# ---------------------------------------------------------------- commands
def tick(run, maxproc):
    plans = load(f"{run}/plan.json")
    done = remote_done()
    local = set(d for d in os.listdir(SCENES) if os.path.isfile(f"{SCENES}/{d}/scene_analysis.json")) if os.path.isdir(SCENES) else set()
    free = max(0, maxproc - running_renders())
    say(f"tick: {maxproc - free} of {maxproc} render slots used; local rooms {len(local)}; ready on {GPU_A} {len(done[GPU_A])}, on the second host {len(done[GPU_B])}")
    for room in plans["rooms"]:
        if room not in local:
            where = GPU_A if room in done[GPU_A] else GPU_B if room in done[GPU_B] else None
            if where and not refused(run, room, where):
                pull(run, room, where)
            continue
        free = process(run, room, plans["per_room"][room], free)
    return free


def refused(run, room, where):
    """A room refused once (ops/vla2_farm.py: pull) stays refused until its done marker is newer than the refusal."""
    q = f"{run}/rejected/{room}.json"
    if not os.path.isfile(q):
        return False
    rec = load(q) or {}
    t = marker_time(room, where)
    if rec.get("marker_time") is not None and t is not None and t > rec["marker_time"] + 60:
        os.replace(q, f"{run}/rejected/{room}.remade-{time.strftime('%Y%m%d_%H%M%S')}.json")
        say(f"{room} was made again on {where} (marker {time.strftime('%m-%d %H:%M', time.localtime(t))}): taken up again")
        return False
    return True


def status(run):
    plans = load(f"{run}/plan.json")
    lines, tot = [], 0
    for room in plans["rooms"]:
        st = load(f"{run}/{room}/state.json")
        if not st:
            continue
        pr = plans["per_room"][room]
        live = [r for r in st["rounds"] if not r["collected"]]
        lines.append(f"{room}{' eval' if pr['eval'] else '     '}  ok {len(st['ok']):3d}/{pr['quota']:<3d} waiting {len(live)}"
                     f"{' STALLED' if any(r.get('stalled') for r in live) else ''}{' complete' if st['complete'] else ''}")
        tot += len(st["ok"])
    print("\n".join(lines))
    say(f"rooms started {len(lines)}, complete {sum(1 for l in lines if l.endswith('complete'))}, clips counted {tot}")


def finish(run, train_out, eval_out):
    """Per complete room one dataset of its counted clips (views hold only those episodes), then the two merges."""
    plans = load(f"{run}/plan.json")
    sources = {"train": [], "eval": []}
    for room in plans["rooms"]:
        st = load(f"{run}/{room}/state.json")
        if not st or not st["complete"]:
            continue
        out = f"{run}/{room}/dataset"
        if not os.path.isdir(out):
            ok, views = set(st["ok"]), []
            for rnd in st["rounds"]:
                roots = [rnd["root"]] if rnd["round"] < 0 else [shard_dir(run, room, rnd["round"], i) for i in range(len(rnd["shards"]))]
                for i, root in enumerate(roots):
                    ds = f"{root}/{room}/dataset"
                    if not os.path.isfile(f"{ds}/meta/episodes.jsonl"):
                        continue
                    keep = [json.loads(l) for l in open(f"{ds}/meta/episodes.jsonl").read().splitlines() if l.strip()]
                    keep = [x for x in keep if int(x["episode_index"]) in ok]
                    if not keep:
                        continue
                    v = f"{run}/{room}/views/r{rnd['round']}_s{i}"
                    os.makedirs(f"{v}/meta", exist_ok=True)
                    open(f"{v}/meta/episodes.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in keep))
                    for f in ("info.json", "tasks.jsonl"):
                        if os.path.isfile(f"{ds}/meta/{f}") and not os.path.exists(f"{v}/meta/{f}"):
                            os.symlink(os.path.realpath(f"{ds}/meta/{f}"), f"{v}/meta/{f}")
                    for d in ("data", "frames", "videos", "episode_specs"):
                        if os.path.isdir(f"{ds}/{d}") and not os.path.exists(f"{v}/{d}"):
                            os.symlink(os.path.realpath(f"{ds}/{d}"), f"{v}/{d}")
                    views.append(v)
            lst = f"{run}/{room}/views.txt"
            open(lst, "w").write("".join(v + "\n" for v in views))
            r = sh(["python3", "/data/halo/ops/vla_merge.py", out, "--source-list", lst, "--no-hash", "--note",
                    f"re-render on official rooms: {room} ({'held out' if plans['per_room'][room]['eval'] else 'train'}), {len(ok)} counted clips"])
            say((r.stdout + r.stderr).strip()[-300:])
        if os.path.isdir(out):
            sources["eval" if plans["per_room"][room]["eval"] else "train"].append(out)
    for kind, out in (("train", train_out), ("eval", eval_out)):
        if sources[kind] and not os.path.exists(out):
            lst = f"{run}/sources_{kind}.txt"
            open(lst, "w").write("".join(s + "\n" for s in sources[kind]))
            r = sh(["python3", "/data/halo/ops/vla_merge.py", out, "--source-list", lst, "--note", f"re-render on official rooms: {kind} rooms"])
            say((r.stdout + r.stderr).strip()[-300:])
    say(f"finish: train rooms {len(sources['train'])}, held-out rooms {len(sources['eval'])}")


def loop(run, maxproc, seconds):
    os.makedirs(run, exist_ok=True)
    open(f"{run}/farm.pid", "w").write(str(os.getpid()))
    n = 0
    while not os.path.exists(f"{run}/FARM-STOP"):
        try:
            tick(run, maxproc)
        except Exception as ex:      # one bad pass must not end the farm
            say(f"tick error: {ex!r}")
        if n % 20 == 0:
            status(run)
        n += 1
        for _ in range(max(1, seconds // 10)):
            time.sleep(10)
            if os.path.exists(f"{run}/FARM-STOP"):
                break
    say("farm loop: FARM-STOP seen, exiting")


def main():
    cmd, run = sys.argv[1], sys.argv[2]
    if cmd == "plan":
        plan(run, *[int(x) for x in sys.argv[3:7]])
    elif cmd == "extend":
        extend(run, int(sys.argv[3]))
    elif cmd == "tick":
        tick(run, int(sys.argv[3]) if len(sys.argv) > 3 else 120)
    elif cmd == "status":
        status(run)
    elif cmd == "finish":
        finish(run, sys.argv[3] if len(sys.argv) > 3 else f"{run}/dataset_train", sys.argv[4] if len(sys.argv) > 4 else f"{run}/dataset_eval")
    elif cmd == "loop":
        loop(run, int(sys.argv[3]) if len(sys.argv) > 3 else 120, int(sys.argv[4]) if len(sys.argv) > 4 else 180)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
