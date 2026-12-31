#!/usr/bin/env python3
"""Keeper of the data extension (host side of an Ascend machine, standard library only; 2026-12-09; user: rooms and
renders until told to stop). It adds to ops/vla2_farm_ext.py's run what that run cannot do by itself: keep the plan
ahead, make the motions the plan lacks, and merge each room as it completes.

  python3 /data/halo/ops/vla3_keeper.py status [FARM_RUN]                 what the extension looks like now
  python3 /data/halo/ops/vla3_keeper.py tick   [FARM_RUN] [HOST=0]        one round (below); safe by hand
  python3 /data/halo/ops/vla3_keeper.py loop   [FARM_RUN] [HOST=0] [SECONDS=60]   rounds until WORK/KEEPER-STOP
  python3 /data/halo/ops/vla3_keeper.py post   [FARM_RUN] [HOST=0]        the post-processing of HOST's open drive by hand

HOST is this machine's number among the Ascend machines that generate (0 = the one with the farm). One keeper per
machine (WORK/keeper/host<N>.pid). The rounds of the leader (HOST 0) are, in this order:

 1. rooms.     The farm's plan is extended (vla2_farm_ext.py addrooms) to LOOKAHEAD rooms ahead of what the farm has
               taken up when the queues can fill more rooms; where a class of motions is short nothing is added.
 2. need.      Per class: deficit = (LOOKAHEAD - rooms ahead) x motions a room takes of the class - what the queues
               hold behind the plan.
 3. scan.      The candidates of a class are the scanned scenarios of that class that were never generated and are in
               no drive. When they do not cover a deficit (candidates = motions to make / the class's yield, by the
               second batch's numbers, times MARGIN), the next shards of the seed rule are scanned (ops/r22_scan.py, in
               the container, about 10 s a shard) four at a time, up to SCAN_LIMIT shards in a round; the scan file is
               put where the farm's class table reads it too.
 4. drive.     While no drive of this machine is open and a class is DRIVE_ROOMS rooms short of the lookahead or more,
               a drive is made for the whole deficit of that moment: per class the first candidates in id order, written
               to WORK/drives/<time>/list.txt and split into one part per machine that can generate now (the second one
               when its heartbeat is fresh and showed a free card or work of its own; else one part, on this machine);
               in a part file the classes alternate (the first candidate of each class, the second of each, ...), so
               that whatever stretch of a part is being generated holds them evenly. A part is generated in passes: a pass starts when the part has nothing running and
               at least one card is free, and opens three slots per free card with the second batch's scripts
               (ops/vla2_gen_slot3.sh, vla2_gen_chunk.sh: production arguments unchanged), numbered over the cards
               free at that moment, so the pass covers the whole part. A card that holds a process of someone else's
               is left alone at once: the part is paused (GEN-STOP), the generator processes of the keeper on that
               card are ended, and once none is left on such a card the part is resumed: the slots that stopped (the
               slot script takes no new chunk once GEN-STOP exists and ends) are opened again under their numbers where
               their card has room -- one without a process and 56 GB of HBM left, or one of the keeper's with HBM left
               for them. A listed process that no longer exists, or that is ending (alive, but without its memory map
               any more), is nobody's: npu-smi lists a process of the keeper's for a moment after it began to end.
               A part is over when every id of it is generated, or after MAX_PASSES passes.
 5. post.      The accepted episodes are re-checked on disk (ops/vla3_recheck.sh, CPU); a motion enters the farm's
               queues (vla2_farm_ext.py addpool) when the generator accepted it, the re-check passed it, it has a class,
               and the ledger holds exactly one completed run for it. This is done in batches while the part is still
               generating (an early post whenever EARLY_POST episodes wait, the re-check in the background) and once
               more for the rest when the part is over. The chunk script writes the ledger when its process ends, so an
               episode of a chunk that is still running has no line yet: an early post leaves it to a later one. A
               directory without its files was a process that was ended: it is moved to /data/halo/_to_delete/ and
               generated again.
 6. datasets.  When no drive of this machine runs, every room newly complete gets its dataset (the per-room part of
               ops/vla2_farm.py finish). The merged training and held-out sets are made once at the end
               (vla2_farm_ext.py finish), not here.

The other machines (HOST 1, ...) do 4 and 5 for their own part only.
"""
import fcntl
import glob
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

sys.path.insert(0, "/data/halo/ops")
import vla2_farm as f        # noqa: E402
import vla2_farm_ext as e    # noqa: E402

CLASSES = e.CLASSES
WORK = "/data/halo/diag/vla3"
OUT = "/data/halo/data/motion/vla_sit5k_c"
ROOTS = ("/data/halo/data/motion/vla_sit5k", "/data/halo/data/motion/vla_sit5k_b", OUT)
FILES = ("g1_qpos.npy", "episode_spec.json")
SCAN_GLOBS = ("/data/halo/diag/vla/scan/*.json", "/data/halo/diag/vla2/scan/*.json")
SCAN_TO = "/data/halo/diag/vla2/scan"
FIRST_SHARD, PER_SHARD, SCAN_LIMIT = 60, 375, 16
LOOKAHEAD, ROOMS_HYST = 150, 5      # rooms of motions held ahead of what the farm has taken up (about two days of its rate)
DRIVE_ROOMS = 25       # a drive is made when a class is this many rooms short of the lookahead or more, and it covers the whole
                       # deficit of that moment. Without it a drive followed every few rooms the farm took up once the
                       # queues behind the plan were used up (23 candidates a class): 2026-12-11, seen before it happened.
YIELD = {"L_clear": 0.686, "L_near": 0.685, "R_clear": 0.799, "R_near": 0.694}   # second batch: pooled per scanned candidate
MARGIN = 1.05
SLOTS, CHUNK, MAX_PASSES = 3, 8, 3
EARLY_POST, MAX_POST_FAILS = 400, 3    # an early post deals with the episodes generated since the last post once this many wait
                                     # (800 until 2026-12-10 19:00: a post every 36 minutes then, and between two posts the
                                     # farm had pulled all it could and the first T4 host sat at its disk floor for a quarter
                                     # of an hour; 400 is a post every 18 minutes, the re-check takes half a minute)
RECHECK = "/data/halo/ops/vla3_recheck.sh"
ASIDE = "/data/halo/_to_delete/vla3_interrupted"     # where the directories of ended processes go
STALE_DIR_S = 600                 # an incomplete episode directory older than this was left by an ended process
HBM_NEED_MB = 56000                 # a card with no process listed is free when it has this much HBM left (three jobs hold 54 GB;
                                     # 2026-12-10 the cards showed 3.4 GB used with no process: a limit on what is used kept the keeper idle)
JOB_MB = 18500                      # HBM of one generator job (17.2-17.8 GB seen): what a card of the keeper's must have left per
                                     # slot that stopped and is to be opened again while its other slots run
HOSTNAME = socket.gethostname().split(".")[0]


def say(*a):
    print(time.strftime("%m-%d %H:%M:%S"), HOSTNAME, *a, flush=True)


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def per_class(plan):
    """Motions of each class that one room takes out of the queues (its own clips and its spares)."""
    q, s = plan["quota"], plan["spares"]
    return [q // 4 + (1 if ci < q % 4 else 0) + s // 4 for ci in range(len(CLASSES))]


def short_classes(deficit, need):
    """The classes that are DRIVE_ROOMS rooms short of the lookahead or more."""
    return [c for i, c in enumerate(CLASSES) if deficit[c] >= DRIVE_ROOMS * need[i]]


# ---------------------------------------------------------------- the farm's plan and its need
def taken_up(farm, plans):
    return sum(1 for r in plans["rooms"] if os.path.isfile(f"{farm}/{r}/state.json"))


def need_table(farm):
    """(plans, rooms ahead, motions left behind the plan, deficit per class); the plan is extended first when due."""
    plans, queues = f.load(f"{farm}/plan.json"), f.load(f"{farm}/queue.json")
    cursor = e.replay(plans, queues, {c: 0 for c in CLASSES})
    need = per_class(plans)
    left = {c: len(queues[c]) - cursor[c] for c in CLASSES}
    ahead = len(plans["rooms"]) - taken_up(farm, plans)
    if ahead <= LOOKAHEAD - ROOMS_HYST and all(left[c] >= need[i] for i, c in enumerate(CLASSES)):
        e.addrooms(farm, LOOKAHEAD - ahead)
        plans, queues = f.load(f"{farm}/plan.json"), f.load(f"{farm}/queue.json")
        cursor = e.replay(plans, queues, {c: 0 for c in CLASSES})
        left = {c: len(queues[c]) - cursor[c] for c in CLASSES}
        ahead = len(plans["rooms"]) - taken_up(farm, plans)
    deficit = {c: max(0, (LOOKAHEAD - ahead) * need[i] - left[c]) for i, c in enumerate(CLASSES)}
    return plans, ahead, left, deficit


# ---------------------------------------------------------------- candidates
def scanned():
    """{gid: planned class} of every scanned scenario that has one."""
    rows = {}
    for pat in SCAN_GLOBS:
        for fn in sorted(glob.glob(pat)):
            try:
                for r in json.load(open(fn)):
                    if "error" not in r:
                        rows[int(r["gid"])] = r["first_class"]
            except (ValueError, OSError, KeyError) as ex:
                say(f"scan file {fn} not read: {ex!r}")
    return rows


def have_dirs():
    have = set()
    for root in ROOTS[:-1] + (OUT,):
        if os.path.isdir(root):
            have.update(d[8:] for d in os.listdir(root) if d.startswith("episode_"))
    return have


def drives():
    root = f"{WORK}/drives"
    return sorted(d for d in (os.listdir(root) if os.path.isdir(root) else []) if os.path.isfile(f"{root}/{d}/list.txt"))


def reserved_ids():
    ids = set()
    for d in drives():
        ids.update(int(x) for x in open(f"{WORK}/drives/{d}/list.txt").read().split())
    return ids


def candidates(rows, have, reserved):
    cand = {c: [] for c in CLASSES}
    for g in sorted(rows):
        if rows[g] in cand and str(g) not in have and g not in reserved:
            cand[rows[g]].append(g)
    return cand


def wanted(deficit):
    """Candidates a class needs for its deficit."""
    return {c: math.ceil(deficit[c] * MARGIN / YIELD[c]) for c in CLASSES}


def scan_more(shards):
    """ops/r22_scan.py in the container on the shards; its file is copied to where the farm's class table reads it."""
    name = "candidate_scan_%s.json" % "-".join(str(s) for s in shards)
    os.makedirs(f"{WORK}/scan", exist_ok=True)
    log = f"{WORK}/scan/{name}.log"
    t0 = time.time()
    r = sh(["docker", "exec", "halo-npu", "bash", "-c",
            f"python /data/halo/ops/r22_scan.py {PER_SHARD} {' '.join(str(s) for s in shards)} > {log} 2>&1"], timeout=1800)
    src = f"/data/halo/diag/r22/{name}"
    if r.returncode != 0 or not os.path.isfile(src):
        say(f"SCAN-FAILED shards {shards}: rc {r.returncode}, file {'present' if os.path.isfile(src) else 'missing'}; {r.stderr.strip()[-200:]}")
        return False
    if not os.path.isfile(f"{SCAN_TO}/{name}"):
        shutil.copy(src, f"{SCAN_TO}/{name}")
    say(f"scanned shards {shards[0]}-{shards[-1]} in {time.time() - t0:.0f} s -> {SCAN_TO}/{name}")
    return True


def cover(deficit):
    """The candidates of each class; further shards are scanned while a class's do not cover its deficit."""
    want, reserved, have = wanted(deficit), reserved_ids(), have_dirs()
    rows = scanned()
    cand = candidates(rows, have, reserved)
    nxt = max([FIRST_SHARD - 1] + [g // 1000 for g in rows if g // 1000 >= FIRST_SHARD]) + 1
    n = 0
    while n < SCAN_LIMIT and any(len(cand[c]) < want[c] for c in CLASSES):
        shards = list(range(nxt, nxt + 4))
        if not scan_more(shards):
            break
        nxt, n = nxt + 4, n + 4
        cand = candidates(scanned(), have, reserved)
    return cand


def other_host_live(within=900):
    """Whether the second machine can take a part now: its heartbeat is fresh, and in its last round a card was free or
    something of its own was running. 2026-12-11 its eight cards were held by another user's vLLM workers from 00:31 on:
    every drive would have left half of its candidates waiting there, and the first machine would have run a half drive
    after the other."""
    beat = f.load(f"{WORK}/heartbeat_host1.json")
    if not beat or time.time() - beat.get("t", 0) > within:
        return False
    d = beat.get("drive") or {}
    if d.get("slots") or d.get("generators"):
        return True
    return any(not c.get("taken") for c in (beat.get("cards") or {}).values())


def new_drive(deficit, cand, parts=2):
    """A drive for the deficit: per class the first candidates in id order; list.txt holds them sorted by id. One part
    per machine that can generate now (every parts-th candidate of each class). A part file holds its candidates class
    by class in turns (the first of each class, the second of each, ...): a part is generated from its front and every
    post deals with what was generated since the one before, so each post holds the four classes evenly, and the plan
    (which grows only where every class has motions left behind it) can grow after each of them. Until 2026-12-11 a
    part file was in id order, and a class came in one block: the first 934 candidates of a part were R_clear and
    nothing else, so for the first hour of a part the plan could not grow. (Written here on 12-11: "while 115 rooms
    waited on the second T4 host". That was wrong: the number was the host's done markers, which outlive their
    rooms; no finished room was waiting.) (A slot takes every ns-th position: with a number of slots that is a multiple of four a slot keeps to one
    class. A chunk is still the episodes of one shard in one process; how long the chunks come out is read off the
    ledger of the first drive made this way.)
    The part file of a machine that gets none is written empty, so that its keeper posts the part at once instead of
    waiting for a card."""
    ids, cls_of = [], {}
    for c in CLASSES:
        for g in cand[c][:wanted(deficit)[c]]:
            ids.append(g)
            cls_of[g] = c
    ids.sort()
    name = time.strftime("d%m%d_%H%M%S")
    root = f"{WORK}/drives/{name}"
    os.makedirs(root, exist_ok=True)
    open(f"{root}/list.txt", "w").write("".join(f"{g}\n" for g in ids))
    for h in range(2):
        part = [[g for g in ids if cls_of[g] == c][h::parts] for c in CLASSES] if h < parts else [[] for c in CLASSES]
        ordered = [part[c][j] for j in range(max(len(p) for p in part)) for c in range(len(CLASSES)) if j < len(part[c])]
        open(f"{root}/part{h}.txt", "w").write("".join(f"{g}\n" for g in ordered))
    f.save(f"{root}/drive.json", {"ids": len(ids), "per_class": {c: sum(1 for g in ids if cls_of[g] == c) for c in CLASSES},
                                  "deficit": deficit, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "parts": parts})
    return name, ids


# ---------------------------------------------------------------- cards and the keeper's own processes
def card_table():
    """{card: {"procs": [(pid, name, MB)], "hbm": (used MB, total MB), "aicore": %, "power_w": W}} from npu-smi.
    A card has two rows: the first is the card (index, name, health, power in W, temperature -- these two are NOT AICore),
    the second its chip 0 (bus id, AICore %, memory, HBM). The table's width follows the terminal, and with it the pipes
    between temperature, AICore, memory and HBM come and go: none of them is required here. The process rows at the end
    carry the card and the chip in one cell."""
    t, card = {}, None
    text = sh(["npu-smi", "info"], timeout=120).stdout
    for line in text.splitlines():
        m = re.match(r"\|\s*(\d+)\s+\S+\s+\|\s*\S+\s+\|\s*([\d.]+)\s+[\d.]+\s+\|?\s*\d+\s*/\s*\d+\s+\|", line)
        if m:
            card = int(m[1])
            t.setdefault(card, {"procs": []})["power_w"] = float(m[2])
            continue
        m = re.match(r"\|\s*(\d+)\s+\|\s*[0-9A-Fa-f:.]+\s+\|\s*([\d.]+)\s+\|?\s*\d+\s*/\s*\d+\s+\|?\s*(\d+)\s*/\s*(\d+)\s+\|", line)
        if m and card is not None:
            c = t[card]
            c["aicore"], c["hbm"] = float(m[2]), (int(m[3]), int(m[4]))
            continue
        m = re.match(r"\|\s*(\d+)\s+\d+\s+\|\s*(\d+)\s+\|\s*(\S+)\s+\|\s*(\d+)\s+\|", line)
        if m:
            t.setdefault(int(m[1]), {"procs": []})["procs"].append((int(m[2]), m[3], int(m[4])))
    return t


def with_env(marker):
    """[(pid, card)] of the generator processes whose environment holds marker, by the card in ASCEND_RT_VISIBLE_DEVICES."""
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            env = open(f"/proc/{p}/environ", "rb").read().split(b"\0")
            if marker.encode() not in env or b"generate_sit_traj.py" not in open(f"/proc/{p}/cmdline", "rb").read():
                continue
            card = next((int(x.split(b"=")[1]) for x in env if x.startswith(b"ASCEND_RT_VISIBLE_DEVICES=") and x.split(b"=")[1].isdigit()), -1)
            out.append((int(p), card))
        except (OSError, ValueError):
            continue
    return out


def inner_pid(pid):
    """The same process' number inside its pid namespace (NSpid's last column), or None."""
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("NSpid:"):
                return int(line.split()[1:][-1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def slots_running(drv):
    """Numbers of the slots of the drive directory that run on this machine."""
    out = set()
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            a = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if len(a) > 7 and a[1].endswith(b"vla2_gen_slot3.sh") and drv.encode() in a:
            out.add(int(a[3]))
    return out


def alive(p):
    try:
        return open(f"/proc/{p}/stat").read().split(")")[-1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def memoryless(p):
    """A process that is alive and has no memory map any more: its command line and its environment read empty (a
    process lets go of its memory map early in ending). npu-smi goes on listing it on its card with its HBM for a
    moment, and with_env cannot know it then, as it reads the marker out of the environment. It cannot run code again,
    whoever's it was. 2026-12-11, a replica of the card check run every three seconds: three such listings in ninety
    seconds, every one a generator process of the keeper's (seen with the same start time a moment before), none of
    another user's. Without this the keeper took them for another user's: 2026-12-10 evening four times, put down to
    zombies then, and 2026-12-11 three times in forty minutes (18:49, 19:07, 19:10: the part paused for 76-100 s
    each time, five processes ended, 17-19 slots opened again)."""
    try:
        return not open(f"/proc/{p}/cmdline", "rb").read() and not open(f"/proc/{p}/environ", "rb").read()
    except OSError:
        return True


def card_room(tab, c, need_mb):
    """Whether card c has need_mb of HBM left."""
    used, total = tab.get(c, {}).get("hbm", (0, 0))
    return total - used >= need_mb


def end_processes(pids):
    """SIGTERM, half a minute, SIGKILL: what the processes ended with."""
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(30):
        if not any(alive(p) for p in pids):
            return "ended on SIGTERM"
        time.sleep(1)
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return "ended on SIGKILL after 30 s"


def launch_slot(drv, card, n, ns, part):
    os.makedirs(f"{drv}/slots3", exist_ok=True)
    inner = (f"setsid nohup bash /data/halo/ops/vla2_gen_slot3.sh {card} {n} {ns} {part} {OUT} {drv} {CHUNK} "
             f"</dev/null >>{drv}/slots3/slot_{n}.log 2>&1 &")
    subprocess.run(["docker", "exec", "-d", "halo-npu", "bash", "-c", inner])


# ---------------------------------------------------------------- one drive
def whole(gid):
    """The episode's files are all there (a directory alone may be what an ended process left; the generator writes the
    files one after another at the end of an episode)."""
    return all(os.path.isfile(f"{OUT}/episode_{gid}/{n}") for n in FILES)


def complete(gid, have):
    return str(gid) in have and whole(gid)


def ledger(drv):
    """{gid: {"good": completed runs, "other": interrupted runs, "seconds": card seconds, "accepted": 1 if accepted}} of a drive directory."""
    led = {}
    try:
        for line in open(f"{drv}/card_seconds.jsonl"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "gen" and r.get("event") == "end":
                d = led.setdefault(int(r["id"]), {"good": 0, "other": 0, "seconds": 0, "accepted": 0})
                d["good" if r.get("accepted") in ("True", "False") else "other"] += 1
                d["accepted"] += r.get("accepted") == "True"
                d["seconds"] += int(r.get("seconds") or 0)
    except OSError:
        pass
    return led


def drive_step(name, host, farm, tab):
    """Step 4 for HOST's part of one drive; its state, or None once the part was posted."""
    root, drv, part = f"{WORK}/drives/{name}", f"{WORK}/drives/{name}/host{host}", f"{WORK}/drives/{name}/part{host}.txt"
    ids = [int(x) for x in open(part).read().split()]
    os.makedirs(drv, exist_ok=True)
    stop, state = f"{drv}/GEN-STOP", f.load(f"{drv}/drive.json", {})
    mine = with_env(f"GEN_DIR={drv}")
    mine_pids = {p for p, _ in mine}
    seen = {p for t in tab.values() for p, _, _ in t["procs"]}
    if mine_pids & seen:
        state["pidns"] = "host"          # npu-smi lists the processes under this machine's own numbers (seen once)
    elif mine and state.get("pidns") != "host" and all(inner_pid(p) in {x for x, _, _ in tab.get(c, {"procs": []})["procs"]} for p, c in mine):
        state["pidns"] = "inner"         # ... or under their numbers inside the container
    if state.get("pidns") == "inner":
        mine_pids |= {inner_pid(p) for p in mine_pids}
    mine_pids.discard(None)
    if state.get("pidns") == "host":     # npu-smi lists this machine's own process numbers here; until that is seen, nothing is dropped
        # npu-smi's list is some seconds old by now: a process of the keeper's that ended in between is still listed and no
        # longer in /proc. It is nobody's now. Without this the keeper took it for another user's process and ended the
        # jobs of that card (2026-12-10 on NPU-A: 17:43, 18:03 and 18:17 were of this kind; 18:05 was a real one).
        # The same goes for a process that is ending: alive, but without its memory map (see memoryless).
        gone, ending = set(), set()
        for t in tab.values():
            for p, _, _ in t["procs"]:
                if not alive(p):
                    gone.add(p)
                elif memoryless(p):
                    ending.add(p)
        if ending:
            say(f"{name}: npu-smi still lists {len(ending)} process(es) that are ending (alive, no memory map any more) on card "
                f"{sorted(c for c, t in tab.items() if any(p in ending for p, _, _ in t['procs']))}: nobody's now")
        if gone or ending:
            tab = {c: dict(t, procs=[x for x in t["procs"] if x[0] not in gone | ending]) for c, t in tab.items()}
    taken = {c: sorted({n for p, n, _ in t["procs"] if p not in mine_pids}) for c, t in tab.items() if any(p not in mine_pids for p, _, _ in t["procs"])}
    on_taken = [(p, c) for p, c in mine if c in taken]
    if on_taken:
        if not os.path.exists(stop):
            open(stop, "w").write(time.strftime("%Y-%m-%dT%H:%M:%S") + " cards taken by the processes of others\n")
            say(f"{name}: card {sorted({c for _, c in on_taken})} now holds {sorted({n for c in {c for _, c in on_taken} for n in taken[c]})}: part {host} paused")
        say(f"{name}: {len(on_taken)} generator process(es) of the keeper on the cards taken by others "
            f"{end_processes([p for p, _ in on_taken])}")
        mine = [m for m in mine if m[1] not in taken]
    elif os.path.exists(stop):
        os.remove(stop)
        say(f"{name}: no process of the keeper is on a card taken by others: part {host} resumed")
    have = have_dirs()
    whole_ids = set(state.get("whole", []))          # ids whose files were seen: looked at again only once per id
    whole_ids |= {g for g in ids if str(g) in have and g not in whole_ids and whole(g)}
    state["whole"] = sorted(whole_ids)
    n_done = sum(1 for g in ids if g in whole_ids)
    dealt = dealt_table(drv)
    undealt = sum(1 for g in ids if g in whole_ids and str(g) not in dealt)
    running = slots_running(drv)
    launched = []
    if not os.path.exists(stop):
        if n_done == len(ids):
            # The part is over: this is the post that deals with the rest, however few wait. Until 2026-12-11 this call
            # did not say so: the rest was under EARLY_POST, the post did nothing, and the part stayed open for the
            # night (6,343 generated at 22:40 on 12-10, nothing posted, no new drive, the cards empty for 19 hours).
            post(name, host, farm, have, final=True)
            return None
        idle = not mine and not running
        free = [c for c in sorted(tab) if not tab[c]["procs"] and card_room(tab, c, HBM_NEED_MB)]
        if idle and free:
            if state.get("passes", 0) >= MAX_PASSES:
                post(name, host, farm, have, final=True)
                return None
            state["passes"], state["cards"], state["ns"] = state.get("passes", 0) + 1, free, SLOTS * len(free)
            todo = range(state["ns"])
        else:
            # A slot that stopped (a pause: the slot script takes no new chunk once GEN-STOP exists and ends) opens again
            # under its number where its card has room: a card without a process, or one of the keeper's with HBM left for
            # the slots that are missing there. Until 2026-12-10 only the first kind was opened again, and four pauses left
            # the part with 19 of its 24 slots.
            todo = []
            for c in sorted({state["cards"][i // SLOTS] for i in range(state.get("ns", 0))}):
                missing = [i for i in range(state.get("ns", 0)) if state["cards"][i // SLOTS] == c and i not in running]
                if c not in taken and missing and (c in free or card_room(tab, c, JOB_MB * len(missing))):
                    todo += missing
        for i in todo:
            if i not in running:
                launch_slot(drv, state["cards"][i // SLOTS], i, state["ns"], part)
                launched.append(i)
        if launched:
            say(f"{name}: {len(launched)} slots opened on card {state['cards']} ({len(ids) - n_done} of {len(ids)} ids to generate, pass {state.get('passes', 0)})")
    if n_done < len(ids) and not state.get("early_off") and (undealt >= EARLY_POST or os.path.isfile(f"{drv}/post_state.json")):
        how = post(name, host, farm, have)
        if how == "failed":
            state["post_fails"] = state.get("post_fails", 0) + 1
            if state["post_fails"] >= MAX_POST_FAILS:
                state["early_off"] = True
                say(f"{name}: {state['post_fails']} background re-checks failed in a row: no more early posts in this part, only the final one")
    led = ledger(drv)
    state.update({"t": time.time(), "ids": len(ids), "done": n_done, "undealt": undealt, "accepted": sum(v["accepted"] for v in led.values()),
                  "generators": len(mine), "slots": len(running), "cards_taken": taken, "paused": os.path.exists(stop),
                  "card_seconds": sum(v["seconds"] for v in led.values())})
    f.save(f"{drv}/drive.json", state)
    return state


# ---------------------------------------------------------------- posting
NO_RUN = "ledger: 0 completed runs"


def dealt_table(drv):
    """{id: outcome} of the episodes dealt with by earlier posts of a part ("pooled <class>" or why it was left out)."""
    return f.load(f"{drv}/dealt.json", {}) or {}


def judge(name, host, gids, rec, refused=()):
    """{gid: "pooled <class>" or why it was left out} for generated ids: a motion enters the pool when the generator
    accepted it, the re-check passed it (its rows are rec), the ledger holds exactly one completed run for it, and it has
    a class."""
    led, cls, out = ledger(f"{WORK}/drives/{name}/host{host}"), scanned(), {}
    for g in gids:
        if not rec.get(g, {}).get("recheck_passed"):
            out[g] = "re-check refused"
        elif led.get(g, {}).get("good", 0) != 1:
            n = led.get(g, {}).get("good", 0)
            out[g] = NO_RUN if n == 0 else f"ledger: {n} completed runs"
        elif cls.get(g) not in CLASSES:
            out[g] = f"class {cls.get(g)}"
        else:
            out[g] = f"pooled {cls[g]}"
    for g in refused:
        out[g] = "generator refused"
    return out


def send_pool(farm, out, where):
    """The pooled motions of out ({gid: outcome}) go behind the farm's queues; how many there are."""
    pool = {g: v[7:] for g, v in out.items() if v.startswith("pooled ")}
    if pool:
        pool_file = f"{where}/pool.txt"
        open(pool_file, "w").write("".join(f"{g} {c} {OUT}/episode_{g}\n" for g, c in sorted(pool.items())))
        e.addpool(farm, [pool_file])
    return len(pool)


def left_out(out):
    """{why: n} of the outcomes that are not pooled."""
    left = {}
    for v in out.values():
        if not v.startswith("pooled "):
            left[v] = left.get(v, 0) + 1
    return left


def finish_post(name, host, farm, state, dealt):
    """A background re-check has ended (or failed): its episodes are judged, the motions that pass go behind the farm's
    queues, and every episode of the post is recorded as dealt with."""
    drv = f"{WORK}/drives/{name}/host{host}"
    rows = f.load(f"{state['work']}/recheck.json")
    if rows is None:
        say(f"{name}: the background re-check of {len(state['accepted'])} episodes left no result after {(time.time() - state['t0']) / 60:.0f} min "
            f"(log {state['work']}/recheck.log); they are taken up again by a later post")
        os.replace(f"{drv}/post_state.json", f"{state['work']}/post_state_failed.json")
        return "failed"
    out = judge(name, host, state["accepted"], {r["id"]: r for r in rows}, state["refused"])
    n = send_pool(farm, out, state["work"])
    # An episode whose chunk of episodes is still running has its files but no line in the ledger yet (the chunk script
    # writes them when its process ends): it is not dealt with here, the next post takes it up again.
    dealt.update({str(g): v for g, v in out.items() if v != NO_RUN})
    f.save(f"{drv}/dealt.json", dealt)
    os.replace(f"{drv}/post_state.json", f"{state['work']}/post_state.json")
    say(f"{name}: early post done: {n} motions into the farm's queues; left out {left_out({g: v for g, v in out.items() if v != NO_RUN})}; "
        f"{sum(1 for v in out.values() if v == NO_RUN)} episode(s) wait for the end of their chunk; dealt with {len(dealt)} of the part so far")
    return "posted"


def post(name, host, farm, have=None, final=False):
    """Step 5. The final post (the part is over) deals with every episode of the part; an early post (final=False) with the
    episodes generated since the last post, once EARLY_POST of them wait. A motion enters the farm's queues
    (vla2_farm_ext.py addpool) when the generator accepted it, the on-disk re-check passed it (ops/vla3_recheck.sh, CPU),
    it has a class, and the ledger holds exactly one completed run for it; what an earlier post dealt with is not touched
    again. In an early post the re-check runs in the background, so that the rounds (and the yielding of cards) go on: a
    later round finds its result; the final post waits for it. A directory without its files was a process that was
    ended: when it is older than STALE_DIR_S it is moved to /data/halo/_to_delete/ and generated again."""
    root, drv = f"{WORK}/drives/{name}", f"{WORK}/drives/{name}/host{host}"
    ids = [int(x) for x in open(f"{root}/part{host}.txt").read().split()]
    os.makedirs(drv, exist_ok=True)
    q, dealt = f"{drv}/post_state.json", dealt_table(drv)
    state, done = f.load(q), None
    if state:
        while final and alive(state["pid"]) and time.time() - state["t0"] < 6 * 3600 and not os.path.isfile(f"{state['work']}/recheck.json"):
            time.sleep(10)
        if alive(state["pid"]) and not final:
            return "re-check running"
        done = finish_post(name, host, farm, state, dealt)
        if done == "failed":
            if not final:
                return "failed"
            done = None          # the final post takes the episodes of the failed one up again below (they are not dealt with)
    have = have_dirs()
    stamp, moved = time.strftime("%Y%m%d_%H%M%S"), []
    for g in ids:
        d = f"{OUT}/episode_{g}"
        try:
            age = time.time() - os.path.getmtime(d)
        except OSError:
            continue
        if str(g) in have and not whole(g) and age > STALE_DIR_S:
            os.makedirs(ASIDE, exist_ok=True)
            os.replace(d, f"{ASIDE}/episode_{g}_{stamp}")
            moved.append(g)
    if moved:
        have = have_dirs()
    # Until 2026-12-10 19:30 an early post recorded such episodes as dealt with and no later post looked at them again
    # (56 in the first three posts of the third batch): the ones whose ledger has a completed run by now leave the table
    # here and are dealt with below.
    led = ledger(drv)
    back = [g for g, v in dealt.items() if v == NO_RUN and led.get(int(g), {}).get("good", 0) >= 1]
    if back:
        for g in back:
            del dealt[g]
        f.save(f"{drv}/dealt.json", dealt)
        say(f"{name}: {len(back)} episode(s) that a post left out while their chunk was still running are taken up again")
    ok = {g for g in ids if complete(g, have)}
    new = [g for g in ids if g in ok and str(g) not in dealt]
    if not final and len(new) < EARLY_POST:
        return done            # None, or "posted" when a background re-check was finished at the top
    acc, refused = [], []
    for g in new:
        p = f"{OUT}/episode_{g}/meta.json"
        (acc if os.path.isfile(p) and json.load(open(p)).get("final_gen_accepted") else refused).append(g)
    say(f"{name}: {'part ' + str(host) + ' over:' if final else 'early post:'} {len(new)} episodes generated since the last post, "
        f"{len(acc)} accepted by the generator, {len(refused)} refused, {len(moved)} interrupted directories moved aside")
    out = {}
    if acc:
        work = f"{drv}/recheck_{stamp}"
        os.makedirs(work, exist_ok=True)
        open(f"{work}/accepted.txt", "w").write("".join(f"{g}\n" for g in acc))
        args = ["bash", RECHECK, OUT, f"{work}/accepted.txt", work, "32"]
        if final:
            r = sh(args, timeout=6 * 3600)
            lines = (r.stdout + r.stderr).strip().splitlines()
            say(f"{name}: {lines[-1][:200] if lines else 're-check: no output (rc ' + str(r.returncode) + ')'}")
            out = judge(name, host, acc, {r["id"]: r for r in (f.load(f"{work}/recheck.json", []) or [])}, refused)
            dealt.update({str(g): v for g, v in out.items()})
            send_pool(farm, out, work)
        else:
            with open(f"{work}/recheck.log", "w") as log:
                pr = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            f.save(q, {"work": work, "pid": pr.pid, "accepted": acc, "refused": refused, "t0": time.time()})
            say(f"{name}: re-check of the {len(acc)} accepted episodes started in the background")
            return "started"
    else:
        dealt.update({str(g): "generator refused" for g in refused})
    if not final:
        say(f"{name}: nothing accepted among the {len(new)} new episodes")
        return "posted"
    have = have_dirs()
    ok = {g for g in ids if complete(g, have)}
    dealt.update({str(g): "not generated" for g in ids if g not in ok})
    f.save(f"{drv}/dealt.json", dealt)
    pooled = {int(g): v[7:] for g, v in dealt.items() if v.startswith("pooled ")}
    seconds = sum(v["seconds"] for v in ledger(drv).values())
    open(f"{drv}/POSTED", "w").write(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    summary = {"ids": len(ids), "generated": len(ok),
               "accepted": sum(1 for v in dealt.values() if v not in ("not generated", "generator refused")),
               "pooled": len(pooled), "pooled_per_class": {c: sum(1 for x in pooled.values() if x == c) for c in CLASSES},
               "left_out": left_out(dealt), "job_seconds": seconds, "posted": time.strftime("%Y-%m-%dT%H:%M:%S")}
    f.save(f"{drv}/posted.json", summary)
    say(f"{name}: part {host} posted: {len(pooled)} motions into the farm's queues {summary['pooled_per_class']}; left out {summary['left_out']}; "
        f"{seconds / 3600:.2f} job hours (three jobs share a card)")
    return summary


# ---------------------------------------------------------------- datasets and one round
def datasets(farm):
    """The per-room part of ops/vla2_farm.py finish: it makes the merged sets only where none exists, so it is pointed at two
    directories that exist. A call is reported when it made a dataset. A room that ended with no counted clip gets none
    (its merge has no source and fails on every call), so it is reported once per keeper run, not with a traceback a
    round (2026-12-11: scene_000718, 332 such lines in one night)."""
    import contextlib
    import io
    skip = f"{WORK}/no_merge"
    os.makedirs(skip, exist_ok=True)
    datasets_root = f"{farm}/scene_*/dataset"
    had = set(glob.glob(datasets_root))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        f.finish(farm, f"{skip}/train", f"{skip}/eval")
    new = sorted(set(glob.glob(datasets_root)) - had)
    if new:
        lines = [l[-110:] for l in buf.getvalue().splitlines()
                 if l.strip() and not l.startswith((" ", "\t")) and "Traceback" not in l and "Error" not in l]      # not the lines of a traceback
        say(f"datasets of {len(new)} newly complete rooms ({' '.join(r.split('/')[-2][-3:] for r in new)}): " + " | ".join(lines)[-700:])
    said = datasets.__dict__.setdefault("said", set())
    for q in sorted(glob.glob(f"{farm}/scene_*/status.json")):
        room = os.path.dirname(q)
        if q in said or os.path.isdir(room + "/dataset") or (f.load(q) or {}).get("clips") != 0:
            continue
        said.add(q)
        st, why = f.load(room + "/state.json") or {}, {}
        for l in st.get("log", []):
            m = re.search(r"not counted \(([^:)]*)", l)
            if m:
                k = m.group(1).split(" by ")[0].strip()
                why[k] = why.get(k, 0) + 1
        say(f"{os.path.basename(room)} is complete with 0 counted clips and gets no dataset: {why}")


def open_drives(host):
    return [d for d in drives() if not os.path.isfile(f"{WORK}/drives/{d}/host{host}/POSTED")]


def cooling_down(host=0):
    """The newest posted part of this machine generated nothing (the cards did not take the jobs, say): no new drive for
    an hour, so that failing drives do not follow one another every few minutes."""
    newest = None
    for d in drives():
        q = f"{WORK}/drives/{d}/host{host}/posted.json"
        if os.path.isfile(q) and (newest is None or os.path.getmtime(q) > newest[0]):
            newest = (os.path.getmtime(q), f.load(q) or {})
    if newest and newest[1].get("generated") == 0 and time.time() - newest[0] < 3600:
        return max(0, int((newest[0] + 3600 - time.time()) / 60))
    return 0


def tick(farm, host):
    t0 = time.time()
    tab = card_table()
    report = {"t": t0, "host": HOSTNAME, "index": host}
    left = deficit = None
    if host == 0:
        plans, ahead, left, deficit = need_table(farm)
        report.update({"rooms_planned": len(plans["rooms"]), "rooms_ahead": ahead, "left": left, "deficit": deficit})
        mine_open = open_drives(0)
        cool = cooling_down()
        if cool:
            say(f"the last part posted generated nothing: no new drive for {cool} min more")
        elif not mine_open and short_classes(deficit, per_class(plans)):
            cand = cover(deficit)
            want = wanted(deficit)
            short = {c: want[c] - len(cand[c]) for c in CLASSES if len(cand[c]) < want[c]}
            if short:
                say(f"the scanned candidates do not cover the deficit after this round's scanning: short of {short}; no new drive")
            else:
                parts = 2 if other_host_live() else 1
                name, ids = new_drive(deficit, cand, parts)
                mine_open.append(name)
                say(f"drive {name}: {len(ids)} candidates for the deficit {deficit}" + ("" if parts == 2 else "; one part on this machine: the second has no free card"))
    else:
        mine_open = open_drives(host)
    if mine_open:
        st = drive_step(mine_open[0], host, farm, tab)
        if st:
            report["drive"] = dict(st, name=mine_open[0])
    if host == 0 and not (report.get("drive") and (report["drive"]["generators"] or report["drive"]["slots"])):
        datasets(farm)
    report["seconds"] = round(time.time() - t0, 1)
    report["cards"] = {c: {"taken": sorted({n for _, n, _ in t["procs"]}), "procs": len(t["procs"]), "hbm": t.get("hbm"), "aicore": t.get("aicore")}
                         for c, t in tab.items()}
    f.save(f"{WORK}/heartbeat_host{host}.json", report)
    return report


def loop(farm, host, seconds):
    os.makedirs(f"{WORK}/keeper", exist_ok=True)
    lock = open(f"{WORK}/keeper/host{host}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"a keeper of host {host} runs already (lock held)")
    open(f"{WORK}/keeper/host{host}.pid", "w").write(str(os.getpid()))
    say(f"keeper started: farm {farm}, host {host}, a round every {seconds} s while a drive runs")
    while not os.path.exists(f"{WORK}/KEEPER-STOP"):
        try:
            rep = tick(farm, host)
        except (Exception, SystemExit) as ex:     # one bad round must not end the keeper (SystemExit: the farm scripts' stop)
            say(f"round error: {ex!r}")
            traceback.print_exc()
            rep = {}
        d = rep.get("drive") or {}
        wait = seconds if d.get("generators") or d.get("slots") else max(seconds, 120)
        for _ in range(int(wait)):
            time.sleep(1)
            if os.path.exists(f"{WORK}/KEEPER-STOP"):
                break
    say("KEEPER-STOP seen, keeper ends (the slots and generator processes it opened are left running)")


def status(farm):
    plans, queues = f.load(f"{farm}/plan.json"), f.load(f"{farm}/queue.json")
    cursor = e.replay(plans, queues, {c: 0 for c in CLASSES})
    taken = taken_up(farm, plans)
    n_ok = n_eval = clips = 0
    for r in plans["rooms"]:
        st = f.load(f"{farm}/{r}/status.json")
        if st:
            n_ok += 1
            n_eval += bool(st.get("eval"))
            clips += st.get("clips", 0)
    ahead = len(plans["rooms"]) - taken
    need = per_class(plans)
    left = {c: len(queues[c]) - cursor[c] for c in CLASSES}
    print(f"farm {farm}: rooms planned {len(plans['rooms'])}, taken up {taken}, complete {n_ok} ({n_eval} of them held out) with {clips} clips; "
          f"{ahead} planned and not taken up (the keeper holds {LOOKAHEAD})")
    print("motions behind the plan per class (a room takes; short of the lookahead): " +
          "; ".join(f"{c} {left[c]} ({need[i]}; {max(0, (LOOKAHEAD - ahead) * need[i] - left[c])})" for i, c in enumerate(CLASSES)))
    fp = open(f"{farm}/farm.pid").read().strip() if os.path.isfile(f"{farm}/farm.pid") else ""
    print(f"farm loop: pid {fp or '-'} {'alive' if fp and alive(int(fp)) else 'NOT RUNNING'}")
    try:
        tab = card_table()
        for c in sorted(tab):
            t = tab[c]
            u, tot = t.get("hbm", (0, 0))
            print(f"card {c}: " + (", ".join(sorted({n for _, n, _ in t['procs']})) or "no process") +
                  f"; HBM {u / 1024:.1f} of {tot / 1024:.0f} GB used; AICore {t.get('aicore', 0):.0f}%; power {t.get('power_w', 0):.0f} W")
    except Exception as ex:
        print(f"cards not read: {ex!r}")
    for h in (0, 1):
        pid = open(f"{WORK}/keeper/host{h}.pid").read().strip() if os.path.isfile(f"{WORK}/keeper/host{h}.pid") else ""
        beat = f.load(f"{WORK}/heartbeat_host{h}.json")
        age = f"{(time.time() - beat['t']) / 60:.0f} min ago ({beat.get('host')})" if beat else "never"
        # The pid file is this machine's own when the heartbeat says so. Another machine's pid means nothing here: that
        # keeper is judged by its heartbeat (a round every two minutes at the most). 2026-12-10 this line said "dead" for
        # a keeper that ran, and nothing for one that had not run for 35 minutes.
        here = bool(beat) and beat.get("host") == HOSTNAME
        live = bool(pid) and alive(int(pid)) if here else bool(beat) and time.time() - beat["t"] < 300
        where = "" if here or not beat else f" (on {beat.get('host')}, by its heartbeat)"
        print(f"keeper host {h}: pid {pid or '-'} {'alive' if live else 'NOT RUNNING'}{where}; last round {age}")
        for d in drives():
            drv = f"{WORK}/drives/{d}/host{h}"
            posted, st = f.load(f"{drv}/posted.json"), f.load(f"{drv}/drive.json", {})
            if posted:
                print(f"  drive {d} part {h}: posted {posted['pooled']} motions {posted['pooled_per_class']}, {posted['generated']} generated of {posted['ids']}, "
                      f"{posted['job_seconds'] / 3600:.2f} job hours, at {posted['posted'][11:16]}")
            elif st:
                dealt = dealt_table(drv)
                pooled = sum(1 for v in dealt.values() if v.startswith("pooled "))
                print(f"  drive {d} part {h}: {st['done']} of {st['ids']} generated, {pooled} motions pooled so far (dealt with {len(dealt)}), "
                      f"{'re-check in the background, ' if os.path.isfile(drv + '/post_state.json') else ''}slots {st['slots']}, generators {st['generators']}, "
                      f"pass {st.get('passes')}, {'PAUSED ' if st.get('paused') else ''}cards taken by others {sorted(st['cards_taken'])}, {st['card_seconds'] / 3600:.2f} job hours")
    for d in drives():
        root = f"{WORK}/drives/{d}"
        if not os.path.isfile(f"{root}/host0/drive.json"):
            dr = f.load(f"{root}/drive.json", {})
            print(f"  drive {d}: {dr.get('ids')} candidates {dr.get('per_class')}, made {dr.get('created')}, not started")
    have, rows = have_dirs(), scanned()
    cand = candidates(rows, have, reserved_ids())
    print("scanned scenarios never generated and in no drive, per class: " + str({c: len(cand[c]) for c in CLASSES}) +
          f" ({len({g // 1000 for g in rows})} shards scanned)")


def main():
    cmd = sys.argv[1]
    farm = sys.argv[2].rstrip("/") if len(sys.argv) > 2 and sys.argv[2].startswith("/") else "/data/halo/diag/vla2/farm_ext"
    host = int(sys.argv[3]) if cmd in ("tick", "loop", "post") and len(sys.argv) > 3 else 0
    if cmd == "status":
        status(farm)
    elif cmd == "tick":
        print(json.dumps(tick(farm, host), indent=1, default=str)[:2500])
    elif cmd == "loop":
        loop(farm, host, int(sys.argv[4]) if len(sys.argv) > 4 else 60)
    elif cmd == "post":
        open_ = open_drives(host)
        post(open_[0], host, farm) if open_ else say(f"no open drive for host {host}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
