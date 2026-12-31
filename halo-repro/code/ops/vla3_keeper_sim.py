#!/usr/bin/env python3
"""Simulation of ops/vla3_keeper.py's drive logic (drive_step) with fake cards, processes and launches; nothing touches a
card, a slot or the farm. Run it on the Ascend machine next to the keeper (2026-12-09):
  cd /data/halo/ops && python3 /data/halo/ops/vla3_keeper_sim.py      -> SIMULATION-OK, or the assertion that failed
It walks through: all cards taken by others; two cards free (pass 1 opens three slots per free card over the whole
part); another user's process appears on a card of the keeper (part paused, only the keeper's processes on that card
are ended); resumed while that card is still taken; the card is free again (the slots that stopped open again under
the same numbers); a slot of a card that keeps working has stopped (opened again when the card has HBM left for it,
not when it has not); a process of the keeper's that has just ended is still listed (nobody's: nothing is paused);
the same for one that is ending -- alive, but without its memory map (nobody's too: nothing is paused or ended), while
another user's process that is alive is taken as before;
the pass ends with nothing generated; passes 2 and 3; then the part is posted as over. Both ways of ending a part
must ask for the post that deals with the rest (final=True): on 2026-12-10 the part of a night was generated in full
and nothing was posted, because the calls did not say so and the rest was under EARLY_POST.
A part file holds the classes in turns (first of each class, second of each, ...): every stretch of it holds them
evenly, each slot keeps to one class, and the parts still share every class in halves.
"""
import json
import os
import shutil
import sys
import time
sys.path.insert(0, "/data/halo/ops")
import vla3_keeper as k

shutil.rmtree("/data/halo/diag/vla3/_sim", ignore_errors=True)
k.WORK = "/data/halo/diag/vla3/_sim/work"
os.makedirs(f"{k.WORK}/drives/dtest", exist_ok=True)
open(f"{k.WORK}/drives/dtest/part0.txt", "w").write("".join(f"{g}\n" for g in range(60000, 60048)))
calls = {"launch": [], "end": [], "post": []}
mine_state, slots_state, foreign_cards = {"procs": []}, {"running": set()}, set(range(8))
k.launch_slot = lambda drv, card, n, ns, part: calls["launch"].append((card, n, ns))
def fake_end(pids):
    calls["end"].append(list(pids))
    mine_state["procs"][:] = [m for m in mine_state["procs"] if m[0] not in pids]
    return "ended on SIGTERM (sim)"
k.end_processes = fake_end
k.post = lambda name, host, farm, have=None, final=False: calls["post"].append((name, host, final))
k.with_env = lambda marker: list(mine_state["procs"])
k.slots_running = lambda drv: set(slots_state["running"])
k.have_dirs = lambda: set()
dead, ghost, extra_used = set(), {}, {}       # processes not alive; a process of the keeper's that ended and is still listed; HBM used by nobody listed
ending = {}                                   # a process of the keeper's that is ending: alive, listed with its HBM, but without a memory map
k.alive = lambda p: p not in dead
k.memoryless = lambda p: p in ending.values()
def table():      # what npu-smi would list: the others' process on the cards they took, the keeper's processes on theirs
    t = {}
    for c in range(8):
        procs = ([(1000 + c, "rayWorkerDict", 40000)] if c in foreign_cards else []) + [(p, "python", 18000) for p, cc in mine_state["procs"] if cc == c]
        if ghost.get("card") == c:
            procs.append((ghost["pid"], "python", 18000))
        if ending.get("card") == c:
            procs.append((ending["pid"], "python", 18000))
        t[c] = {"procs": procs, "hbm": (40000 if c in foreign_cards else 18000 * len(procs) + extra_used.get(c, 0), 65536), "aicore": 50}
    return t
farm = "/data/halo/diag/vla2/farm_ext"
def step(title):
    before = {x: len(calls[x]) for x in calls}
    st = k.drive_step("dtest", 0, farm, table())
    new = {x: calls[x][before[x]:] for x in calls}
    print(f"{title}: " + (str({x: st.get(x) for x in ('passes', 'cards', 'ns', 'generators', 'slots', 'paused', 'pidns', 'cards_taken')}) if st else "posted") +
          f" | launches {new['launch']} | ended {new['end']} | posted {new['post']}")
    return st, new
st, new = step("1 all cards taken"); assert not new["launch"] and not st["paused"] and not st.get("passes") and len(st["cards_taken"]) == 8
foreign_cards = {0, 1, 3, 4, 6, 7}
st, new = step("2 cards 2 and 5 free")
assert new["launch"] == [(2, 0, 6), (2, 1, 6), (2, 2, 6), (5, 3, 6), (5, 4, 6), (5, 5, 6)] and st["passes"] == 1
slots_state["running"] = {0, 1, 2, 3, 4, 5}; mine_state["procs"] = [(5001, 2), (5002, 2), (5003, 2), (5004, 5), (5005, 5), (5006, 5)]
st, new = step("3 running, nothing new"); assert not new["launch"] and st["pidns"] == "host" and sorted(st["cards_taken"]) == [0, 1, 3, 4, 6, 7]
foreign_cards.add(2)
st, new = step("3b another user's process appears on card 2")
assert sorted(new["end"][0]) == [5001, 5002, 5003] and st["paused"] and os.path.isfile(f"{k.WORK}/drives/dtest/host0/GEN-STOP") and not new["launch"]
slots_state["running"] = {3, 4, 5}
st, new = step("4 next round: resumed while card 2 is still taken")
assert not st["paused"] and not os.path.exists(f"{k.WORK}/drives/dtest/host0/GEN-STOP") and not new["launch"] and sorted(st["cards_taken"]) == [0, 1, 2, 3, 4, 6, 7]
foreign_cards.discard(2)
st, new = step("5 card 2 free again: its slots open again under the same numbers"); assert new["launch"] == [(2, 0, 6), (2, 1, 6), (2, 2, 6)]
others = [0, 1, 3, 4, 6, 7]          # the cards others hold from here on
mine_state["procs"] = [(5001, 2), (5002, 2), (5004, 5), (5005, 5), (5006, 5)]; slots_state["running"] = {0, 1, 3, 4, 5}
st, new = step("5b slot 2 of card 2 stopped while cards 2 and 5 keep working")
assert new["launch"] == [(2, 2, 6)] and not new["end"] and not st["paused"] and sorted(st["cards_taken"]) == others
slots_state["running"] = {0, 1, 2, 3, 4}; extra_used[5] = 20000
mine_state["procs"] = [(5001, 2), (5002, 2), (5003, 2), (5004, 5), (5005, 5)]
st, new = step("5c card 5 has 9.5 GB of HBM left: not enough for the stopped slot 5")
assert not new["launch"] and not new["end"] and sorted(st["cards_taken"]) == others
extra_used.clear()
st, new = step("5d the 20 GB are gone: slot 5 opens"); assert new["launch"] == [(5, 5, 6)]
slots_state["running"] = {0, 1, 2, 3, 4, 5}; dead.add(5003); mine_state["procs"] = [(5001, 2), (5002, 2), (5004, 5), (5005, 5)]   # 5003 ended: not in the keeper's list any more
ghost.update({"pid": 5003, "card": 2})
st, new = step("5e a process of the keeper's that ended is still listed on card 2")
assert not new["launch"] and not new["end"] and not st["paused"] and sorted(st["cards_taken"]) == others
ending.update({"pid": 5007, "card": 5})
st, new = step("5h a process of the keeper's that is ending (alive, no memory map) is still listed on card 5")
assert not new["launch"] and not new["end"] and not st["paused"] and sorted(st["cards_taken"]) == others
foreign_cards.add(2)
st, new = step("5f another user's process is on card 2 as well: taken, and the keeper's processes there are ended")
assert st["paused"] and sorted(new["end"][0]) == [5001, 5002] and sorted(st["cards_taken"]) == [0, 1, 2, 3, 4, 6, 7]
foreign_cards.discard(2); ghost.clear(); ending.clear(); slots_state["running"] = {3, 4, 5}
st, new = step("5g the other's process is gone and nothing of the keeper's is on card 2: resumed, the three slots open again")
assert not st["paused"] and new["launch"] == [(2, 0, 6), (2, 1, 6), (2, 2, 6)]
mine_state["procs"] = []; slots_state["running"] = set(); foreign_cards = set(range(8))
st, new = step("6 everything ended, all cards taken"); assert not new["launch"] and st["passes"] == 1
foreign_cards = {0, 1, 3, 4, 6, 7}
st, new = step("7 cards 2 and 5 free: pass 2"); assert st["passes"] == 2 and len(new["launch"]) == 6
st, new = step("8 pass 3"); assert st["passes"] == 3 and len(new["launch"]) == 6
st, new = step("9 no fourth pass: posted"); assert st is None and new["post"] == [("dtest", 0, True)]
# a part in which every id is generated: the post that deals with the rest is asked for at once, as the final one
os.makedirs(f"{k.WORK}/drives/dtest2", exist_ok=True)
open(f"{k.WORK}/drives/dtest2/part0.txt", "w").write("".join(f"{g}\n" for g in range(61000, 61048)))
ids2 = {str(g) for g in range(61000, 61048)}
k.have_dirs, k.whole = lambda: set(ids2), lambda g: True
before = len(calls["post"])
st = k.drive_step("dtest2", 0, farm, table())
assert st is None and calls["post"][before:] == [("dtest2", 0, True)] and os.path.isfile(f"{k.WORK}/drives/dtest2/host0/drive.json") is False, calls["post"][before:]
print("10 every id generated: the final post is asked for at once")
need = [18, 18, 18, 18]           # 16 clips and 2 spares of a class to a room
assert k.short_classes({"L_clear": 450, "R_clear": 449, "L_near": 0, "R_near": 25 * 18}, need) == ["L_clear", "R_near"]
assert k.short_classes({"L_clear": 449, "R_clear": 1, "L_near": 17, "R_near": 0}, need) == []
assert k.short_classes({"L_clear": 450, "R_clear": 900, "L_near": 450, "R_near": 450}, need) == list(k.CLASSES)
print("11 a drive is due when a class is 25 rooms short or more, not for a few candidates")
# how a drive is split: one part per machine that can generate now; the other machine's part file is empty otherwise
cand = {c: [70000 + 1000 * i + j for j in range(300)] for i, c in enumerate(k.CLASSES)}
big = {c: 1600 for c in k.CLASSES}
def parts_of(name):
    return [list(map(int, open(f"{k.WORK}/drives/{name}/part{h}.txt").read().split())) for h in (0, 1)]
cls_of = {g: c for c in k.CLASSES for g in cand[c]}
name, ids = k.new_drive(big, cand, 2)
p0, p1 = parts_of(name)
assert sorted(p0 + p1) == ids and len(p0) == len(p1) and not set(p0) & set(p1), (len(p0), len(p1), len(ids))
for p in (p0, p1):
    seq = [cls_of[g] for g in p]
    assert seq[:8] == list(k.CLASSES) * 2, seq[:8]                                                  # the classes alternate
    for ns in (24, 21):                                                                             # every stretch of four slot widths: as many of each class
        for a in range(0, len(p) - 4 * ns + 1, 4 * ns):
            assert all(seq[a:a + 4 * ns].count(c) == ns for c in k.CLASSES), (ns, a, {c: seq[a:a + 4 * ns].count(c) for c in k.CLASSES})
    assert len({cls_of[g] for g in p[0::24]}) == 1 and p[0::24] == sorted(p[0::24])                 # with 24 slots a slot keeps to one class, in id order
name, ids = k.new_drive(big, cand, 1)
p0, p1 = parts_of(name)
assert sorted(p0) == ids and p1 == [] and json.load(open(f"{k.WORK}/drives/{name}/drive.json"))["parts"] == 1
assert [cls_of[g] for g in p0[:8]] == list(k.CLASSES) * 2 and sorted(map(int, open(f"{k.WORK}/drives/{name}/list.txt").read().split())) == ids
hb = f"{k.WORK}/heartbeat_host1.json"
taken = {"t": time.time(), "host": "other", "index": 1, "cards": {str(c): {"taken": ["vllm"], "procs": 1, "hbm": [58000, 65536], "aicore": 0} for c in range(8)}}
assert k.other_host_live() is False                                   # no heartbeat: no keeper there
for case, live in ((dict(taken, t=time.time() - 3600), False),        # stale
                   (taken, False),                                     # fresh, every card taken by others
                   (dict(taken, cards=dict(taken["cards"], **{"3": {"taken": [], "procs": 0, "hbm": [3462, 65536], "aicore": 0}}), drive={}), True),   # one free card
                   (dict(taken, drive={"slots": 3, "generators": 6}), True)):                                                          # its own work is running
    json.dump(case, open(hb, "w"))
    assert k.other_host_live() is live, live
os.remove(hb)
print("12 a drive is split over the machines that can generate now (the other one's part file is empty); the classes alternate along a part")
shutil.rmtree("/data/halo/diag/vla3/_sim")
print("SIMULATION-OK (test directory removed)")
