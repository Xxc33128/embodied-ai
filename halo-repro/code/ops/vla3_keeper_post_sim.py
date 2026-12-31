#!/usr/bin/env python3
"""Simulation of ops/vla3_keeper.py's posting (post) with fake episodes, a fake re-check and a fake farm queue; nothing
touches the motion root, the farm or a card. Run it next to the keeper (2026-12-10):
  cd /data/halo/ops && python3 /data/halo/ops/vla3_keeper_post_sim.py     -> POST-SIMULATION-OK, or the assertion that failed
It walks through: an early post of 820 generated episodes (some refused by the generator, some by the re-check, one with
two completed runs in the ledger, one without a class, one whose chunk is still running and so has no line in the ledger
yet, one that an earlier version of the keeper had left out that way, one interrupted directory that is old and one that
is being written) -> the re-check runs in the background -> a round while it runs -> its result is judged and pooled, the
episode of the running chunk is left for a later post; a second early post with too few new episodes does nothing; the
final post deals with the rest, including the episode of the chunk that has ended by then and ids never generated; then
a re-check that fails leaves what was dealt with untouched.
"""
import json
import os
import shutil
import sys
import time

sys.path.insert(0, "/data/halo/ops")
import vla3_keeper as k    # noqa: E402

T = "/data/halo/diag/vla3/_post_sim"
shutil.rmtree(T, ignore_errors=True)
os.makedirs(T)
k.WORK, k.OUT, k.ASIDE = f"{T}/work", f"{T}/out", f"{T}/aside"
k.ROOTS = (k.OUT,)
k.scanned = lambda: {g: ("invalid" if g == 90007 else k.CLASSES[g % 4]) for g in range(90000, 91000)}
sent = []
k.e.addpool = lambda farm, files: sent.extend(open(files[0]).read().splitlines())
fake = f"{T}/fake_recheck.sh"
open(fake, "w").write(r'''#!/bin/bash
sleep 3
[ "$1" = "fail" ] && exit 1
echo "[" > "$3/recheck.json"
first=1
while read -r g; do
  [ -n "$g" ] || continue
  if [ $first = 1 ]; then first=0; else echo "," >> "$3/recheck.json"; fi
  p=false; [ $((g % 5)) -ne 0 ] && p=true
  echo "{\"id\": $g, \"generator_accepted\": true, \"recheck_passed\": $p}" >> "$3/recheck.json"
done < "$2"
echo "]" >> "$3/recheck.json"
echo "fake re-check done"
''')
os.chmod(fake, 0o755)
k.RECHECK = fake
drv = f"{k.WORK}/drives/psim/host0"
os.makedirs(drv)
os.makedirs(k.OUT)
open(f"{k.WORK}/drives/psim/part0.txt", "w").write("".join(f"{g}\n" for g in range(90000, 91000)))
led = open(f"{drv}/card_seconds.jsonl", "w")


def episode(g, accepted, complete=True, old=False, ledger=True):
    d = f"{k.OUT}/episode_{g}"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/g1_qpos.npy", "w").write("x")
    if complete:
        open(f"{d}/episode_spec.json", "w").write("{}")
        json.dump({"final_gen_accepted": accepted}, open(f"{d}/meta.json", "w"))
        if ledger:          # the chunk script writes the ledger when its process ends: an episode of a chunk that still runs has none
            for _ in range(2 if g == 90003 else 1):
                led.write(json.dumps({"kind": "gen", "id": g, "event": "end", "accepted": str(accepted), "seconds": 60}) + "\n")
    if old:
        os.utime(d, (time.time() - 1500, time.time() - 1500))


episode(90850, True, complete=False)                # interrupted: older than the threshold at every post below
for g in range(90000, 90820):
    episode(g, g % 11 != 0, ledger=(g != 90818))          # 820 generated; every 11th refused by the generator; 90818's chunk still runs
json.dump({"90819": k.NO_RUN}, open(f"{drv}/dealt.json", "w"))       # what the keeper's version before 19:30 left behind for such an episode
# the shared disk does not keep an age set by hand on a directory (it falls back to the real one within seconds), so the
# threshold is lowered instead and the old directory is simply waited for: 90850 is 150 s old when the posts begin, the
# one being written is made right before them and is minutes younger at the last of them
k.STALE_DIR_S = 120
time.sleep(max(0, k.STALE_DIR_S + 30 - (time.time() - os.path.getmtime(f"{k.OUT}/episode_90850"))))
episode(90851, True, complete=False)                # being written right now: left alone
led = open(f"{drv}/card_seconds.jsonl", "a")
how = k.post("psim", 0, "FARM", None, final=False)
assert how == "started" and os.path.isfile(f"{drv}/post_state.json"), how
how = k.post("psim", 0, "FARM", None, final=False)
assert how == "re-check running", how
how = None
for _ in range(120):                      # the fake re-check runs as long as it runs
    time.sleep(2)
    how = k.post("psim", 0, "FARM", None, final=False)
    if how != "re-check running":
        break
assert how == "posted", how
dealt = k.dealt_table(drv)
assert len(dealt) == 819 and "90818" not in dealt, (len(dealt), dealt.get("90818"))          # 90818 waits for the end of its chunk
assert dealt["90819"].startswith("pooled "), dealt["90819"]                                  # taken up again and pooled
assert not os.path.exists(f"{drv}/post_state.json")
assert not os.path.isdir(f"{k.OUT}/episode_90850") and len(os.listdir(k.ASIDE)) == 1, "the old interrupted directory was not moved aside"
assert os.path.isdir(f"{k.OUT}/episode_90851"), "a directory being written was moved aside"
pool = [int(l.split()[0]) for l in sent]
assert len(pool) == len(set(pool)) == sum(1 for v in dealt.values() if v.startswith("pooled "))
assert dealt["90001"] == f"pooled {k.CLASSES[90001 % 4]}" and dealt["90013"] == "generator refused" and dealt["90005"] == "re-check refused", (dealt["90001"], dealt["90013"], dealt["90005"])   # every 11th id is refused by the fake generator: 90013, not 90011
assert dealt["90003"].startswith("ledger: 2") and dealt["90007"] == "class invalid", (dealt["90003"], dealt["90007"])
assert all(l.split()[1] == k.CLASSES[int(l.split()[0]) % 4] and l.split()[2] == f"{k.OUT}/episode_{l.split()[0]}" for l in sent)
print(f"early post: {len(pool)} motions pooled, left out {k.left_out(dealt)}")
led = open(f"{drv}/card_seconds.jsonl", "a")
for g in range(90820, 90850):
    episode(g, g % 11 != 0)
led.close()
assert k.post("psim", 0, "FARM", None, final=False) is None, "an early post with too few new episodes did something"
led = open(f"{drv}/card_seconds.jsonl", "a")
episode(90818, True)                                   # its chunk has ended: the ledger has its run
led.close()
summary = k.post("psim", 0, "FARM", None, final=True)
dealt = k.dealt_table(drv)
assert summary["ids"] == 1000 and summary["generated"] == 850 and len(dealt) == 1000, (summary["ids"], summary["generated"], len(dealt))
assert summary["left_out"].get("not generated") == 150 and os.path.isfile(f"{drv}/POSTED"), summary
assert dealt["90818"] == f"pooled {k.CLASSES[90818 % 4]}", dealt["90818"]          # the chunk has ended: pooled by the final post
pool = [int(l.split()[0]) for l in sent]
assert len(pool) == len(set(pool)) == summary["pooled"] and summary["pooled"] == sum(1 for v in dealt.values() if v.startswith("pooled "))
print(f"final post: {summary}")

# a re-check that fails
k.WORK = f"{T}/work2"
shutil.rmtree(k.WORK, ignore_errors=True)
drv = f"{k.WORK}/drives/psim/host0"
os.makedirs(drv)
open(f"{k.WORK}/drives/psim/part0.txt", "w").write("".join(f"{g}\n" for g in range(90000, 90900)))
led = open(f"{drv}/card_seconds.jsonl", "w")
for g in range(90000, 90810):
    episode(g, True)
led.close()
json.dump({"90003": k.NO_RUN, "90004": "pooled L_near"}, open(f"{drv}/dealt.json", "w"))     # one left out by the old version, one pooled
sent.clear()
k.RECHECK = f"{T}/fail.sh"
open(k.RECHECK, "w").write("#!/bin/bash\nexit 1\n")
os.chmod(k.RECHECK, 0o755)
assert k.post("psim", 0, "FARM", None, final=False) == "started"
for _ in range(30):
    time.sleep(1)
    how = k.post("psim", 0, "FARM", None, final=False)
    if how != "re-check running":
        break
assert how == "failed" and not os.path.exists(f"{drv}/post_state.json") and not sent, how
assert k.dealt_table(drv) == {"90004": "pooled L_near"}, k.dealt_table(drv)         # the left-out one was taken out of the table, the pooled one stays
shutil.rmtree(T)
print("POST-SIMULATION-OK (test directory removed)")
