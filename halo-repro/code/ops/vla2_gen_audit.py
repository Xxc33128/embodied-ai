#!/usr/bin/env python3
"""Second trajectory batch, audit of one machine's drive (host side, standard library only).

  python3 /data/halo/ops/vla2_gen_audit.py D FIRST LAST

Reconciles the drive directory D with the episode directory: which ids of FIRST..LAST the ledger reports (start and
end events, the generator's verdict), which have an episode directory, and which the chunk slots never visited
(neither event nor directory). Writes the never-visited ids to D/ids_missing.txt, one per line.
"""
import json
import os
import re
import sys
from collections import Counter

OUT = "/data/halo/data/motion/vla_sit5k_b"


def main():
    d, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ends, starts, bad = {}, set(), 0
    for line in open(f"{d}/card_seconds.jsonl"):
        try:
            r = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if r.get("kind") != "gen" or not first <= r.get("id", -1) <= last:
            continue
        (ends.__setitem__(r["id"], r) if r.get("event") == "end" else starts.add(r["id"]))
    dirs = {int(x[8:]) for x in os.listdir(OUT) if x.startswith("episode_")}
    allids = set(range(first, last + 1))
    missing = sorted(allids - set(ends) - starts - dirs)
    verdict = Counter(r["accepted"] for r in ends.values())
    generated = sum_generated = 0
    slot_dir = f"{d}/slots2"
    per_slot = []
    if os.path.isdir(slot_dir):
        for f in sorted(os.listdir(slot_dir)):
            m = re.search(r"generated (\d+) ids", open(f"{slot_dir}/{f}").read())
            if m:
                per_slot.append(int(m.group(1)))
    print(f"{d}: end events {len(ends)} {dict(verdict)}; unparsable ledger lines {bad}; episode dirs in range {len(allids & dirs)}")
    print(f"  ids with neither event nor directory: {len(missing)} (written to ids_missing.txt); slots2 reports {sum(per_slot)} ids over {len(per_slot)} slots, per slot {min(per_slot) if per_slot else 0}-{max(per_slot) if per_slot else 0}")
    with open(f"{d}/ids_missing.txt", "w") as fh:
        fh.write("".join(f"{g}\n" for g in missing))


if __name__ == "__main__":
    main()
