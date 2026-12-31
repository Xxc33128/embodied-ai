#!/usr/bin/env python3
"""Second trajectory batch: list the ids of one machine's range that a corrected chunk-form drive has to (re)generate
(host side, standard library only).   python3 vla2_gen_fixup.py D FIRST LAST

Two kinds, both from the first chunk-form run (ops/vla2_gen_slot3.sh tells the story): ids never visited (neither a
ledger event nor an episode directory) and ids generated twice (two end events). The directories of the twice-generated
ids are not trusted (two processes wrote the same files within minutes of each other): they are moved, not deleted, to
/data/halo/data/motion/_to_delete/vla_sit5k_b_twice_<time>/ and the ids go on the list. Writes D/ids_fixup.txt.
"""
import json
import os
import shutil
import sys
import time
from collections import defaultdict

OUT = "/data/halo/data/motion/vla_sit5k_b"


def main():
    d, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ends = defaultdict(list)
    for line in open(f"{d}/card_seconds.jsonl"):
        r = json.loads(line)
        if r.get("kind") == "gen" and r.get("event") == "end" and first <= r.get("id", -1) <= last:
            ends[r["id"]].append(r)
    dirs = {int(x[8:]) for x in os.listdir(OUT) if x.startswith("episode_")}
    allids = set(range(first, last + 1))
    never = sorted(allids - set(ends) - dirs)
    twice = sorted(g for g, rs in ends.items() if len(rs) > 1)
    once = sorted(g for g, rs in ends.items() if len(rs) == 1 and g in dirs)
    gone = f"/data/halo/data/motion/_to_delete/vla_sit5k_b_twice_{time.strftime('%Y%m%d_%H%M%S')}"
    moved = 0
    for g in twice:
        src = f"{OUT}/episode_{g}"
        if os.path.isdir(src):
            os.makedirs(gone, exist_ok=True)
            shutil.move(src, f"{gone}/episode_{g}")
            moved += 1
    fix = sorted(set(never) | set(twice))
    with open(f"{d}/ids_fixup.txt", "w") as fh:
        fh.write("".join(f"{g}\n" for g in fix))
    print(f"{d}: ids {len(allids)}; generated exactly once with a directory {len(once)}; never visited {len(never)}; "
          f"generated twice {len(twice)} (directories moved to _to_delete: {moved}); to (re)generate {len(fix)} -> ids_fixup.txt")
    print(f"  verdicts of the once-generated: accepted {sum(ends[g][0]['accepted'] == 'True' for g in once)}")


if __name__ == "__main__":
    main()
