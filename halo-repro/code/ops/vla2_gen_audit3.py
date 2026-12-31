#!/usr/bin/env python3
"""Second trajectory batch: ids with more than one end event in a drive's ledger (host side, standard library only).
   python3 vla2_gen_audit3.py D [N]      prints how many, and for the first N the records (as clock times)"""
import json
import sys
import time
from collections import defaultdict


def main():
    d = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    ends, starts = defaultdict(list), defaultdict(list)
    for line in open(f"{d}/card_seconds.jsonl"):
        r = json.loads(line)
        if r.get("kind") != "gen":
            continue
        (ends if r.get("event") == "end" else starts)[r["id"]].append(r)
    dup = {g: rs for g, rs in ends.items() if len(rs) > 1}
    dup_s = {g: rs for g, rs in starts.items() if len(rs) > 1}
    print(f"{d}: end lines {sum(len(v) for v in ends.values())}, unique ids {len(ends)}, ids with several end events {len(dup)}, ids with several start events {len(dup_s)}")
    clock = lambda t: time.strftime("%H:%M:%S", time.localtime(t))
    for g in sorted(dup)[:n]:
        print(f"  id {g}: " + " | ".join(f"{clock(r['t0'])}-{clock(r.get('t1', 0))} card {r['card']} s {r['seconds']} acc {r['accepted']} rc {r['rc']}" for r in dup[g]))


if __name__ == "__main__":
    main()
