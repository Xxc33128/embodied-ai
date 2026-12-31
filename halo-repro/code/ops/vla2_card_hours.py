#!/usr/bin/env python3
"""Card time of the VLA data-scale wave from the farm's ledger (host side of NPU-A, standard library only; 2026-12-03).

  python3 /data/halo/ops/vla2_card_hours.py                      every end row, grouped
  python3 /data/halo/ops/vla2_card_hours.py --until 2026-12-03T13:00   rows that ended before a local time
  python3 /data/halo/ops/vla2_card_hours.py --json OUT             and the groups as JSON (for the receipt)

The ledger is RUN_DIR/card_seconds.jsonl: one row at the start and one at the end of every training arm and evaluation
on a card (ops/vla2_scale_train2.sh, ops/vla2_scale_eval.sh): kind, host, card, arm, seconds, rc, and for evaluations
the evaluation set (set) and the tag of a side run. Groups: kind, data size, final weights or snapshot.
"""
import collections
import json
import re
import sys
import time

R = "/data/halo/diag/vla2/farm5k"


def group(r):
    m = re.match(r"vla_d(\d+)_s(\d+)(?:_u(\d+))?$", r.get("arm", ""))
    if r.get("kind") == "eval":
        return "eval", (r.get("set") or "v1") + ("+" + r["tag"] if r.get("tag") else ""), ("snapshot" if m and m.group(3) else "final") if m else "other"
    return "train", ("d" + m.group(1) if m else r.get("arm", "?")), "snapshot" if m and m.group(3) else "final"


def main():
    until = time.mktime(time.strptime(sys.argv[sys.argv.index("--until") + 1], "%Y-%m-%dT%H:%M")) if "--until" in sys.argv else 10 ** 12
    rows = [json.loads(l) for l in open(f"{R}/card_seconds.jsonl") if l.strip()]
    end = [r for r in rows if r.get("event") == "end" and r.get("t1", 0) <= until]
    tot = collections.defaultdict(lambda: [0, 0.0, 0])
    for r in end:
        g = tot[group(r)]
        g[0] += 1; g[1] += r.get("seconds", 0); g[2] += r.get("rc", 0) != 0
    print("end rows %d of %d%s; last end %s" % (len(end), sum(1 for r in rows if r.get("event") == "end"), " before " + time.strftime("%m-%d %H:%M", time.localtime(until)) if until < 10 ** 11 else "",
                                              time.strftime("%m-%d %H:%M", time.localtime(end[-1]["t1"])) if end else "-"))
    for k in sorted(tot, key=str):
        n, s, bad = tot[k]
        print("%-34s n=%-3d %8.2f card-hours  mean %6.0f s  rc!=0: %d" % (" ".join(k), n, s / 3600, s / n if n else 0, bad))
    byhost = collections.defaultdict(float)
    for r in end:
        byhost[(r.get("kind"), r.get("host") or "-")] += r.get("seconds", 0)
    print("sum %.1f card-hours; by host: %s" % (sum(v[1] for v in tot.values()) / 3600, {k[0] + "@" + k[1]: round(v / 3600, 1) for k, v in sorted(byhost.items(), key=str)}))
    if "--json" in sys.argv:
        json.dump({"until": until, "groups": {" ".join(k): {"n": v[0], "seconds": v[1], "failed": v[2]} for k, v in tot.items()}},
                  open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
        print("->", sys.argv[sys.argv.index("--json") + 1])


if __name__ == "__main__":
    main()
