"""NPU card seconds this package has used so far, from its ledger (ops/r25_train.sh).

Ended jobs count by their own seconds, running ones until now. The jobs of one card run one after another, so the
sum over jobs is the union of that card's intervals; --card N restricts to one card, --per-card prints each.

  python r25_used.py LEDGER [--card N] [--per-card]
"""
import json
import sys
import time


def used(path, now=None, card=None):
    now = time.time() if now is None else now
    running, total, per = {}, 0, {}
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if card is not None and int(d.get("card", -1)) != card:
            continue
        if d.get("event") == "start":
            running[(d["card"], d["kind"], d["arm"], d["t0"])] = d["t0"]
        elif d.get("event") == "end":
            running.pop((d["card"], d["kind"], d["arm"], d["t0"]), None)
            total += int(d["seconds"])
            per[d["card"]] = per.get(d["card"], 0) + int(d["seconds"])
    for (c, _, _, t0) in list(running):
        per[c] = per.get(c, 0) + int(now - t0)
    return total + sum(int(now - t0) for t0 in running.values()), per


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    card = int(sys.argv[sys.argv.index("--card") + 1]) if "--card" in sys.argv else None
    total, per = used(args[0], card=card)
    if "--per-card" in sys.argv:
        print(json.dumps({str(k): v for k, v in sorted(per.items())}))
    print(total)
