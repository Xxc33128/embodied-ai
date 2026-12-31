"""VLA data expansion: the candidate order for generation, fixed before any card is opened. CPU only.

  python3 /data/halo/ops/vla_gen_select.py OUT_DIR SCAN_JSON [SCAN_JSON ...]

Pool: the scenarios ops/r22_scan.py described (shards 20-43, local 0..374), each a pure function of its seed.
Six strata on the spawn side around the sofa and the planned first window; the order is a round-robin over the
strata weighted by their share of the pool, so that any prefix (and so the set actually generated) keeps the
pool's own composition; inside a stratum the ids ascend. Generation stops once enough episodes have passed the
gate; the rest of the list is never generated.
"""
import json
import os
import sys
from collections import Counter


def stratum(r):
    left, right = r["spawn_side_deg"] >= 30, r["spawn_side_deg"] <= -30
    c = r["first_class"]
    if right and c == "R_clear":
        return "S1 chair-right, clear-right first"
    if left and c == "L_clear":
        return "S2 chair-left, clear-left first"
    if right and c == "L_near":
        return "S3 chair-right, near-straight-left first"
    if left and c == "R_near":
        return "S4 chair-left, near-straight-right first"
    if not left and not right:
        return "S5 frontal or oblique spawn"
    return "S6 other combinations"


def main():
    out_dir, files = sys.argv[1], sys.argv[2:]
    rows = []
    for f in files:
        rows += json.load(open(f))
    ok = [r for r in rows if "error" not in r]
    by = {}
    for r in sorted(ok, key=lambda r: r["gid"]):
        by.setdefault(stratum(r), []).append(r["gid"])
    keys = sorted(by)
    weight = {k: len(by[k]) / len(ok) for k in keys}
    order, pos, active = [], {k: 0 for k in keys}, list(keys)
    # weighted round-robin (largest remainder over a 10,000-step cycle), skipping exhausted strata
    while len(order) < len(ok):
        counts = {k: weight[k] for k in active}
        for k in active:
            if pos[k] >= len(by[k]):
                counts[k] = 0
        if sum(counts.values()) == 0:
            break
        pick = max(counts, key=lambda k: counts[k])
        # proportional shares: emit from the stratum that is furthest behind its target share
        behind = {k: weight[k] * (len(order) + 1) - pos[k] for k in active if pos[k] < len(by[k])}
        pick = max(behind, key=lambda k: behind[k])
        order.append(by[pick][pos[pick]])
        pos[pick] += 1
    first1000 = Counter(stratum(next(r for r in ok if r["gid"] == g)) for g in order[:1000])
    side = lambda r: "L" if r["first_class"].startswith("L") else "R" if r["first_class"].startswith("R") else "invalid"
    sel = {"rule": __doc__, "pool": len(ok), "scans": files, "strata": {k: len(by[k]) for k in keys},
           "weights": {k: round(weight[k], 4) for k in keys}, "order": order,
           "planned_first_window_pool": dict(Counter(side(r) for r in ok)),
           "first_1000_of_the_order": dict(first1000),
           "planned_first_window_first_1000": dict(Counter(side(next(r for r in ok if r["gid"] == g)) for g in order[:1000])),
           "first_6400_of_the_order": dict(Counter(stratum(next(r for r in ok if r["gid"] == g)) for g in order[:6400]))}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(sel, open(os.path.join(out_dir, "gen_selection.json"), "w"), indent=1)
    open(os.path.join(out_dir, "gen_ids.txt"), "w").write("".join(f"{g}\n" for g in order))
    print(f"pool {len(ok)} scenarios -> order of {len(order)} ids")
    for k in keys:
        print(f"  {k}: {len(by[k])} ({100 * weight[k]:.1f}%)")
    print("planned first window, whole pool:", sel["planned_first_window_pool"])
    print("planned first window, first 1,000 of the order:", sel["planned_first_window_first_1000"])
    print("strata, first 1,000:", dict(first1000))
    print("strata, first 6,400:", sel["first_6400_of_the_order"])
    print("first ids:", order[:12])


if __name__ == "__main__":
    main()
