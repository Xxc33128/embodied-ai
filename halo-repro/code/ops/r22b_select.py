"""Second batch of natural validation sources (added by the executing agent on 2026-11-26, after the user
asked for the cards to be used fully): which ids, fixed before any of them is generated.

  python ops/r22b_select.py SCAN.json OUT.json [PER_STRATUM]

Pool: the scenarios of shards 17-22, local 0..59 (ops/r22_scan.py), each a pure function of its seed.
Four strata on the planned first window; in each stratum the lowest ids, an id in one stratum only:

  A  chair's right side (spawn side <= -30 deg), planned clear-right first window  -> left windows later
  B  chair's left side  (spawn side >= +30 deg), planned clear-left first window   -> right windows later
  C  planned near-straight left first window  ( 5 deg <= bearing < 15 deg), any side
  D  planned near-straight right first window (-15 deg < bearing  <= -5 deg), any side

Validation only (no training, no threshold or checkpoint selection); the same gate, re-check, render,
loader, manifest and one-shot scoring as the first batch, reported on its own.
"""
import json
import sys

STRATA = {
    "A": ("chair's right side, planned clear-right first window",
          lambda r: r["spawn_side_deg"] <= -30 and r["first_class"] == "R_clear"),
    "B": ("chair's left side, planned clear-left first window",
          lambda r: r["spawn_side_deg"] >= 30 and r["first_class"] == "L_clear"),
    "C": ("planned near-straight left first window",
          lambda r: r["first_class"] == "L_near" and 5 <= r["first_deg"] < 15),
    "D": ("planned near-straight right first window",
          lambda r: r["first_class"] == "R_near" and -15 < r["first_deg"] <= -5),
}


def main():
    rows = [r for r in json.load(open(sys.argv[1])) if "error" not in r]
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    used, out = set(), {"rule": __doc__, "pool": len(rows), "strata": {}}
    for key, (title, rule) in STRATA.items():
        picked = [r for r in rows if r["gid"] not in used and rule(r)][:per]
        used.update(r["gid"] for r in picked)
        out["strata"][key] = {"title": title, "ids": [r["gid"] for r in picked], "rows": picked}
    ids = sorted(used)
    out["ids"] = ids
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(f"pool {len(rows)} scenarios -> {len(ids)} ids, {per} per stratum")
    for key, s in out["strata"].items():
        print(f"{key}: {s['title']} -> {len(s['ids'])} ids")
        for r in s["rows"]:
            print(f"   {r['gid']} seed {r['seed']} spawn side {r['spawn_side_deg']:+.1f} deg, seat {r['seat_distance_m']:.2f} m "
                  f"{r['heading_off_deg']:+.1f} deg off heading, walk {r['walk_frames']} f, L {r['L']} | first window {r['first_class']} "
                  f"({r['first_lat']:+.2f} m, {r['first_deg']:+.1f} deg) | {r['expected_later']}")
    print("->", sys.argv[2])


if __name__ == "__main__":
    main()
