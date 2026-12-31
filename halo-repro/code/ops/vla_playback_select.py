#!/usr/bin/env python3
"""Choose the windows of the playback demo and write down their readouts (2026-12-09, CPU only).

The rule is fixed before anything is looked at, so that the demo shows typical windows and not the best ones. Pool:
the valid windows of the ten-room evaluation set (v10) with at least 45 real frames (backward windows only occur near the
end of a clip) and a second of clip ahead of them, with sampling seed 11. For each window class (L_clear, R_clear, L_near, R_near, backward) the pool is
sorted by the new weights' final-frame error and two windows are taken, the ones at 40 % and 60 % of the sorted pool
(the nearest window of a room not taken yet stands in if the room repeats). The reference weights (d1000-s42) are read
on the same windows. Readouts are the reporter's (ops/r22_report.py), all at the window's last real frame:
  hit      sign of the predicted lateral displacement equals the GT's
  lat_err  |predicted - GT| lateral displacement (m)
  fde      3D pelvis distance between the prediction and the GT (m)

  python /data/halo/ops/vla_playback_select.py --out OUT_DIR [--seed 11] [--lead 30]

Writes OUT_DIR/selection.json (one item a weight and window, the render takes these one by one) and OUT_DIR/metrics.json.
"""
import argparse
import json
import os
from statistics import mean, median

import torch

FARM = "/data/halo/diag/vla2/farm5k"
EVAL_ROOT = "/data/halo/diag/vla2/sync5k/eval_v10"
MANIFEST = FARM + "/stage/eval/v10/manifest.json"
NEW, REF = "vla_d5000_s42", "vla_d1000_s42"
CLASSES = ("L_clear", "R_clear", "L_near", "R_near", "backward")
FRACTIONS = (0.4, 0.6)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--lead", type=int, default=30, help="clip frames ahead of the window the playback starts with")
ap.add_argument("--min-real", type=int, default=45, help="shortest real part of a window")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

man = json.load(open(MANIFEST))
pool = {c: [] for c in CLASSES}
for s in man["sources"]:
    ep, room = s["episode_id"], s["room"]
    for row in s["windows"]:
        st = row["start"]
        real = row["real"]
        if row["class"] not in pool or not row["valid"] or real < a.min_real or st < a.lead:
            continue
        m = {}
        for w in (NEW, REF):
            r = torch.load(f"{EVAL_ROOT}/{w}/{ep}/natural__{w}__{a.seed}__s{st}.pt", map_location="cpu", weights_only=True)
            assert int(r["frame_idx"]) == st and int(r["episode_idx"]) == ep and int(r["real"]) == real
            gt, x = r["gt"], r["pred"][real - 1, 29:32]
            gp = gt[real - 1, 29:32]
            assert abs(float(gp[0]) - row["gt_fwd"]) < 5e-4 and abs(float(gp[1]) - row["gt_lat"]) < 5e-4
            m[w] = {"hit": bool(x[1].sign() == gp[1].sign()), "lat_err": abs(float(x[1] - gp[1])), "fde": float((x - gp).norm())}
        pool[row["class"]].append({"room": room, "ep": ep, "st": st, "real": real, "cls": row["class"], "gt_deg": row["gt_deg"],
                                   "gt_fwd": row["gt_fwd"], "gt_lat": row["gt_lat"], "task": s["tasks"][0], "L": s["L"], "read": m})

chosen, used = [], set()


def pick(p, k):
    """The window of rank k, else the nearest one (a room not taken yet first: a class may only exist in taken rooms)."""
    order = [j for d in range(len(p)) for j in (k + d, k - d) if 0 <= j < len(p)]
    return next((j for j in order if p[j]["room"] not in used), order[0])


for c in CLASSES:
    p = sorted(pool[c], key=lambda r: r["read"][NEW]["fde"])
    assert p, c
    for fr in FRACTIONS:
        i = pick(p, min(int(fr * len(p)), len(p) - 1))
        used.add(p[i]["room"])
        chosen.append(dict(p[i], rank=i + 1, of=len(p), weight=NEW, seed=a.seed, lead=a.lead))

items = []
for ch in chosen:                                   # the new weights first for every window, then the reference
    for w in (NEW, REF):
        it = {k: ch[k] for k in ("room", "ep", "st", "real", "cls", "gt_deg", "gt_fwd", "gt_lat", "task", "L", "lead", "seed")}
        it.update(weight=w, read=ch["read"][w], id=f"{ch['room']}_{ch['ep']}_s{ch['st']}_{w}_{ch['seed']}")
        items.append(it)
json.dump(items, open(f"{a.out}/selection.json", "w"), indent=1)

summary = {c: {"pool": len(pool[c]),
               "fde_median": {w: round(median(r["read"][w]["fde"] for r in pool[c]), 4) for w in (NEW, REF)},
               "hit": {w: [sum(r["read"][w]["hit"] for r in pool[c]), len(pool[c])] for w in (NEW, REF)}} for c in CLASSES}
json.dump({"rule": {"set": MANIFEST, "seed": a.seed, "lead": a.lead, "min_real": a.min_real, "fractions": FRACTIONS, "sorted_by": NEW + " fde"},
           "classes": summary, "windows": chosen}, open(f"{a.out}/metrics.json", "w"), indent=1)

print("pool and class readouts (seed %d, valid, >= %d real frames, >= %d frames ahead):" % (a.seed, a.min_real, a.lead))
for c in CLASSES:
    s = summary[c]
    print(f"  {c:9s} n={s['pool']:4d} | fde median new {s['fde_median'][NEW]:.3f} ref {s['fde_median'][REF]:.3f} | hits new {s['hit'][NEW]} ref {s['hit'][REF]}")
print("chosen:")
for ch in chosen:
    r = ch["read"]
    print(f"  {ch['cls']:9s} {ch['room']} ep {ch['ep']} s{ch['st']:3d} real {ch['real']:3d} ({ch['rank']}/{ch['of']}) gt {ch['gt_deg']:+6.1f} deg, {ch['gt_fwd']:+.2f} fwd {ch['gt_lat']:+.2f} lat | "
          f"new: {'hit ' if r[NEW]['hit'] else 'MISS'} fde {r[NEW]['fde']:.3f} | ref: {'hit ' if r[REF]['hit'] else 'MISS'} fde {r[REF]['fde']:.3f} | {ch['task']}")
print("chosen mean fde: new %.3f, ref %.3f | items: %d" % (mean(c["read"][NEW]["fde"] for c in chosen), mean(c["read"][REF]["fde"] for c in chosen), len(items)))
