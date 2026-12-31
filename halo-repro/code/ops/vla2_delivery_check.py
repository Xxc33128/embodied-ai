#!/usr/bin/env python3
"""Delivery checks of the re-render on the official rooms (host side of NPU-A, standard library only; 2026-12-03).

  python3 /data/halo/ops/vla2_delivery_check.py RUN_DIR            every room the farm has started, and the nested sets
  python3 /data/halo/ops/vla2_delivery_check.py RUN_DIR --json OUT  the same, and the summary as JSON (for the archive)

Per room of the plan (plan order): held out or training, its room type (gen_result.json of the scene), counted clips of
the quota, rounds, and whether every counted clip still passes the rule of the pre-registration, section 6, read again
from the shard outputs' own check rows (the four checks traj, video, parquet, cache; no fallback placement; the robot's
clearance from the furniture never negative). Clips that were not counted are grouped by the reason in the room's log.
Then the totals: complete rooms and counted clips of the training rooms and of the held-out rooms, the class
distribution of the counted clips, the room types, and for every nested training set on disk (stage/data/d<N>/clips.txt)
that it holds counted clips only and none of a held-out room. 2026-12-03, the synchronous-job sheet (section 2): the
set's manifest sha256; the source id -> episode mapping of its merged dataset (episode_index == the source action id,
nothing else in it); the preparation's pool and normalizer (ops/sync5k_prep.py: window counts incl. cold-start, the
normalizer fitted on the training pool only, nothing left out of the pool); the training sets and the held-out rooms
disjoint as rooms and as raw action ids; the replacement rounds and the rooms the official flow cannot make. The exit
code is 1 when a rule is broken.
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, "/data/halo/ops")
import vla2_farm as f  # noqa: E402

CHECKS = ("traj", "video", "parquet", "cache")
TYPES = {"LivingRoom": "客厅", "living_room": "客厅", "Office": "办公室", "office": "办公室", "Bedroom": "卧室", "bedroom": "卧室"}


def room_type(room):
    g = f.load(f"{f.SCENES}/{room}/gen_result.json") or {}
    return g.get("room") or "?", g


def reason(line):
    m = re.search(r"not counted \((.*)\)$", line)
    if not m:
        return None
    w = m.group(1)
    if w.startswith("fallback"):
        return "回退摆放"
    if w.startswith("robot overlaps"):
        return "压家具"
    return "读不出"


def check_room(run, room, pr):
    st = f.load(f"{run}/{room}/state.json")
    if not st:
        return None
    rows = {}
    for rnd in st["rounds"]:
        roots = [rnd["root"]] if rnd["round"] < 0 else [f.shard_dir(run, room, rnd["round"], i) for i in range(len(rnd["shards"]))]
        for root in roots:
            _, r = f.read_shard(root, room)
            rows.update(r)
    bad = []
    for gid in st["ok"]:
        r = rows.get(gid)
        if r is None:
            bad.append((gid, "no check row"))
            continue
        if not r.get("ok") or any(not r.get(k) for k in CHECKS):
            bad.append((gid, "a check failed"))
        if r.get("fallback"):
            bad.append((gid, "fallback placement"))
        c = r.get("clearance_m")
        if c is not None and c < 0:
            bad.append((gid, f"clearance {c:.2f} m"))
    why = Counter(x for x in (reason(l) for l in st["log"]) if x)
    typ, _ = room_type(room)
    cls = Counter(pr["class"].get(str(gid), pr["class"].get(gid, "?")) for gid in st["ok"])
    return {"room": room, "eval": pr["eval"], "type": typ, "counted": len(st["ok"]), "quota": pr["quota"], "rounds": len(st["rounds"]),
            "bad": len(st["bad"]), "not_counted": dict(why), "violations": bad, "complete": bool(st.get("complete")), "classes": dict(cls),
            "ok": list(st["ok"])}


def main():
    run = sys.argv[1].rstrip("/")
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    plan = f.load(f"{run}/plan.json")
    recs = [r for r in (check_room(run, room, plan["per_room"][room]) for room in plan["rooms"]) if r]
    held = {room for room in plan["rooms"] if plan["per_room"][room]["eval"]}
    print("%-13s %-4s %-10s %6s %6s %3s %4s  %s" % ("room", "", "type", "count", "quota", "rnd", "bad", "complete / not counted / violations"))
    for r in recs:
        print("%-13s %-4s %-10s %6d %6d %3d %4d  %s%s%s" % (
            r["room"], "eval" if r["eval"] else "", r["type"][:10], r["counted"], r["quota"], r["rounds"], r["bad"], "complete" if r["complete"] else "running",
            ("  " + ", ".join(f"{k} {v}" for k, v in sorted(r["not_counted"].items())) if r["not_counted"] else ""),
            ("  VIOLATIONS: " + "; ".join(f"{g}: {w}" for g, w in r["violations"][:5]) if r["violations"] else "")))
    kinds = {}
    for kind, flag in (("train", False), ("eval", True)):
        rs = [r for r in recs if r["eval"] == flag]
        done = [r for r in rs if r["complete"]]
        kinds[kind] = {"rooms_started": len(rs), "rooms_complete": len(done), "clips": sum(r["counted"] for r in rs),
                       "clips_complete": sum(r["counted"] for r in done), "missing": sum(r["quota"] - r["counted"] for r in done)}
    viol = sum(len(r["violations"]) for r in recs)
    for kind, k in kinds.items():
        print(f"{kind}: {k['rooms_complete']} of {k['rooms_started']} started rooms complete ({k['rooms_complete']} held out of {len(held)} planned)" if kind == "eval"
              else f"{kind}: {k['rooms_complete']} of {k['rooms_started']} started rooms complete", f"-> {k['clips_complete']} counted clips ({k['clips']} with the running rooms), {k['missing']} missing in complete rooms")
    cls = Counter()
    for r in recs:
        if not r["eval"]:
            cls.update(r["classes"])
    tot = sum(cls.values())
    print("class distribution of the counted training clips:", ", ".join(f"{c} {cls.get(c, 0)} ({100 * cls.get(c, 0) / tot:.0f}%)" for c in f.CLASSES) if tot else "none")
    types, trooms = Counter(), Counter()
    for r in recs:
        if not r["eval"]:
            trooms[TYPES.get(r["type"], r["type"])] += 1
            types[TYPES.get(r["type"], r["type"])] += r["counted"]
    print("room types, training rooms (rooms / counted clips):", ", ".join(f"{t} {trooms[t]} / {types[t]}" for t in trooms))
    sets = []
    for d in sorted(os.listdir(f"{run}/stage/data")):
        q = f"{run}/stage/data/{d}/clips.txt"
        if not re.match(r"d\d+$", d) or not os.path.isfile(q):
            continue
        clips = [l.split() for l in open(q).read().splitlines() if l.strip()]
        inheld = [c for c in clips if c[1] in held]
        notcounted = [(c[0], c[1]) for c in clips if c[1] not in held and not any(c[1] == r["room"] and int(c[0]) in r["ok"] for r in recs)]
        # the merged dataset of the set: the source id -> episode mapping (episode_index == the source action id),
        # nothing else in it, and the manifest's sha256 for the record
        eps = f"{run}/stage/data/{d}/dataset/meta/episodes.jsonl"
        ep_ids = sorted(int(json.loads(l)["episode_index"]) for l in open(eps).read().splitlines() if l.strip()) if os.path.isfile(eps) else None
        gids = sorted(int(c[0]) for c in clips)
        mapping_ok = ep_ids is not None and ep_ids == gids
        sha = hashlib.sha256(open(q, "rb").read()).hexdigest()
        prep = next((p for p in (f"/data/halo/diag/vla2/sync5k/prep/{d}/summary.json",
                                 f"/data/halo/diag/vla2/sync5k/prep/{d[1:]}/summary.json") if os.path.isfile(p)), None)
        prep_ok = None
        if prep:
            s = json.load(open(prep))
            prep_ok = {"pool_positions": s["n"], "episodes": s["training_episodes"], "left_out_of_pool": s["left_out_of_pool"],
                       "normalizer_sha256": s["normalizer_sha256"], "fit": s.get("fit"), "fit_windows": s.get("fit_windows"),
                       "windows": s.get("windows"), "dataset_episodes": s["dataset_episodes"],
                       "left_out_empty": not s["left_out_of_pool"]}
        sets.append({"set": d, "clips": len(clips), "rooms": len({c[1] for c in clips}), "in_held_out": len(inheld),
                     "not_counted": len(notcounted), "clips_sha256": sha, "episode_mapping_ok": mapping_ok,
                     "dataset_episodes": len(ep_ids) if ep_ids is not None else None, "prep": prep_ok})
        print(f"nested set {d}: {len(clips)} clips of {sets[-1]['rooms']} rooms, {len(inheld)} in held-out rooms, {len(notcounted)} not counted clips, "
              f"episode mapping {'ok' if mapping_ok else 'VIOLATION'} ({len(ep_ids) if ep_ids is not None else '?'} episodes in the dataset), clips.txt sha256 {sha[:16]}",
              "  OK" if not inheld and not notcounted and mapping_ok else "  VIOLATION")
        if prep_ok:
            print(f"  preparation: pool {prep_ok['pool_positions']} positions over {prep_ok['episodes']} episodes "
                  f"({prep_ok['windows']['normal']} normal + {prep_ok['windows']['cold_start']} cold-start windows, "
                  f"{prep_ok['windows']['normal_with_tail']} with a tail), normalizer {prep_ok['normalizer_sha256'][:16]} "
                  f"fitted on {prep_ok['fit_windows']} windows of the training pool only"
                  + ("" if prep_ok["left_out_empty"] else f", LEFT OUT OF THE POOL: {prep_ok['left_out_of_pool']}"))
    # the training sets and the held-out rooms are disjoint as rooms and as raw action ids
    held_gids = {g for r in recs if r["eval"] for g in r["ok"]}
    train_gids = {int(c[0]) for s in sets for c in open(f"{run}/stage/data/{s['set']}/clips.txt").read().splitlines() if c.strip()}
    overlap = held_gids & train_gids
    print("train / held-out disjoint:", "rooms and action ids disjoint" if not overlap else f"VIOLATION: {len(overlap)} shared action ids, e.g. {sorted(overlap)[:5]}")
    repl = sum(max(0, r["rounds"] - 1) for r in recs if not r["eval"])
    failed = [r for r in plan["rooms"] if os.path.isfile(f"{run}/failed/{r}.json") and not plan["per_room"][r]["eval"]]
    print(f"replacements: {repl} replacement rounds over the training rooms; {len(failed)} training room(s) the official flow cannot make "
          f"({' '.join(failed) if failed else 'none'}), left out of the sequence for good")
    broken = viol or any(s["in_held_out"] or s["not_counted"] or not s["episode_mapping_ok"] for s in sets) or bool(overlap)
    print("RESULT:", "VIOLATIONS" if broken else "all rules hold", f"({viol} counted clips breaking section 6)")
    if out_json:
        json.dump({"kinds": kinds, "classes": dict(cls), "room_types": dict(trooms), "sets": sets, "violations": viol,
                   "held_train_shared_action_ids": len(overlap), "replacement_rounds_train": repl,
                   "rooms": [{k: v for k, v in r.items() if k != "ok"} for r in recs]}, open(out_json, "w"), indent=1, ensure_ascii=False)
        print("->", out_json)
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
