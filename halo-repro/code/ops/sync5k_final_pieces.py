#!/usr/bin/env python3
"""The pieces of a split evaluation made into one evaluation (2026-12-08; ops/sync5k_final.sh; standard library).

  python3 /data/halo/ops/sync5k_final_pieces.py EVAL_TREE MANIFEST PIECES_DIR NAME [NAME ...]

For every NAME: the pieces' records PIECES_DIR/NAME_<k>.json must cover the manifest's clips exactly once, every
prediction of the set must be there (a clip's 8 windows, every seed), and every piece must have ended with 0. Then DONE
and the preflight record — which every piece wrote for its own part — are written again for the whole set, in the form
one process leaves (ops/vla_eval.py), and PIECES.json lists the pieces and the control beside them. The evaluator writes the preflight record into the root of the
output tree and DONE into the weight's directory.
"""
import glob
import json
import os
import sys

out, man_path, sh = sys.argv[1:4]
man = json.load(open(man_path)); seeds = man["seeds"]
eps = sorted(s["episode_id"] for s in man["sources"])      # ops/vla_eval.py evaluates the clips in the order of their ids
try: control = json.load(open(f"{sh}/control/control.json"))
except Exception: control = {}
for name in sys.argv[4:]:
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{sh}/{name}_[0-9]*.json"))]
    assert sorted(e for r in rows for e in r["episodes"]) == eps, "the pieces do not cover the set exactly once"
    assert sum(len(r["episodes"]) for r in rows) == len(eps), "a clip is in two pieces"
    missing = sum(1 for s in man["sources"] for w in s["windows"] for ns in seeds
                  if not os.path.isfile(f"{out}/{name}/{s['episode_id']}/natural__{name}__{ns}__s{w['start']}.pt"))
    total = sum(r["predictions"] for r in rows)
    assert missing == 0 and total == len(eps) * 8 * len(seeds), (missing, total)
    assert all(r["rc"] == 0 for r in rows)
    done = {"predictions": total, "seconds": sum(r["seconds"] for r in rows), "sources": eps}
    tmp = f"{out}/{name}/DONE.tmp{os.getpid()}"; json.dump(done, open(tmp, "w")); os.replace(tmp, f"{out}/{name}/DONE")
    pre = json.load(open(f"{out}/preflight_{name}.json"))       # ops/vla_eval.py writes it into the root of the output tree
    pre["sources"] = {str(s["episode_id"]): s["parquet_sha256"] for s in man["sources"]}
    json.dump(pre, open(tmp, "w"), indent=1); os.replace(tmp, f"{out}/preflight_{name}.json")
    json.dump({"set": os.path.basename(os.path.dirname(man_path)), "manifest_sha256": man["sha256"], "pieces": rows, "control": control.get(name)},
              open(f"{out}/{name}/PIECES.json", "w"), indent=1)
    print(f"{name}: {len(rows)} pieces cover the {len(eps)} clips once; {total} predictions, none missing; DONE and the preflight record written for the whole set")
