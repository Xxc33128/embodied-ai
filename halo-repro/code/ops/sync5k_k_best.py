#!/usr/bin/env python3
"""Ranks a card: which layout the formal run should use (2026-12-08; host side, plain python3, no torch). Reads the speed
series' runs (sync5k/runs/k<K>_<N>x<A>/updates.jsonl) and verdicts (sync5k/validation/k<K>_<N>x<A>_vs_reference.json,
written by ops/sync5k_k_test.sh when the layout's global batch is 5120), prints the table to stderr and names on stdout
the fastest layout on ONE node's eight cards whose numerics passed against the single-process reference; 1 (one rank a
card) when none did. Speed = the mean of the last two updates' slowest rank.
    python3 sync5k_k_best.py [SYNC5K_DIR]
"""
import glob
import json
import os
import sys

S = sys.argv[1] if len(sys.argv) > 1 else "/data/halo/diag/vla2/sync5k"
rows = []
for d in glob.glob(S + "/runs/k[0-9]_*x*"):
    name = os.path.basename(d)
    try:
        k = int(name[1])
        n, a = (int(x) for x in name[3:].split("x"))
        ups = [json.loads(l) for l in open(d + "/updates.jsonl")]
    except (ValueError, OSError):
        continue
    if len(ups) < 2:
        continue
    last = [max(u["time_s_by_rank"]) for u in ups[-2:]]
    t = sum(last) / len(last)
    verdict = None
    p = S + "/validation/" + name + "_vs_reference.json"
    if os.path.isfile(p):
        verdict = bool(json.load(open(p))["comparisons"][0]["passed"])
    rows.append({"name": name, "k": k, "n": n, "a": a, "updates": len(ups), "t": t, "sps": ups[-1]["global_batch"] / t,
                 "passed": verdict, "batch": ups[-1]["global_batch"]})
print("%-12s %-12s %7s %8s  %10s  %s" % ("run", "ranks a card", "updates", "s/update", "samples/s", "numerics vs the reference"),
      file=sys.stderr)
for r in sorted(rows, key=lambda r: (r["k"], r["name"])):
    print("%-12s %12d %7d %8.1f  %10.0f  %s" % (
        r["name"], r["k"], r["updates"], r["t"], r["sps"],
        {True: "passed", False: "FAILED", None: "not compared (global batch %d, a probe)" % r["batch"]}[r["passed"]]), file=sys.stderr)
ok = [r for r in rows if r["passed"] and r["n"] == 8 * r["k"] and r["batch"] == 5120]      # one node's eight cards
print(min(ok, key=lambda r: r["t"])["k"] if ok else 1)
