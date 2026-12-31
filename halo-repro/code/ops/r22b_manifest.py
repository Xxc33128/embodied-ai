#!/usr/bin/env python3
"""Freeze the manifest of the second batch (host side of NPU-A, standard library only).

  r22b_manifest.py [OUT]        (default /data/halo/diag/r22/manifest_b2.json)

Sources are the ids that the generator accepted, the on-disk re-check accepted and whose post chain
(copy, render, stitch, formal loader) finished. Every generated id is registered with the generator's
record: accepted ones next to their source, the others under "outcomes" (rejected by the gate, or not
rendered). The dev source 9001 is the reference. Runs ops/r22_manifest.py inside the container.
"""
import json
import os
import subprocess
import sys

R22 = "/data/halo/diag/r22"
GEN = "/data/halo/data/motion/qual_b2"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else R22 + "/manifest_b2.json"
    args, accepted, rejected, pending = [], [], [], []
    for ep in sorted(os.listdir(GEN)):
        if not ep.startswith("episode_") or not os.path.isfile(f"{GEN}/{ep}/meta.json"):
            continue
        gid = int(ep.split("_")[1])
        m = json.load(open(f"{GEN}/{ep}/meta.json"))
        args += ["--generated", f"{gid}={GEN}/{ep}"]
        ok = m.get("final_gen_accepted") is True
        rc = f"{R22}/recheck_b2_{gid}.json"
        rechecked = os.path.isfile(rc) and json.load(open(rc))[0].get("recheck_passed")
        post = os.path.isfile(f"{R22}/post_{gid}.log") and "POST-DONE" in open(f"{R22}/post_{gid}.log", errors="ignore").read()
        if ok and rechecked and post:
            args += ["--source", f"{gid}=/data/halo/data/renders/r22b_{gid}/dataset"]
            accepted.append(gid)
        elif not ok or (os.path.isfile(rc) and not rechecked):
            rejected.append(gid)
        else:
            pending.append(gid)                       # accepted, but its re-check or post chain is not finished
    print(f"accepted and rendered: {len(accepted)} | rejected: {len(rejected)} | pending: {pending}")
    cmd = ["docker", "exec", "halo-npu", "bash", "/data/halo/ops/r22_eval.sh", "0", "r22_manifest.py"] + args + [
        "--reference-source", "9001=/data/halo/data/renders/deveval9001_mj/dataset",
        "--note", "R22-B: second batch of natural validation sources, 48 pre-registered ids (ops/r22b_select.py), production arguments "
                  "with the fast-path launcher (fused transformer-encoder fast path off; gate verdict agreed 12/12 on the historical ids). "
                  "Added by the executing agent on 2026-11-26 after the user asked for the cards to be used fully; evidence next to the "
                  "first batch, not part of its verdict.",
        "--out", out]
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
