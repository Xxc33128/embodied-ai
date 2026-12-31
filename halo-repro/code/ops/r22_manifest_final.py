#!/usr/bin/env python3
"""Freeze the manifest of the first batch (host side of NPU-A, standard library only).

  r22_manifest_final.py [OUT]        (default /data/halo/diag/r22/manifest.json)

Sources are the pre-registered ids (15001, 16001, 16011, 16013) whose episode the generator accepted,
the on-disk re-check accepted and whose post chain (copy, render, stitch, formal loader) finished.
Every id that has an episode is registered with the generator's record (a rejected one under
"outcomes"); an id still without an episode must be given a status through --pending "ID=text".
The dev source 9001 is the reference. Runs ops/r22_manifest.py inside the container.
"""
import json
import os
import subprocess
import sys

R22 = "/data/halo/diag/r22"
GEN = {15001: "/data/halo/data/motion/qual15", 16001: "/data/halo/data/motion/qual16",
       16011: "/data/halo/data/motion/qual16", 16013: "/data/halo/data/motion/qual16"}


def main():
    out, pending = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else R22 + "/manifest.json", []
    for a in sys.argv[1:]:
        if a.startswith("--pending="):
            pending.append(a.split("=", 1)[1])
    args, status = [], {}
    try:
        recheck = {r["id"]: r for r in json.load(open(R22 + "/recheck.json"))}
    except (OSError, ValueError):
        recheck = {}
    for gid, root in GEN.items():
        ep = f"{root}/episode_{gid}"
        post = os.path.isfile(f"{R22}/post_{gid}.log") and "POST-DONE" in open(f"{R22}/post_{gid}.log", errors="ignore").read()
        if os.path.isfile(ep + "/meta.json"):
            m = json.load(open(ep + "/meta.json"))
            args += ["--generated", f"{gid}={ep}"]
            ok = m.get("final_gen_accepted") is True and recheck.get(gid, {}).get("recheck_passed") and post
            if ok:
                args += ["--source", f"{gid}=/data/halo/data/renders/r22_{gid}/dataset"]
                status[gid] = "source"
            else:
                status[gid] = ("rejected by the formal gate" if m.get("final_gen_accepted") is False else
                               "accepted, but re-check or post chain not finished")
        else:
            status[gid] = "no episode"
    for p in pending:
        gid, text = p.split("=", 1)
        if status.get(int(gid)) in (None, "no episode"):
            args += ["--outcome", p]
    print(" | ".join("ep%d: %s" % (g, s) for g, s in sorted(status.items())))
    cmd = ["docker", "exec", "halo-npu", "bash", "/data/halo/ops/r22_eval.sh", "0", "r22_manifest.py"] + args + [
        "--reference-source", "9001=/data/halo/data/renders/deveval9001_mj/dataset",
        "--note", "R22 first batch: the pre-registered ids 15001, 16001, 16011, 16013 (15000 and 16000 withdrawn before any card was "
                  "opened, replaced with user approval by 16011 and 16013). Production arguments and numerics. 15001 and 16011 were "
                  "stopped on 2026-11-26 17:17 in round 4/5 with the user's approval and rerun from round 1 with 16 CPU threads "
                  "(bitwise identical to the 1-thread path). Verdict per the R22 order, item 5.",
        "--out", out]
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
