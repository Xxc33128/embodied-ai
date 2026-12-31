#!/usr/bin/env python3
"""R27 NPU watchdog (host side of NPU-A, standard library only): utilization samples and card time.

  r27_watch.py [--cap 360000] [--tick 20] [--max-seconds 172800]

Writes only under /data/halo/diag/r27. Every tick: npu-smi -> util.jsonl (per card AICore, HBM, our processes,
foreign processes). Card time = the seconds on which at least one generator of ours ran on the card (the union of
the slots' intervals on that card), summed over the eight cards; written to card_seconds.jsonl and status.json.
At --cap (default 360,000 s = 100 NPU card-hours for the candidate batch) every process of ours is stopped. A
foreign process seen on a card in two consecutive ticks stops our processes on that card; it is never touched.
Ours = processes whose cgroup holds the halo-npu container's ID and whose argv holds motion_gen/generate_sit_traj.py.
Exit when nothing of ours has been running for 90 s after the first appearance, or at --max-seconds.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

R = "/data/halo/diag/r27"
UTIL, LEDGER, EVENTS, STATUS, LOG, PIDFILE = (R + "/util.jsonl", R + "/card_seconds.jsonl", R + "/watch_events.jsonl",
                                              R + "/status.json", R + "/watch.log", R + "/watch.pid")
CONTAINER, MARK = "halo-npu", "motion_gen/generate_sit_traj.py"
KILL_AFTER = 60


def log(msg):
    line = time.strftime("%F %T") + " " + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def event(kind, **kw):
    log(kind + " " + json.dumps(kw, sort_keys=True))
    with open(EVENTS, "a") as f:
        f.write(json.dumps(dict(t=int(time.time()), kind=kind, **kw), sort_keys=True) + "\n")


def container_id():
    return subprocess.run(["docker", "inspect", "-f", "{{.Id}}", CONTAINER], capture_output=True, text=True,
                          timeout=60).stdout.strip()


def our_jobs(cid):
    out = {}
    if not cid:
        return out
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open("/proc/" + p + "/cgroup") as f:
                if cid not in f.read():
                    continue
            with open("/proc/" + p + "/cmdline", "rb") as f:
                cmd = [c.decode(errors="replace") for c in f.read().split(b"\0")]
        except OSError:
            continue
        if any(c == MARK or c.endswith("/" + MARK) for c in cmd):
            out[int(p)] = "gen"
    return out


def npu_state():
    """card -> {"hbm_mb": used, "aicore": percent, "procs": [(pid, name, memory mb)]}."""
    text = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=180).stdout
    lines = text.splitlines()
    head = next(i for i, l in enumerate(lines) if "Process id" in l)
    cards, card = {}, None
    for line in lines[:head]:
        parts = [x.strip() for x in line.split("|")]
        if len(parts) != 5:
            continue
        left = parts[1].split()
        if len(left) == 2 and left[0].isdigit() and left[1] != "0":
            card = int(left[0])
            cards[card] = {"hbm_mb": None, "aicore": None, "procs": []}
        elif card is not None and ":" in parts[2]:
            m = re.search(r"(\d+)\s*/\s*(\d+)\s*$", parts[3])
            a = re.match(r"(\d+)", parts[3])
            if m:
                cards[card]["hbm_mb"] = int(m.group(1))
            if a:
                cards[card]["aicore"] = int(a.group(1))
    for line in lines[head + 1:]:
        parts = [x.strip() for x in line.split("|")]
        if len(parts) == 6:
            left = parts[1].split()
            if len(left) == 2 and left[0].isdigit() and left[1].isdigit() and parts[2].isdigit():
                cards.setdefault(int(left[0]), {"hbm_mb": None, "aicore": None, "procs": []})["procs"].append(
                    (int(parts[2]), parts[3], int(parts[4])))
    return cards


def stop(pids, why):
    live = [p for p in pids if os.path.exists("/proc/%d" % p)]
    if not live:
        return
    event("stop", why=why, pids=live)
    for p in live:
        try:
            os.kill(p, signal.SIGINT)
        except OSError:
            pass
    end = time.time() + KILL_AFTER
    while time.time() < end and any(os.path.exists("/proc/%d" % p) for p in live):
        time.sleep(2)
    for p in live:
        if os.path.exists("/proc/%d" % p):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=360000)
    ap.add_argument("--tick", type=int, default=20)
    ap.add_argument("--max-seconds", type=int, default=172800)
    a = ap.parse_args()
    os.makedirs(R, exist_ok=True)
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))
    log(f"watchdog start pid {os.getpid()} cap {a.cap} s tick {a.tick} s")
    started, seen, idle_since, last_foreign, peak, busy = time.time(), False, None, {}, {}, {}
    cid = container_id()
    log(f"container {CONTAINER} id {cid[:12]}")
    try:
        while True:
            now = time.time()
            jobs = our_jobs(cid)
            st = npu_state()
            sample = {"t": int(now), "cards": {}}
            for c in sorted(st):
                mine = [p for p in st[c]["procs"] if p[0] in jobs]
                foreign = [p for p in st[c]["procs"] if p[0] not in jobs]
                sample["cards"][str(c)] = {"aicore": st[c]["aicore"], "hbm_mb": st[c]["hbm_mb"], "ours": len(mine),
                                           "foreign": [[p[0], p[1][:40], p[2]] for p in foreign]}
                if st[c]["aicore"] is not None:
                    peak[str(c)] = max(peak.get(str(c), 0), st[c]["aicore"])
                if mine:
                    busy[str(c)] = busy.get(str(c), 0) + a.tick       # card time: the union of the slots on this card
                if foreign and not last_foreign.get(c):
                    event("foreign-seen", card=c, procs=sample["cards"][str(c)]["foreign"])
                if foreign and last_foreign.get(c) and mine:
                    stop([p[0] for p in mine], "foreign process on card %d" % c)
                    event("yield", card=c)
            last_foreign = {c: bool(st[c]["procs"]) and not any(p[0] in jobs for p in st[c]["procs"]) for c in st}
            with open(UTIL, "a") as f:
                f.write(json.dumps(sample) + "\n")
            total = sum(busy.values())
            if total > a.cap:
                stop(list(jobs), "package card-time cap %d s reached (used %d s)" % (a.cap, total))
                event("cap", used=total)
            with open(LEDGER, "a") as f:
                f.write(json.dumps({"t": int(now), "kind": "tick", "jobs": len(jobs), "card_seconds": busy,
                                    "total_card_seconds": total, "peak_aicore": peak}) + "\n")
            status = {"t": int(now), "uptime_s": int(now - started), "jobs": {str(k): v for k, v in jobs.items()},
                      "card_seconds": busy, "total_card_seconds": total, "cap": a.cap,
                      "card_hours": round(total / 3600, 3), "peak_aicore": peak,
                      "cards": {c: {k: v for k, v in s.items() if k != "foreign"} for c, s in sample["cards"].items()}}
            with open(STATUS, "w") as f:
                json.dump(status, f, indent=1)
            if jobs:
                seen, idle_since = True, None
            elif seen:
                idle_since = idle_since or now
                if now - idle_since > 90:
                    log("nothing of ours left for 90 s: exit")
                    break
            if now - started > a.max_seconds:
                log("max seconds reached: exit")
                break
            time.sleep(a.tick)
    finally:
        try:
            os.remove(PIDFILE)
        except OSError:
            pass
        log("watchdog end card_seconds=%d" % sum(busy.values()))


if __name__ == "__main__":
    main()
