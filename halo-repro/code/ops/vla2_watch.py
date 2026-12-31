#!/usr/bin/env python3
"""R25/VLA NPU watchdog (host side of NPU-A, standard library only): utilization samples, the card-time cap, card yielding.

  r25_watch.py [--cap 28800] [--tick 20] [--max-seconds 14400]

Reads /proc, npu-smi and /data/halo/diag/vla; writes only under /data/halo/diag/vla.
  util.jsonl    every tick and every card: AICore percent, HBM used, our processes, foreign processes
  cap           1,440,000 job-seconds, a runaway guard for the data expansion of 2026-12-01 (the user set no budget) (ledger of r25_train.sh, in flight
                included); at the cap every process of ours is stopped
  yielding      a foreign process (not in the halo-npu container) seen on a card in two consecutive ticks stops
                our processes on that card; the foreign process is never touched
Ours = processes whose cgroup holds the halo-npu container's ID and whose argv holds scripts/train.py or r25_eval.py.
The watchdog exits when nothing of ours has been left for 90 s (after the first one was seen), or at --max-seconds.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

R = os.environ.get("VLA_WATCH_DIR", "/data/halo/diag/vla")   # one directory per host since 2026-12-02
LEDGER, UTIL, EVENTS, STATUS, LOG, PIDFILE = (R + "/card_seconds.jsonl", R + "/util.jsonl", R + "/watch_events.jsonl",
                                              R + "/watch_status.json", R + "/watch.log", R + "/watch.pid")
CONTAINER = "halo-npu"
MARK = {"scripts/train.py": "train", "r25_eval.py": "eval", "vla_eval.py": "eval", "generate_sit_traj.py": "gen"}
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
    """The container's ID: its processes carry it in their cgroup path (/docker/<id>), not its name."""
    return subprocess.run(["docker", "inspect", "-f", "{{.Id}}", CONTAINER], capture_output=True, text=True,
                          timeout=60).stdout.strip()


def our_jobs(cid):
    """pid -> kind, for every process in our container whose argv holds one of the markers."""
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
        for m, kind in MARK.items():
            if any(c == m or c.endswith("/" + m) for c in cmd):
                out[int(p)] = kind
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
        if len(left) == 2 and left[0].isdigit() and left[1] != "0":       # "| 7  910B3 | OK | ..."
            card = int(left[0])
            cards[card] = {"hbm_mb": None, "aicore": None, "procs": []}
        elif card is not None and ":" in parts[2]:                          # "| 0 | 0000:42:00.0 | aicore | mem | hbm |"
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


def ledger_used(now):
    running, total = {}, 0
    if not os.path.exists(LEDGER):
        return 0
    for line in open(LEDGER):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        who = d.get("arm", d.get("id"))            # training and evaluation lines carry "arm", generation lines "id"
        if d.get("event") == "start":
            running[(d["card"], d["kind"], who, d["t0"])] = d["t0"]
        elif d.get("event") == "end":
            running.pop((d["card"], d["kind"], who, d["t0"]), None)
            total += int(d["seconds"])
    return total + sum(int(now - t0) for t0 in running.values())


def stop(pids, why):
    """Our processes only: SIGINT (the trainer saves nothing on interrupt; the ledger line is written by the wrapper), then SIGKILL."""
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
    ap.add_argument("--cap", type=int, default=1440000)   # a runaway guard (job-seconds; about 3x the expected total), not a budget
    ap.add_argument("--tick", type=int, default=20)
    ap.add_argument("--max-seconds", type=int, default=14400)
    a = ap.parse_args()
    os.makedirs(R, exist_ok=True)
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))
    log(f"watchdog start pid {os.getpid()} cap {a.cap} s tick {a.tick} s")
    started, seen, idle_since, last_foreign, peak, ticks = time.time(), False, None, {}, {}, 0
    cid = container_id()
    log(f"container {CONTAINER} id {cid[:12]}")
    try:
        while True:
            now = time.time()
            try:                                        # a failed sample is logged and skipped, never fatal
                jobs = our_jobs(cid)
                st = npu_state()
            except Exception as e:
                log(f"tick {ticks}: sampling failed, skipped: {e!r}")
                ticks += 1
                time.sleep(a.tick)
                continue
            sample = {"t": int(now), "cards": {}}
            for c in sorted(st):
                mine = [p for p in st[c]["procs"] if p[0] in jobs]
                foreign = [p for p in st[c]["procs"] if p[0] not in jobs]
                sample["cards"][str(c)] = {"aicore": st[c]["aicore"], "hbm_mb": st[c]["hbm_mb"], "ours": len(mine),
                                           "foreign": [[p[0], p[1][:40], p[2]] for p in foreign]}
                if st[c]["aicore"] is not None:
                    peak[str(c)] = max(peak.get(str(c), 0), st[c]["aicore"])
                if foreign and not last_foreign.get(c):
                    event("foreign-seen", card=c, procs=sample["cards"][str(c)]["foreign"])
                if foreign and last_foreign.get(c):
                    mine_pids = [p[0] for p in mine]
                    if mine_pids:
                        stop(mine_pids, "foreign process on card %d" % c)
                        event("yield", card=c)
            with open(UTIL, "a") as f:
                f.write(json.dumps(sample) + "\n")
            last_foreign = {c: bool(st[c]["procs"]) and not any(p[0] in jobs for p in st[c]["procs"]) for c in st}
            try:
                used = ledger_used(now)
            except Exception as e:
                log(f"tick {ticks}: ledger unreadable, cap not checked this tick: {e!r}")
                used = None
            if used is not None and used > a.cap:
                stop(list(jobs), "package card-time cap %d s reached (used %d s)" % (a.cap, used))
                event("cap", used=used)
            status = {"t": int(now), "uptime_s": int(now - started), "jobs": {str(k): v for k, v in jobs.items()},
                      "card_seconds_used": used, "cap": a.cap, "peak_aicore": peak, "ticks": ticks,
                      "cards": {c: {k: v for k, v in s.items() if k != "foreign"} for c, s in sample["cards"].items()}}
            with open(STATUS, "w") as f:
                json.dump(status, f, indent=1)
            ticks += 1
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
        log("watchdog end")


if __name__ == "__main__":
    main()
