#!/usr/bin/env python3
"""R22 generation watchdog: card-time caps and card yielding.

Runs on the host side of NPU-A with the system python (standard library only), reads /proc, docker,
npu-smi and /data/halo/diag/r22, and writes only under /data/halo/diag/r22.

  r22_watch.py [--cap 115200] [--cap2 57600] [--tick 30] [--grace 900] [--max-seconds 144000] [--dry-run]

Card time. The job wrappers append to card_seconds.jsonl a start line when a job is launched and an
end line (t1, rc) when the generator exits, however it exits. A job's card seconds are t1 - t0 once it
has ended, now - t0 while its process is alive, and (last time seen alive or its log written) - t0 if
it vanished without an end line. Two ceilings:
  --cap   115,200 s = 32 card-hours for the first batch (kinds smoke, gen, diag), in flight included;
          at the ceiling every generator of the first batch (kind gen) is stopped
  --cap2  a separate ceiling for the second batch (kind gen2); at it every gen2 job is stopped
The watchdog exits when nothing of ours is left to guard.

Yielding. A job holds a card from its start line. Processes on that card that are not ours (other
containers, host processes) and were not there when we took it are noted; one that is seen in two
consecutive ticks stops our jobs on that card. The foreign process is never touched. A stopped job is
not restarted here.

Ours = processes whose cgroup is the halo-npu container's. A generator is a process of ours whose
argv holds the generator script path (the production script or its fast-path launcher). The card of
a process is the npu-smi process table. --dry-run writes one status snapshot and stops nothing.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

R22 = "/data/halo/diag/r22"
LEDGER = R22 + "/card_seconds.jsonl"
EVENTS = R22 + "/watch_events.jsonl"
STATUS = R22 + "/watch_status.json"
LOG = R22 + "/watch.log"
PIDFILE = R22 + "/watch.pid"
GEN = "motion_gen/generate_sit_traj.py"
CONTAINER = "halo-npu"
SMOKE_ID = 99000
FIRST = ("smoke", "gen", "diag")         # kinds counted against --cap
SECOND = ("gen2",)                       # kinds counted against --cap2
KILL_AFTER = 90                          # seconds between SIGTERM and SIGKILL of a stopped job
DRY = [False]                            # a dry run prints its events and records none


def log(msg):
    line = time.strftime("%F %T") + " " + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def event(kind, **kw):
    log(kind + " " + json.dumps(kw, sort_keys=True))
    if not DRY[0]:
        with open(EVENTS, "a") as f:
            f.write(json.dumps(dict(t=int(time.time()), kind=kind, **kw), sort_keys=True) + "\n")


def is_generator(cmd):
    return any(c == GEN or c.endswith("/" + GEN) for c in cmd)


def our_processes(container):
    """pid -> (episode id or None, is a generator) for every process in our container."""
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open("/proc/" + p + "/cgroup") as f:
                cg = f.read()
            if container not in cg:
                continue
            with open("/proc/" + p + "/cmdline", "rb") as f:
                cmd = [c.decode(errors="replace") for c in f.read().split(b"\0")]
        except OSError:
            continue                                   # exited meanwhile
        if is_generator(cmd):
            arg = lambda name, d=None: cmd[cmd.index(name) + 1] if name in cmd else d
            local = arg("--local-eps")
            out[int(p)] = (int(arg("--shard-id", "0")) * 1000 + (int(local.split(",")[0]) if local else 0), True)
        else:
            out[int(p)] = (None, False)
    return out


def proc_start(pid):
    with open("/proc/%d/stat" % pid) as f:
        fields = f.read().rsplit(")", 1)[1].split()
    with open("/proc/stat") as f:
        btime = int(re.search(r"btime (\d+)", f.read()).group(1))
    return btime + int(fields[19]) // os.sysconf("SC_CLK_TCK")      # field 22 = starttime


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


def gen_log(j):
    if j["id"] == SMOKE_ID:
        return R22 + "/smoke_card7.log"
    return R22 + ("/gen2_%d.log" % j["id"] if j["kind"] == "gen2" else "/gen_%d.log" % j["id"])


def round_of(j):
    """1 + walk resamples so far, from the generator's log."""
    try:
        with open(gen_log(j), errors="ignore") as f:
            return 1 + f.read().count("resampling WALK")
    except OSError:
        return None


def read_ledger():
    """(kind, id, t0) -> job."""
    jobs = {}
    try:
        with open(LEDGER) as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        key = (d.get("kind", "gen"), int(d["id"]) if "id" in d else SMOKE_ID, int(d["t0"]))   # the smoke logs no id
        j = jobs.setdefault(key, {"kind": key[0], "id": key[1], "t0": key[2], "card": d["card"], "t1": None, "rc": None,
                                  "accepted": None, "pass": None, "last_seen": None, "stop": None, "tag": d.get("tag")})
        j["card"] = d["card"]
        if "t1" in d:
            j.update(t1=d["t1"], rc=d.get("rc"), accepted=d.get("accepted"), **{"pass": d.get("pass")})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=115200, help="card seconds of the first batch over all cards (32 h)")
    ap.add_argument("--cap2", type=int, default=57600, help="card seconds of the second batch (16 h)")
    ap.add_argument("--tick", type=int, default=30)
    ap.add_argument("--grace", type=int, default=900, help="seconds to wait for a launch when nothing of ours is alive")
    ap.add_argument("--max-seconds", type=int, default=144000, help="lifetime limit; our jobs are stopped when it is reached")
    ap.add_argument("--dry-run", action="store_true", help="one status snapshot; stops nothing and exits")
    a = ap.parse_args()
    DRY[0] = a.dry_run
    t_start = int(time.time())
    container = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", CONTAINER], capture_output=True, text=True).stdout.strip()
    if len(container) < 32:
        sys.exit("halo-npu container id not found")
    with open(PIDFILE, "w") as f:                  # how ops/r22_watch.sh finds this process (no pgrep -f patterns)
        f.write(str(os.getpid()) + "\n")
    base, new_foreign, stopping, last_alive, warned, done = {}, {}, {}, t_start, set(), set()

    def stop(procs, jid, why):
        pids = [p for p, (g, is_gen) in procs.items() if is_gen and g == jid]
        for p in pids:
            try:
                os.kill(p, signal.SIGTERM)
            except OSError:
                pass
        stopping[jid] = (time.time(), pids)
        event("stop", id=jid, pids=pids, reason=why)

    while True:
        try:
            now = int(time.time())
            jobs = read_ledger()
            procs = our_processes(container)
            alive = {g for g, is_gen in procs.values() if is_gen}
            known = {key[1] for key in jobs}
            for g in sorted(alive - known):                         # alive without any ledger line (the smoke)
                t0 = min(proc_start(p) for p, (gg, is_gen) in procs.items() if is_gen and gg == g)
                kind = "smoke" if g == SMOKE_ID else "gen"
                jobs[(kind, g, t0)] = {"kind": kind, "id": g, "t0": t0, "card": None, "t1": None, "rc": None,
                                       "accepted": None, "pass": None, "last_seen": None, "stop": None, "tag": None}
                event("count_from_process_start", id=g, t0=t0)
            cards = npu_state()
            pid_card = {pid: c for c, st in cards.items() for pid, _, _ in st["procs"]}
            for key, j in jobs.items():
                if j["t1"] is None and j["id"] in alive:
                    j["last_seen"] = now
                    j["card"] = next((pid_card[p] for p, (g, is_gen) in procs.items() if is_gen and g == j["id"] and p in pid_card),
                                     j["card"])
                    last_alive = now

            def seconds(j):
                if j["t1"] is not None:
                    return j["t1"] - j["t0"]
                if j["id"] in alive:
                    return now - j["t0"]
                try:
                    seen = max(j["last_seen"] or 0, os.path.getmtime(gen_log(j)))
                except OSError:
                    seen = j["last_seen"] or j["t0"]
                return max(0, int(seen) - j["t0"])

            total = sum(seconds(j) for j in jobs.values() if j["kind"] in FIRST)
            total2 = sum(seconds(j) for j in jobs.values() if j["kind"] in SECOND)

            def live(kinds):      # ids of generators of these kinds that are alive and not already being stopped
                return sorted({j["id"] for j in jobs.values() if j["kind"] in kinds and j["t1"] is None and j["id"] in alive}
                              - set(stopping))

            # yielding: a foreign process that was not on the card when we took it, seen in two consecutive ticks
            names = {pid: name for st in cards.values() for pid, name, _ in st["procs"]}
            held_on = {}
            for key, j in jobs.items():
                if j["t1"] is None and j["id"] in alive:
                    held_on.setdefault(j["card"], []).append(j["id"])
            for c, st in sorted(cards.items()):
                foreign = sorted(pid for pid, _, _ in st["procs"] if pid not in procs)
                if c in held_on and c not in base:
                    base[c] = foreign
                    event("take_card", card=c, jobs=held_on[c], baseline=["%d:%s" % (p, names.get(p)) for p in foreign])
                fresh = [pid for pid in foreign if c in base and pid not in base[c]]
                counts = {pid: new_foreign.get((c, pid), 0) + 1 for pid in fresh}
                new_foreign = {k: v for k, v in new_foreign.items() if k[0] != c}
                new_foreign.update({(c, pid): n for pid, n in counts.items()})
                if c in held_on and any(n >= 2 for n in counts.values()):
                    seen = ["%d:%s" % (pid, names.get(pid)) for pid, n in counts.items() if n >= 2]
                    for j in jobs.values():                      # recorded in the snapshot even in a dry run
                        if j["card"] == c and j["t1"] is None:
                            j["stop"] = "yield card %d to %s" % (c, seen)
                    if not a.dry_run:
                        for jid in held_on[c]:
                            stop(procs, jid, "yield card %d to %s" % (c, seen))
            status = {"now": now, "uptime_s": now - t_start, "card_seconds_total": total, "cap": a.cap, "left": a.cap - total,
                      "card_seconds_total2": total2, "cap2": a.cap2, "left2": a.cap2 - total2, "dry_run": a.dry_run,
                      "jobs": [], "cards": {}}
            for key, j in sorted(jobs.items(), key=lambda kv: (kv[1]["id"], kv[1]["t0"])):
                state = "ended" if j["t1"] is not None else "alive" if j["id"] in alive else "stopping" if j["stop"] else "vanished"
                status["jobs"].append({"kind": j["kind"], "id": j["id"], "card": j["card"], "state": state, "seconds": int(seconds(j)),
                                       "round": round_of(j) if state in ("alive", "stopping") else None,
                                       "rc": j["rc"], "accepted": j["accepted"], "pass": j["pass"], "stopped_as": j["stop"]})
            for c, st in sorted(cards.items()):
                status["cards"][str(c)] = {
                    "hbm_mb": st["hbm_mb"], "aicore": st["aicore"], "ours": sum(1 for p in procs if pid_card.get(p) == c),
                    "held": c in held_on, "jobs": sorted(held_on.get(c, [])),
                    "new_foreign": ["%d:%s x%d" % (p, names.get(p), n) for (cc, p), n in sorted(new_foreign.items()) if cc == c]}
            with open(STATUS, "w") as f:
                f.write(json.dumps(status, sort_keys=True) + "\n")
            if a.dry_run:
                print(json.dumps(status, indent=1, sort_keys=True))
                return

            # stopped jobs: SIGTERM -> SIGKILL after KILL_AFTER
            for jid, (t, pids) in list(stopping.items()):
                if all(p not in procs for p in pids):
                    del stopping[jid]
                elif time.time() - t > KILL_AFTER:
                    for p in pids:
                        try:
                            os.kill(p, signal.SIGKILL)
                        except OSError:
                            pass
                    del stopping[jid]
            # ceilings
            groups, why = (), ""
            if now - t_start > a.max_seconds:
                groups, why = ("gen",) + SECOND, "watchdog lifetime limit"
            elif total >= a.cap:
                groups, why = ("gen",), "card-time cap"
            elif total2 >= a.cap2:
                groups, why = SECOND, "second batch cap"
            if why and why not in done:
                targets = live(groups)
                for jid in targets:
                    stop(procs, jid, why)
                done.add(why)
                event("final_stop", reason=why, card_seconds_total=total, cap=a.cap, card_seconds_total2=total2, cap2=a.cap2,
                      stopped=targets)
            for name, amount, cap in (("cap_warning", total, a.cap), ("cap2_warning", total2, a.cap2)):
                if name not in warned and amount >= 0.9 * cap:
                    warned.add(name)
                    event(name, card_seconds_total=amount, cap=cap)
            if not live(("gen",) + SECOND) and now - last_alive > a.grace:
                event("idle_exit", card_seconds_total=total, cap=a.cap, card_seconds_total2=total2, cap2=a.cap2)
                return
        except Exception as e:                                   # a failed tick must not leave a cap unguarded
            event("tick_error", error=repr(e))
        time.sleep(a.tick)


if __name__ == "__main__":
    main()
