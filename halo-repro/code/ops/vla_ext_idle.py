#!/usr/bin/env python3
"""One line for ops/vla_ext_status.sh (run on the machine that holds the farm): how many cards hold no process, which
parts of drives are open here, and what the keeper's last round saw. Every card empty while a part is open here means
the motions are not being made and nobody is waiting for a card: on 2026-12-11 that was so for nineteen hours (a part
was generated in full and never posted), and the status of the day showed eight quiet cards and nothing else.

  python3 /data/halo/ops/vla_ext_idle.py
"""
import os
import sys
import time

sys.path.insert(0, "/data/halo/ops")
import vla3_keeper as k    # noqa: E402


def main():
    t = k.card_table()
    idle = [c for c in sorted(t) if not t[c]["procs"]]
    mine = k.open_drives(0)
    beat = k.f.load(f"{k.WORK}/heartbeat_host0.json") or {}
    d = beat.get("drive") or {}
    age = (time.time() - beat["t"]) / 60 if beat.get("t") else -1
    line = (f"cards without a process on {k.HOSTNAME}: {len(idle)} of {len(t)}; open parts here: {mine or 'none'}; "
            f"last round {age:.0f} min ago saw slots {d.get('slots')}, generators {d.get('generators')}")
    if len(idle) == len(t) and mine and not d.get("slots") and age >= 0:
        line = "IDLE: every card is empty while a drive part is open here -- " + line
    print(line)


if __name__ == "__main__":
    main()
