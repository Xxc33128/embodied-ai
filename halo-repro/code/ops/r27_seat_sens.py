"""R27: seat-loading threshold sensitivity for one replay half-record.

    python r27_seat_sens.py RECORD.json

Post-hoc check allowed by the pre-registration (per-step contact forces are archived): for every clip that
reached the seated end frame, recompute the longest loaded run with the seat threshold held at 50 N and the
ankle threshold moved (20 / 30 / 40 N / no ankle condition), over the first pass through the clip, using the
same chain-point accounting as r27_eval.py. Prints per-clip numbers and aggregate counts; writes nothing.
"""
import sys

import numpy as np

path = sys.argv[1]
r = __import__("json").load(open(path))
z = np.load(path + ".npz")
frame = z["frame"]
force = z["force"]
n_seat = len(r["seat_bodies"])
seat_n = float(r["thresholds"]["seat_n"])
THRESHOLDS = (20.0, 30.0, 40.0, None)

rows = []
for x in r["results"]:
    if not x["reached_sit_end"]:
        continue
    i = x["env"]
    f = frame[:, i].astype(int)
    chain = np.flatnonzero((f[1:] == 0) & (f[:-1] > 0))
    end = int(chain[0]) + 1 if len(chain) else len(f)
    seat = np.linalg.norm(force[:end, i, :n_seat], axis=-1).sum(axis=1)
    ank = np.linalg.norm(force[:end, i, n_seat:], axis=-1)
    on = seat >= seat_n
    runs = []
    for t in THRESHOLDS:
        loaded = on & ((ank < t).all(axis=1) if t is not None else True)
        best, run = 0, 0
        for v in loaded:
            run = run + 1 if v else 0
            best = max(best, run)
        runs.append(round(best / 50.0, 2))
    tail = slice(max(0, end - 50), end)
    rows.append((x["clip"], x["play_failed"], runs, float(seat[tail].mean()),
                 float(ank[tail, 0].mean()), float(ank[tail, 1].mean())))

print(f"[sens] {path.split('/')[-1]}: {len(rows)} clips reached sit_end")
for clip, failed, runs, seat_m, al, ar in rows:
    print(f"  {clip} failed={failed} run_s(ankle<20/30/40/None)={runs} "
          f"tail50: seat={seat_m:.0f}N ankL={al:.0f} ankR={ar:.0f}")
for j, t in enumerate(THRESHOLDS):
    n = sum(1 for _, _, runs, _, _, _ in rows if runs[j] >= 0.5)
    lab = f"ankle<{t:.0f}N" if t else "no-ankle"
    print(f"  stable(>=0.5s) with {lab}: {n}/{len(rows)}")
