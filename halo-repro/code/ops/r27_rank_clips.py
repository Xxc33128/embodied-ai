"""R27: rank the clips of one replay record (one host's half of a list) by how badly the tracker follows them.

    python r27_rank_clips.py TAG          run from the directory that holds r27_compare_tracking.py

Prints every clip's first pass (see r27_compare_tracking.py), the worst clips by the largest-limb error, the clips
that end with the least load on the seat, and those that end with the most load on the feet.
"""
import sys

from r27_compare_tracking import clip_stats

HEAD = "clip      L done strict maxerr  p90 >10cm >30cm  ankL/R    wrist  seat/aL/aR  reward"


def line(r):
    return "{:7s} {:4d} {:4s} {:5d} {:6.1f} {:5.1f} {:5.0f} {:5.0f} {:5.1f}/{:5.1f} {:5.1f}  {:5.0f}/{:4.0f}/{:4.0f}  {:6.1f}".format(
        r["clip"], r["L"], "Y" if r["comp"] else "n", r["strict"], r["mx"], r["p90"], 100 * r["gt10"], 100 * r["gt30"],
        r["ankL"], r["ankR"], r["wr"], r["seat"], r["aL"], r["aR"], r["rew"])


def show(title, rows):
    print(title)
    print(HEAD)
    for r in rows:
        print(line(r))


def main():
    rows = clip_stats(sys.argv[1])
    show(f"{sys.argv[1]}: {len(rows)} clips, by largest-limb error (all)", sorted(rows, key=lambda r: -r["mx"]))
    print()
    show("least load on the seat at the end (last 50 steps, median)", sorted(rows, key=lambda r: r["seat"])[:8])
    print()
    show("most load on the feet at the end (left + right)", sorted(rows, key=lambda r: -(r["aL"] + r["aR"]))[:8])
    print()
    show("lowest reward", sorted(rows, key=lambda r: r["rew"])[:8])


if __name__ == "__main__":
    main()
