"""Per-iteration timing of one rsl_rl train.py log.

  python t4_env_ladder_parse.py LOG N ITERS WARM

Reads the trainer's own numbers: per iteration the collection and the learning time and the reported
steps per second. The steady-state figures are means over the last WARM logged iterations (the first
ones carry the torch.compile warm-up). Also reports whether the log shows an out-of-memory, a CUDA or
a physics error, and quotes the first such line and the last exception.
"""
import json
import re
import sys


def main():
    log, n, iters, warm = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    txt = re.sub(r"\x1b\[[0-9;]*m", "", open(log, "rb").read().decode("utf-8", "replace"))
    col = [float(x) for x in re.findall(r"Collection time: ([0-9.]+)s", txt)]
    lrn = [float(x) for x in re.findall(r"Learning time: ([0-9.]+)s", txt)]
    k = min(len(col), len(lrn))
    c, l = col[max(0, k - warm):k], lrn[max(0, k - warm):k]
    tot = [a + b for a, b in zip(c, l)]
    err = re.search(r"^.*(OutOfMemoryError|out of memory|CUDA error|cudaError|illegal memory access|"
                    r"std::bad_alloc|Unable to allocate|PhysX error|Segmentation fault|core dumped).*$", txt, re.M)
    tb = re.findall(r"^(\w+(?:Error|Exception)): (.*)$", txt, re.M)
    mean = lambda v: round(sum(v) / len(v), 3) if v else None
    print(json.dumps({
        "iters_logged": k, "iters_expected": iters,
        "iter_s_first": round(col[0] + lrn[0], 3) if k else None, "iter_s_all_mean": mean([a + b for a, b in zip(col[:k], lrn[:k])]),
        "collection_s_last": mean(c), "learning_s_last": mean(l), "iter_s_last": mean(tot),
        "env_steps_per_iteration": n * 24,
        "env_steps_per_s_last": round(n * 24 * len(tot) / sum(tot)) if tot and sum(tot) else None,
        "error": err.group(0).strip()[:200] if err else None, "last_exception": list(tb[-1])[:2] if tb else None,
    }))


if __name__ == "__main__":
    main()
