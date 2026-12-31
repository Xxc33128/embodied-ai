#!/usr/bin/env python3
"""Communication test of the 16-card synchronous training (inside the halo-npu container, launched with torchrun;
2026-12-03, HALO-VLA转向执行单 section 3 "验通信").   torchrun ... ops/sync5k_comm_test.py OUT_DIR LABEL

Every rank binds its own LOCAL_RANK. Test 1: each rank sends its own number (its rank, 0 .. world - 1) into one
all-reduce of the whole communication group; the sum is 0 + 1 + ... + world - 1, 120 for sixteen ranks, and every rank
must read it. Test 2:
tensors the size of the gradient traffic (50 million float32 = the trainable weights of the generator, about 200 MB)
all-reduced five times; per rank the time of each round, and the slowest rank after the warm-up round. Each node's
local rank 0 writes what the node runs on (Python, PyTorch, torch-npu, CANN, driver versions, host name, devices) and
rank 0 writes the result with the rank -> host / device map as JSON. The exit code is 0 only on every rank when it
read the expected sum and the big tensor's values are right.
"""
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()[:600]
    except Exception as ex:  # noqa: BLE001
        return "unavailable: " + repr(ex)[:80]


def node_info(rank):
    info = {"host": socket.gethostname().split(".")[0], "rank": rank, "python": platform.python_version(), "torch": torch.__version__}
    try:
        import torch_npu
        info["torch_npu"] = torch_npu.__version__
    except Exception as ex:  # noqa: BLE001
        info["torch_npu"] = repr(ex)[:80]
    info["npu_count"] = torch.npu.device_count()
    info["cann"] = os.environ.get("ASCEND_TOOLKIT_HOME", "?")
    info["versions"] = run(["cat", "/usr/local/Ascend/driver/version.info"]) or "driver version file not found"
    info["hccl_env"] = {k: os.environ[k] for k in ("HCCL_OVER_TCP", "HCCL_OVER_OFI", "HCCL_OVER_ROCE", "HCCL_BUFFSIZE") if os.environ.get(k)}
    return info


def main():
    out_dir, label = sys.argv[1], sys.argv[2]
    rank, local_rank, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", timeout=timedelta(minutes=30))
    os.makedirs(out_dir, exist_ok=True)
    if local_rank == 0:
        json.dump(node_info(rank), open(f"{out_dir}/{label}_node_rank{rank:02d}.json", "w"), indent=1)
    expect = world * (world - 1) // 2
    gathered = [None] * world
    dist.all_gather_object(gathered, f"{socket.gethostname().split('.')[0]} npu:{local_rank}")
    res = {"label": label, "world_size": world, "backend": "hccl", "rank_map": gathered, "tests": {}}
    # test 1: the ranks' own numbers
    x = torch.full((1,), rank, dtype=torch.int64, device=f"npu:{local_rank}")
    t0 = time.perf_counter()
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    got = int(x.item())
    res["tests"]["own_numbers"] = {"read": got, "expected": expect, "seconds": round(time.perf_counter() - t0, 4)}
    # test 2: gradient-sized tensors
    n = 50_000_000
    g = torch.full((n,), float(rank), dtype=torch.float32, device=f"npu:{local_rank}")
    times = []
    for _ in range(5):
        g.fill_(float(rank))              # the same buffer every round: refill it, or the sums would pile up
        torch.npu.synchronize()
        t0 = time.perf_counter()
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        torch.npu.synchronize()
        times.append(time.perf_counter() - t0)
    ok = bool(torch.all(g == float(expect)).item())      # after the last round: every element 0 + ... + world - 1
    t = torch.tensor([max(times[1:])], dtype=torch.float32, device=f"npu:{local_rank}")      # HCCL has no float64
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    res["tests"]["gradient_size"] = {"elements": n, "megabytes": round(n * 4 / 1e6, 1), "seconds_this_rank": [round(x, 4) for x in times],
                                     "slowest_rank_after_warmup_seconds": round(float(t.item()), 4), "values_correct": ok}
    if rank == 0:
        json.dump(res, open(f"{out_dir}/{label}_result.json", "w"), indent=1)
        print(json.dumps(res, indent=1), flush=True)
    good = got == expect and ok
    if not good:
        print(f"rank {rank}: FAILED (read {got}, values ok {ok})", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
