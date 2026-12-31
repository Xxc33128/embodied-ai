#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Synchronous training over ranks, with full resumable checkpoints (2026-12-03, HALO-VLA转向执行单 sections 3-5).

In one update every rank consumes its A micro-batches of the global stream (data/sync_order.py) and the ranks
step together: DDP averages the gradients over the ranks, the finite guard and the optimizer step run on all
ranks in lockstep, and the learning rate follows the number of SUCCESSFUL updates. Before the forward pass of
global micro-batch m its noise, timesteps and dropout masks are seeded with (seed, m), so the micro-batch is
the same on every layout of the update on ranks and after every restart.

A full checkpoint is written at every milestone (each ``milestone_every`` successful updates, the end of the
budget, a planned stop, a STOP file): the trainable weights, the fingerprints of the frozen backbone, the
normalizer with its quaternion convention, the optimizer with the learning-rate plan, the successful, consumed
and skipped counts (the cursor is the consumed count: a skipped update's data is not read again), and every
rank's Python / NumPy / Torch / NPU random state. Each file goes to a temporary path, is flushed, and is
renamed; rank 0 reads the model and optimizer files back before it writes COMPLETE and moves the ``latest``
pointer, so a checkpoint that was interrupted is never resumed. A restart makes a new attempt directory and
continues the same stream — at the checkpoint's layout or at another one with the same global batch (resume).

The learning rate is a plan in segments over the successful-update count. Past the last segment it is an
error, not a cosine that turns up again: an extension names its segment explicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import socket
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .trainer import Trainer
from data.sync_order import keys_sha, micro_seed


class LrPlan:
    """Learning rate against the successful-update count, in segments that follow one another.

    A segment is ``{"from": u0, "until": u1, "type": "cosine" | "constant", "start": lr0, "end": lr1}``
    for the updates u0 .. u1 (1-based). A cosine goes from ``start`` at u0 to ``end`` at u1: the plan
    ``[{"from": 1, "until": 6000, "type": "cosine", "start": 1e-3, "end": 1e-5}]`` reaches 1e-5 at update
    6000. An extension continues from the end value it names, e.g. ``{"from": 6001, "until": 7000,
    "type": "constant", "start": 1e-5, "end": 1e-5}``.
    """

    def __init__(self, segments):
        self.segments = [dict(s) for s in segments]
        if not self.segments:
            raise ValueError("the learning-rate plan has no segment")
        for i, s in enumerate(self.segments):
            if s["type"] not in ("cosine", "constant"):
                raise ValueError(f"segment {i}: unknown type {s['type']!r}")
            if not (1 <= s["from"] <= s["until"]) or s["start"] <= 0 or s["end"] <= 0:
                raise ValueError(f"segment {i}: {s}")
            if i and s["from"] != self.segments[i - 1]["until"] + 1:
                raise ValueError(f"segment {i} does not follow segment {i - 1}: {self.segments}")

    def for_update(self, u: int) -> float:
        """Learning rate of update number ``u`` (1-based)."""
        for s in self.segments:
            if s["from"] <= u <= s["until"]:
                if s["type"] == "constant":
                    return float(s["start"])
                w = (u - s["from"]) / (s["until"] - s["from"])
                return float(s["end"]) + (float(s["start"]) - float(s["end"])) * (1.0 + math.cos(math.pi * w)) / 2.0
        raise RuntimeError(f"no learning-rate segment covers update {u}: the plan ends at update "
                           f"{self.segments[-1]['until']}; extend it explicitly")

    def after_steps(self, k: int) -> float:
        """Learning rate after k scheduler steps (k successful updates done), i.e. of update k + 1. At and past
        the plan's end it is the last segment's end value: the step after the final update is bookkeeping, and a
        run cannot ask for an update past the end (train_sync.py refuses a budget beyond the plan, and an
        extension names its segment explicitly)."""
        if k >= self.segments[-1]["until"]:
            return float(self.segments[-1]["end"])
        return self.for_update(k + 1)

    @property
    def last_update(self) -> int:
        return self.segments[-1]["until"]


class StepLr:
    """Applies the plan to the single parameter group; the state is the number of scheduler steps."""

    def __init__(self, optimizer, plan: LrPlan):
        if len(optimizer.param_groups) != 1:
            raise RuntimeError("the synchronous job expects one parameter group (the VLM is frozen)")
        self.optimizer, self.plan, self.steps = optimizer, plan, 0
        self.apply()

    def apply(self):
        lr = self.plan.after_steps(self.steps)
        self.optimizer.param_groups[0]["lr"] = lr
        return lr

    def step(self):
        self.steps += 1
        return self.apply()


def _bytes(t: torch.Tensor) -> bytes:
    """Raw bytes of a tensor on the CPU, any dtype. A copy into a fresh contiguous tensor: a one-element strided
    slice is "contiguous" to torch (size-1 dims ignore the stride) and clone() preserves strides, so neither
    contiguous() nor clone() would make the re-typed view legal."""
    t = t.detach().cpu()
    if t.numel() == 0:
        return b""
    out = torch.empty_like(t, memory_format=torch.contiguous_format)
    out.copy_(t)
    return out.view(torch.uint8).numpy().tobytes()


def tensors_sha(named) -> str:
    """SHA-256 over (name, raw bytes) of name-sorted tensors on the CPU."""
    h = hashlib.sha256()
    for n, t in sorted(named):
        h.update(n.encode())
        h.update(_bytes(t))
    return h.hexdigest()


def trainable_state(model) -> Dict[str, torch.Tensor]:
    return {n: p.detach().to(torch.float32).cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def frozen_state(model):
    """Name, tensor of every parameter that no update may change and every buffer."""
    for n, p in model.named_parameters():
        if not p.requires_grad:
            yield n, p
    for n, b in model.named_buffers():
        yield n, b


FROZEN_PROBE_STRIDE = 4097


def frozen_probe(model) -> str:
    """Cheap fingerprint of the frozen backbone: SHA-256 over the names and every 4097th element of its tensors."""
    h = hashlib.sha256()
    n_items = 0
    for n, t in sorted(frozen_state(model)):
        h.update(n.encode())
        flat = t.detach().reshape(-1)
        if flat.numel():
            h.update(_bytes(flat[::FROZEN_PROBE_STRIDE]))
            n_items += 1
    h.update(f"stride={FROZEN_PROBE_STRIDE} tensors={n_items}".encode())
    return h.hexdigest()


def _npu():
    """torch.npu when torch-npu is installed (the entry point loads it with torch), else None."""
    return getattr(torch, "npu", None)


def rng_state(device) -> Dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    try:
        if _npu() is not None and _npu().is_available():
            st["npu"] = _npu().get_rng_state(device)
    except Exception as ex:  # noqa: BLE001 - recorded, not hidden
        st["npu"], st["npu_error"] = None, repr(ex)[:160]
    return st


def set_rng_state(st: Dict, device):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu().to(torch.uint8))
    if st.get("npu") is not None and _npu() is not None:
        _npu().set_rng_state(st["npu"].cpu().to(torch.uint8), device)


def save_atomic(obj, path: Path):
    """torch.save to a temporary file next to ``path``, flushed, then renamed onto ``path``."""
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SyncTrainer(Trainer):
    """The base Trainer (model, optimizer, loss, inpainting, tail weighting, logging) with the synchronous loop."""

    def __init__(self, model, train_loader: DataLoader, config: Dict, device: str, *, plan, sync: Dict,
                 layers: int = 1, card_group=None, cards_group=None):
        # several ranks a card (scripts/train_sync.py): no DDP — before each step the gradients are averaged over the
        # ranks of the card (through the host, card_group) and over the cards (HCCL in cards_group, the cards' first
        # ranks), see _average_layers — so that the update is the mean over every rank's micro-batches, as with one
        # rank a card
        super().__init__(model, train_loader, None, config, device, wrap_ddp=layers == 1)
        self.plan = LrPlan(plan)
        self.scheduler = StepLr(self.optimizer, self.plan)      # replaces the base class's cosine
        self.sync = dict(sync)
        self.layers, self.card_group, self.cards_group = int(layers), card_group, cards_group
        self._share = self._share_fd = None            # the card's shared buffer (_open_share), made at the first step
        self.run_dir = Path(self.sync["run_dir"])
        self.successful = int(self.sync.get("successful", 0))
        self.consumed = int(self.sync.get("consumed", 0))
        self.skips = int(self.sync.get("skips", 0))
        self.milestones = set(int(x) for x in self.sync.get("milestones", ()))
        self.log_every = int(self.sync.get("log_every", 10))
        self._updates = open(self.run_dir / "updates.jsonl", "a") if self.is_main else None
        self._own = (open(self.run_dir / f"rank_{self.rank:02d}_updates.jsonl", "a")
                     if self.sync.get("own_records") else None)
        self._t_train = 0.0
        self.resume_meta = None
        self._stop = None                               # why the ranks agreed to end (set at every update, _record_update)

    # ---------------------------------------------------------------- resume
    def resume(self, d: Path) -> Dict:
        """Continue from the complete checkpoint in ``d`` (train_sync.py picks the latest).

        The layout may change here (2026-12-08): the attempt may run with other numbers of ranks and of micro-batches
        a rank when the global batch is the same, e.g. 8 x 40 after 16 x 20. An update is the same W*A micro-batches
        of the stream whichever rank takes them, each seeded with its global number, and the loop re-seeds every
        generator before its first micro-batch, so a rank of the new layout needs no random state of the old one;
        the order the gradients are summed in changes, as between any two layouts (ops/sync5k_joint_update_prereg.json).
        """
        meta = json.load(open(d / "meta.json"))
        A, B = self.accumulation_steps, int(self.sync["batch_size"])
        expect = {"batch_size": B, "global_batch": self.world_size * A * B,
                  "seed": int(self.sync["seed"]), "pool_keys_sha256": self.sync["pool_keys_sha256"],
                  "normalizer_sha256": self.sync["normalizer_sha256"]}
        bad = {k: (meta.get(k), v) for k, v in expect.items() if meta.get(k) != v}
        if bad:
            raise RuntimeError(f"checkpoint {d.name} was made with other settings: {bad}")
        was, now = (int(meta["world_size"]), int(meta["accum"])), (self.world_size, A)
        self.layout_handover = None if was == now else {"from": list(was), "to": list(now), "checkpoint": d.name}
        probe = frozen_probe(self.raw_model)
        model = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        if model["frozen_probe"] != probe:
            raise RuntimeError(f"checkpoint {d.name}: the frozen backbone differs (probe {model['frozen_probe'][:12]} "
                               f"vs {probe[:12]})")
        with torch.no_grad():
            for n, p in self.raw_model.named_parameters():
                if p.requires_grad:
                    p.copy_(model["trainable"][n].to(device=p.device, dtype=p.dtype))
        loaded_sha = tensors_sha(trainable_state(self.raw_model).items())
        if loaded_sha != model["trainable_sha256"]:
            raise RuntimeError("the trainable weights read back from the checkpoint differ from its fingerprint")
        opt = torch.load(d / "optim.pt", map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(opt["optimizer"])
        self.successful, self.consumed, self.skips = int(opt["successful"]), int(opt["consumed"]), int(opt["skips"])
        self.scheduler.steps = int(opt["lr_steps"])
        lr = self.scheduler.apply()
        if abs(lr - float(opt["optimizer"]["param_groups"][0]["lr"])) > 1e-15 * max(1.0, lr):
            raise RuntimeError(f"the plan gives lr {lr} after {self.scheduler.steps} steps, the checkpoint kept {lr}")
        # the segments up to the cursor must be the ones the checkpoint was trained on; later ones may extend the plan
        if self.plan.segments[:len(opt["plan"])] != opt["plan"]:
            raise RuntimeError("the learning-rate plan of this attempt differs from the checkpoint's up to its cursor")
        rank_file = d / f"rank_{self.rank:02d}.pt"
        if rank_file.is_file():
            set_rng_state(torch.load(rank_file, map_location="cpu", weights_only=False)["rng"], self.device)
        elif self.layout_handover is None:
            raise RuntimeError(f"checkpoint {d.name} has no random state for rank {self.rank}")
        self.resume_meta = meta
        self.logger.info(f"resumed from {d.name}: successful {self.successful}, consumed {self.consumed}, "
                         f"skipped {self.skips}, lr {lr:.3e}, made {meta['finished']}")
        print(f"[rank {self.rank}] resumed from {d.name} at update {self.consumed}"
              + (f" (layout handover {self.layout_handover['from'][0]}x{self.layout_handover['from'][1]} -> "
                 f"{self.world_size}x{A}, global batch {self.world_size * A * B})" if self.layout_handover else ""),
              flush=True)
        return meta

    # ---------------------------------------------------------------- one update
    def _seed_micro(self, m: int):
        s = micro_seed(int(self.sync["seed"]), m)
        random.seed(s)
        np.random.seed(s % (2 ** 32))
        torch.manual_seed(s)
        if self._npu is not None and self._npu.is_available():
            self._npu.manual_seed_all(s)

    def train_sync(self, stop_update: int) -> str:
        """Consume the updates ``self.consumed .. stop_update - 1``; return why the loop ended."""
        self.model.train()
        sampler = self.train_loader.batch_sampler
        view = self.train_loader.dataset
        A, B, W = self.accumulation_steps, int(self.sync["batch_size"]), self.world_size
        order = view.order
        diag = set(int(x) for x in self.sync.get("diag_updates", ()))
        diag_dir = self.run_dir / "diag"
        tail_on = self.tail_loss_weight is not None
        first = self.consumed
        self._attempt_first = first
        self.optimizer.zero_grad()
        reason, i = "budget", -1
        t_end = time.perf_counter()
        t_post_end = t_end                # when the previous update's averaging, step and records ended: the loader runs from there
        t_train0 = time.perf_counter()
        self._t0 = t_train0
        self._log(f"synchronous training: world {W}, {A} micro-batches of {B} a rank, global batch {W * A * B}"
                  + (f", {self.layers} ranks a card (no DDP: over the ranks of a card through the host, over the cards by HCCL among the cards' first ranks)" if self.layers > 1 else "")
                  + f"; updates {first}..{stop_update - 1}; pool {order.n} positions = {order.n / (W * A * B):.2f} updates an epoch; "
                  f"milestones {sorted(self.milestones)}; plan {self.plan.segments}")

        for i, batch in enumerate(self.train_loader):
            u = sampler.first + i // A
            a = i % A
            m = sampler.micro(u, a)
            now = time.perf_counter()
            if a == 0:                     # what an update's time is made of (the ranks' records keep "phases"): the previous
                t_update, wait, micro_losses, m_first = now, 0.0, [], m      # update's averaging, step and records; then
                phases = {"post": t_post_end - t_end, "avg": 0.0, "step": 0.0}   # the loader's wait, the micro-batches, the rest
            wait += now - (t_post_end if a == 0 else t_end)
            self._seed_micro(m)
            rgb, language, trajectory = self._batch_to_device(batch)
            last = a == A - 1
            # DDP reduces at the last micro-batch only; without DDP (several ranks a card) the gradients are averaged below
            with self.model.no_sync() if (self.is_distributed and self.layers == 1 and not last) else nullcontext():
                noise = torch.randn_like(trajectory)
                t = self.flow_scheduler.sample_timestep(trajectory.shape[0], self.device)
                noisy_traj = self.flow_scheduler.add_noise(trajectory, noise, t)
                velocity_target = self.flow_scheduler.get_velocity_target(trajectory, noise)
                noisy_traj, model_t, flow_mask = self._apply_prev_chunk_inpainting(trajectory, noisy_traj, t)
                weight = None
                if tail_on:
                    weight, _ = self._tail_position_weight(flow_mask, batch.get("real_len"))
                outputs = self.model(rgb, language, noisy_trajectory=noisy_traj, timestep=model_t)
                losses = self.flow_loss_fn(outputs["velocity"], velocity_target, mask=flow_mask, weight=weight)
                (losses["loss"] / A).backward()
            micro_losses.append(losses["loss"].item())          # synchronizes; the next update's decisions need it
            t_end = time.perf_counter()

            if not last:
                continue
            # ---- the ranks step together
            t_s = time.perf_counter()
            if self.layers > 1:
                self._average_layers()
            phases["avg"] = time.perf_counter() - t_s
            t_s = time.perf_counter()
            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get("max_grad_norm", 1.0),
                                                        error_if_nonfinite=False)
            norm = float(total_norm.item())
            finite = math.isfinite(norm)
            grads = ({n: p.grad.detach().to(torch.float32).cpu().clone()
                      for n, p in self.raw_model.named_parameters() if p.requires_grad and p.grad is not None}
                     if u in diag else None)
            if finite:
                lr_used = self.optimizer.param_groups[0]["lr"]        # what THIS update ran with
                self.optimizer.step()
                self.scheduler.step()
                self.successful += 1
            else:
                self.skips += 1
                if self.is_main:
                    print(f"[nan-guard] update {u}: non-finite grad norm {norm}; the ranks skip the optimizer step "
                          f"together ({self.skips} so far)", flush=True)
            self.consumed = u + 1
            self.optimizer.zero_grad()
            phases["step"] = time.perf_counter() - t_s      # clipping, the norm, the optimizer, the scheduler
            params = trainable_state(self.raw_model) if u in diag else None
            self._record_update(u, m_first, m, micro_losses, norm, finite, t_update, wait, grads, params, diag_dir,
                                lr_used if finite else None, phases, self._stop_reason(u, stop_update))
            stop = self._after_update(u, stop_update)     # the reason every rank agreed on (_record_update)
            t_post_end = time.perf_counter()
            if stop:
                reason = stop
                break

        if i < 0:
            raise RuntimeError(f"nothing to train: consumed {first}, stop {stop_update}")
        self._t_train += time.perf_counter() - t_train0
        self._log(f"loop ended ({reason}) after update {self.consumed - 1}: successful {self.successful}, "
                  f"skipped {self.skips}, training time {self._t_train / 3600:.2f} h")
        return reason

    def _average_layers(self):
        """Several ranks a card, no DDP: the gradients each rank accumulated are averaged over all W*A micro-batches of
        the update — as DDP gives with one rank a card — in three steps that leave every rank with the same bits.
        (1) Each rank of the card lays its gradient down in its own slot of the card's shared buffer (one piece of
            memory the K processes of the card map, _open_share); the card's first rank sums the slots in the order of
            the card's ranks (not reduced: a sum whose order differs between two ranks left them 3e-8 apart, and the
            ranks must step on the same gradient; the lockstep check below allows 1e-9) and divides by K.
        (2) The mean over the cards: the card's first rank all_reduces the card's mean with HCCL in the cards' group
            (one rank a device, over every node) and divides by the number of cards — HCCL gives every member the same
            bits, as DDP relies on.
        (3) The result goes into the buffer's last slot; every rank of the card takes it from there.
        The sums are those of the all_gather version (the same operands in the same order), so the bits are the same;
        only the transport changed: through sockets on the loopback interface the exchange took half of an update at
        four ranks a card (4.6 of 10.6 s over two nodes, 2026-12-08)."""
        params = [p for p in self.raw_model.parameters() if p.requires_grad and p.grad is not None]
        group = self.card_group
        k, me = dist.get_world_size(group), dist.get_rank(group)
        n = sum(p.grad.numel() for p in params)
        if self._share is None:
            self._open_share(k, n)
        slot, result = self._share[me * n:(me + 1) * n], self._share[k * n:]
        off = 0
        for p in params:                                            # (1) this rank's gradient, on the host
            g = p.grad.detach().to("cpu", dtype=torch.float32).reshape(-1)
            slot[off:off + g.numel()].copy_(g)
            off += g.numel()
        dist.barrier(group=group)                                   # the card's slots are complete
        if me == 0:
            total = slot.clone()
            for l in range(1, k):
                total += self._share[l * n:(l + 1) * n]
            total.div_(k)
            cards = dist.get_world_size(self.cards_group)
            if cards > 1:                                           # (2) on the device, among the cards' first ranks
                bucket = total.to(self.device)
                dist.all_reduce(bucket, group=self.cards_group)
                bucket.div_(cards)
                total = bucket.to("cpu")
            result.copy_(total)                                     # (3)
        dist.barrier(group=group)                                   # the card's mean is in the last slot
        off = 0
        for p in params:                                            # (3) every rank of the card takes it
            size = p.grad.numel()
            p.grad.copy_(result[off:off + size].to(device=p.grad.device, dtype=p.grad.dtype).view(p.grad.shape))
            off += size

    def _open_share(self, k, n):
        """The card's shared buffer for _average_layers: k + 1 slots of n float32 — an in-memory file (memfd, Linux) the
        card's first rank creates and hands to the other ranks of the card by its descriptor (they open it through
        /proc), so that nothing goes through sockets or to a disk; without memfd a file in SYNC5K_SHARE_DIR, which must
        then be local to the node (the container's /dev/shm is 64 MB)."""
        group = self.card_group
        first = dist.get_process_group_ranks(group)[0]
        path = Path(self.sync.get("share_dir", "/tmp")) / f"halo_sync5k_card{first:03d}_{k}x{n}.f32"
        held = [None]
        if dist.get_rank(group) == 0:
            if hasattr(os, "memfd_create"):
                self._share_fd = os.memfd_create(f"halo_sync5k_card{first}", 0)
                os.ftruncate(self._share_fd, (k + 1) * n * 4)
                held = [f"/proc/{os.getpid()}/fd/{self._share_fd}"]
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "wb") as f:                         # (re)created at the buffer's size
                    f.truncate((k + 1) * n * 4)
        dist.broadcast_object_list(held, src=first, group=group)    # where the buffer lives: the first rank's word
        self._share = torch.from_file(held[0] or str(path), shared=True, size=(k + 1) * n, dtype=torch.float32)

    @property
    def _npu(self):
        return getattr(torch, "npu", None)

    def _stop_reason(self, u: int, stop_update: int) -> Optional[str]:
        """Why the attempt should end after update ``u``, as THIS rank sees it.

        The ranks do not all see the same thing at the same update. A STOP file is created on one node and shows up on
        the other only when that node's NFS caches refresh: on 2026-12-08 at 14:49 the 32 ranks on the node that wrote
        it stopped after update 601 and waited in the checkpoint's barrier, the 32 on the other node went on to update
        602 and waited in its collectives; gloo timed out after 1800 s and the attempt died instead of stopping (33
        minutes, the checkpoint of update 601 incomplete; the run resumed from the milestone at 600). So the training
        loop hands this rank's reason to _record_update, which gathers every rank's, and the attempt ends after the
        first update at which ANY rank has a reason (_after_update)."""
        stop = None
        if self.consumed >= int(self.sync["max_updates"]):
            stop = "budget"
        elif self.consumed >= stop_update:
            stop = "stop-after"
        hook = self.sync.get("stop_hook")
        if stop is None and hook is not None:
            stop = hook()                      # a wall-clock limit or the like, decided at an update boundary
        if (self.run_dir / "STOP").exists():
            stop = "STOP-file"
        return stop

    def _after_update(self, u: int, stop_update: int) -> Optional[str]:
        """Why the attempt ends after update ``u`` — the reason the ranks agreed on (self._stop, set by _record_update
        from every rank's _stop_reason) —, with a full checkpoint at every ending and every milestone."""
        stop = self._stop
        if stop or self.successful in self.milestones:
            self._checkpoint(stop or "milestone")
        return stop

    # ---------------------------------------------------------------- records
    def _record_update(self, u, m_first, m_last, micro_losses, norm, finite, t_update, wait, grads, params, diag_dir,
                       lr_used=None, phases=None, stop=None):
        view = self.train_loader.dataset
        B, order = int(self.sync["batch_size"]), self.train_loader.dataset.order
        positions = range(m_first * B, (m_last + 1) * B)
        keys = [view.key(p) for p in positions]
        mirrors = sum(1 for p in positions if order.mirror(p))
        mine = {"rank": self.rank, "m_first": m_first, "m_last": m_last, "keys": keys, "mirror": mirrors,
                "loss": micro_losses, "grad_norm": norm, "stepped": bool(finite),
                "time": time.perf_counter() - t_update, "wait": wait,
                "phases": {k: round(v, 3) for k, v in phases.items()} if phases else None,
                "stop": stop}               # why this rank would end the attempt here (_stop_reason); agreed below
        if grads is not None:
            mine["grad_sha256"] = tensors_sha(grads.items())
            mine["param_sha256"] = tensors_sha(params.items())
        gathered = [None] * self.world_size if self.is_distributed else [mine]
        if self.is_distributed:
            dist.all_gather_object(gathered, mine)
        gathered.sort(key=lambda r: r["rank"])
        A, W = self.accumulation_steps, self.world_size

        if grads is not None:
            diag_dir.mkdir(parents=True, exist_ok=True)
            if self.rank in (0, W - 1):
                save_atomic({"update": u, "grad": grads, "param": params},
                            diag_dir / f"u{u:05d}_rank{self.rank:02d}.pt")
            same = {r["grad_sha256"] for r in gathered} | {r["param_sha256"] for r in gathered}
            if len(same) != 2:
                raise RuntimeError(f"update {u}: the ranks' gradients or weights differ after the joint step: {same}")

        # every rank checks the lockstep, so a disagreement stops the job on all ranks
        if len({r["stepped"] for r in gathered}) != 1:
            raise RuntimeError(f"update {u}: the ranks disagree on stepping: {[r['stepped'] for r in gathered]}")
        norms = [r["grad_norm"] for r in gathered]
        if max(norms) - min(norms) > 1e-9 * max(1.0, max(norms)):
            raise RuntimeError(f"update {u}: the grad norms differ over the ranks: {norms}")
        for r in gathered:
            if (r["m_first"], r["m_last"]) != (u * W * A + r["rank"] * A, u * W * A + r["rank"] * A + A - 1):
                raise RuntimeError(f"update {u}, rank {r['rank']}: micro-batches {r['m_first']}..{r['m_last']} are not its share")
        self._stop = next((r["stop"] for r in gathered if r.get("stop")), None)   # one rank's reason ends the attempt on all
        if self._own is not None:
            self._own.write(json.dumps(mine) + "\n")
            self._own.flush()
        if not self.is_main:
            return

        all_keys = [k for r in gathered for k in r["keys"]]
        # A repeat is a fault inside one epoch's segment (a permutation would be broken), but an update that
        # straddles an epoch boundary reads the tail of one permutation and the head of the next, and the same
        # pool position can be in both: that is how epoch-based sampling behaves (the official recipe shuffles
        # epochs the same way). Repeats across the boundary are counted, not raised on.
        seg = {}
        for r in gathered:
            for p in range(r["m_first"] * B, (r["m_last"] + 1) * B):
                seg.setdefault(p // order.n, []).append(view.key(p))
        for e, keys in seg.items():
            if len(keys) != len(set(keys)):
                raise RuntimeError(f"update {u}: a key appears twice inside epoch {e}'s segment of the batch")
        repeats = len(all_keys) - len(set(all_keys))
        rec = {
            "update": u, "consumed": u + 1, "successful": self.successful, "stop": self._stop,
            "lr": lr_used if lr_used is not None else self.optimizer.param_groups[0]["lr"],
            "lr_after": self.optimizer.param_groups[0]["lr"],
            "grad_norm": norm, "stepped": bool(finite), "skips": self.skips,
            "global_batch": W * A * B, "keys_sha256": keys_sha(all_keys), "keys_file": bool(self.sync.get("record_keys")),
            "loss_mean": float(np.mean([x for r in gathered for x in r["loss"]])),
            "loss_by_rank": [float(np.mean(r["loss"])) for r in gathered],
            "time_s_by_rank": [round(r["time"], 3) for r in gathered],
            "data_wait_s_by_rank": [round(r["wait"], 3) for r in gathered],
            # what an update's time is made of, per rank: post = the previous update's averaging, step and records (outside
            # this update's time); avg and step = inside it; the rest is the loader's wait and the micro-batches
            "phases_by_rank": [r.get("phases") for r in gathered],
            "grad_norm_by_rank": norms,
            "mirrored": sum(r["mirror"] for r in gathered),
            "boundary_repeats": repeats,
            "epochs": sorted({p // order.n for r in gathered for p in range(r["m_first"] * B, (r["m_last"] + 1) * B)}),
            "keys": all_keys if self.sync.get("record_keys") else None,
        }
        self._updates.write(json.dumps(rec) + "\n")
        self._updates.flush()
        if self.writer is not None:
            self.writer.add_scalar("train/loss", rec["loss_mean"], u + 1)
            self.writer.add_scalar("train/lr", rec["lr"], u + 1)
            self.writer.add_scalar("train/grad_norm", norm, u + 1)
            self.writer.add_scalar("perf/update_seconds", rec["time_s_by_rank"][0], u + 1)
        done_here = self.consumed - self._attempt_first
        if self.log_every > 0 and (done_here % self.log_every == 0 or done_here == 1):
            slow, fast = max(rec["time_s_by_rank"]), min(rec["time_s_by_rank"])
            secs = rec["time_s_by_rank"][0]
            try:
                hbm = self._npu.max_memory_allocated() / 1e9 if self._npu is not None else float("nan")
            except Exception:  # noqa: BLE001
                hbm = float("nan")
            self._log(f"update {u + 1}: loss {rec['loss_mean']:.4f}, grad norm {norm:.3f}, lr {rec['lr']:.3e}, "
                      f"{secs:.1f} s (ranks {fast:.1f}-{slow:.1f}; data wait {100 * rec['data_wait_s_by_rank'][0] / max(secs, 1e-9):.0f}%), "
                      f"{W * A * B / max(secs, 1e-9):.0f} samples/s, HBM peak {hbm:.1f} GB, mirrored {rec['mirrored']}, "
                      f"epochs {rec['epochs']}")
        elapsed = time.perf_counter() - self._t0
        left = self.sync.get("seconds_left")
        self._log(f"elapsed {elapsed / 3600:.2f} h in this attempt" + (f", about {left(self) / 3600:.1f} h to the end of the budget"
                                                                      if left else ""))

    def _log(self, msg: str):
        if self.is_main:
            self.logger.info(msg)

    # ---------------------------------------------------------------- checkpoint
    def _checkpoint(self, why: str):
        """Full checkpoint of the job at a complete point (after the optimizer step and zero_grad), all ranks."""
        ck = self.run_dir / "train_ckpt"
        d = ck / f"u{self.consumed:06d}_a{int(self.sync['attempt']):02d}"     # the consumed count is unique in an attempt
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        probe = frozen_probe(self.raw_model)
        save_atomic({"rank": self.rank, "host": socket.gethostname().split(".")[0], "device": str(self.device),
                     "rng": rng_state(self.device), "consumed": self.consumed, "successful": self.successful,
                     "lr_steps": self.scheduler.steps, "frozen_probe": probe, "made": _stamp()},
                    d / f"rank_{self.rank:02d}.pt")
        t_rank = time.perf_counter() - t0
        if self.is_distributed:
            dist.barrier()
        if not self.is_main:
            if self.is_distributed:
                dist.barrier()
            return

        t1 = time.perf_counter()
        trainable = trainable_state(self.raw_model)
        sha = tensors_sha(trainable.items())
        norm = self.raw_model.normalizer
        save_atomic({"trainable": trainable, "trainable_sha256": sha, "frozen_probe": probe,
                     "frozen_sha256": self.sync.get("frozen_sha256"), "backbone": self.sync.get("backbone"),
                     "normalizer": {k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v) for k, v in norm.state_dict().items()},
                     "quat_sign_canon": bool(getattr(norm, "quat_sign_canon", False)),
                     "normalizer_sha256": self.sync["normalizer_sha256"],
                     "model_config": self.sync.get("model_config")}, d / "model.pt")
        save_atomic({"optimizer": _to_cpu(self.optimizer.state_dict()), "plan": self.plan.segments,
                     "lr_steps": self.scheduler.steps, "successful": self.successful, "consumed": self.consumed,
                     "skips": self.skips}, d / "optim.pt")
        t_write = time.perf_counter() - t1
        t2 = time.perf_counter()
        back_model = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        back_opt = torch.load(d / "optim.pt", map_location="cpu", weights_only=False)
        if back_model["trainable_sha256"] != sha or tensors_sha(back_model["trainable"].items()) != sha:
            raise RuntimeError("the model file read back does not match the weights it should hold")
        if (back_opt["consumed"], back_opt["successful"]) != (self.consumed, self.successful):
            raise RuntimeError("the optimizer file read back does not match the counters")
        n_state = len(back_opt["optimizer"]["state"])
        if n_state != len(trainable):
            raise RuntimeError(f"the optimizer state covers {n_state} tensors, the model has {len(trainable)} trainable ones")
        t_verify = time.perf_counter() - t2
        sizes = {p.name: p.stat().st_size for p in sorted(d.iterdir())}
        meta = {
            "checkpoint": d.name, "why": why, "attempt": int(self.sync["attempt"]), "finished": _stamp(),
            "world_size": self.world_size, "ranks_per_card": self.sync.get("ranks_per_card", 1),
            "accum": self.accumulation_steps, "batch_size": int(self.sync["batch_size"]),
            "global_batch": self.world_size * self.accumulation_steps * int(self.sync["batch_size"]),
            "seed": int(self.sync["seed"]), "pool_keys_sha256": self.sync["pool_keys_sha256"], "pool_positions": self.sync.get("pool_positions"),
            "normalizer_sha256": self.sync["normalizer_sha256"], "quat_sign_canon": back_model["quat_sign_canon"],
            "trainable_sha256": sha, "trainable_tensors": len(trainable), "trainable_parameters": int(sum(t.numel() for t in trainable.values())),
            "frozen_sha256": self.sync.get("frozen_sha256"), "frozen_probe": probe, "backbone": self.sync.get("backbone"),
            "plan": self.plan.segments, "lr_steps": self.scheduler.steps, "lr": self.optimizer.param_groups[0]["lr"],
            "successful": self.successful, "consumed": self.consumed, "skips": self.skips, "next_update": self.consumed,
            "hosts": self.sync.get("hosts"), "config_sha256": self.sync.get("config_sha256"), "code_sha256": self.sync.get("code_sha256"),
            "seconds": {"rank_file": round(t_rank, 2), "write": round(t_write, 2), "read_back": round(t_verify, 2),
                        "total_rank0": round(time.perf_counter() - t0, 2)},
            "files": sizes,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        # complete only now: a restart resumes a directory that has the marker and the pointer, never a partial one
        (d / "COMPLETE").write_text(f"{why}\n")
        tmp = ck / f"latest.tmp{os.getpid()}"
        tmp.write_text(d.name + "\n")
        os.replace(tmp, ck / "latest")

        # inference weights for ops/vla_eval.py in the snapshot format, and the record it reads next to them
        ckpt = self.run_dir / "ckpt"
        ckpt.mkdir(parents=True, exist_ok=True)
        name = f"u{self.successful:06d}.pt"
        save_atomic({"epoch": -1, "model_state_dict": self.raw_model.state_dict(), "best_val_loss": None,
                     "config": self.config, "opt_updates": self.successful,
                     "sync": {"consumed": self.consumed, "skips": self.skips, "checkpoint": d.name, "why": why}}, ckpt / name)
        published = ckpt / "PUBLISHED"
        tmp = ckpt / f"PUBLISHED.tmp{os.getpid()}"
        tmp.write_text(json.dumps({"weights": name, "sha256": hashlib.sha256((ckpt / name).read_bytes()).hexdigest(),
                                   "successful": self.successful, "consumed": self.consumed, "checkpoint": d.name,
                                   "finished": _stamp()}) + "\n")
        os.replace(tmp, published)
        on_milestone = self.sync.get("on_milestone")
        if on_milestone:
            on_milestone(self, why)
        self._log(f"checkpoint {d.name} ({why}): successful {self.successful}, consumed {self.consumed}; written in "
                  f"{meta['seconds']['write']} s, read back in {meta['seconds']['read_back']} s; inference weights {name}; "
                  f"{sum(sizes.values()) / 1e6:.0f} MB")
        if self.is_distributed:
            dist.barrier()
