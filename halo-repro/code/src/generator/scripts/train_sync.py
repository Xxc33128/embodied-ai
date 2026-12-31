#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Synchronous training job of the second batch: W ranks, one process a card, one update at a time
(2026-12-03, HALO-VLA转向执行单 sections 3-5).

    torchrun --nnodes=2 --node_rank=R --nproc_per_node=8 scripts/train_sync.py --config CFG.yaml --run-dir RUN \
        --prep-dir PREP --max-updates 6000 --accum 20            (launch through ops/sync5k_torchrun.sh)
    python scripts/train_sync.py ... --accum 320                (one process taking every micro-batch of an update:
                                                                 the single-process reference of the joint update)
    SYNC5K_RANKS_PER_CARD=2 torchrun --nproc_per_node=16 ... --accum 20     several ranks a card (2026-12-08): world rank
                                                                 r takes device LOCAL_RANK % cards; before each step the
                                                                 gradients are averaged over its layer and over the card's
                                                                 layers through the host. 8 x 40, 16 x 20 and 32 x 10 are the
                                                                 same global batch on one node's cards

The pool, the normalizer and the episode split come from the preparation step (ops/sync5k_prep.py): every rank
checks that its dataset has the pool's keys in the registered order, that the normalizer it was given is the
one fitted on the training pool, that every frame file exists, and that all ranks started from the same
initial weights.

The learning rate is a plan in segments over the successful-update count (training/sync_trainer.py); the
default is the sheet's cosine from the config's learning rate to its 1% over the budget. ``--resume``
continues from the latest complete full checkpoint of the run directory, at the same layout or at another one with the
same global batch (8 ranks x 40 micro-batches and 16 x 20 are both 5120; training/sync_trainer.py resume);
``--stop-after N`` ends the attempt,
with a full checkpoint, once N updates are consumed (the dev readout at step 600, a pause that gives the cards
away); ``--extend-plan`` appends segments beyond the budget of an earlier attempt.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # the generator root this file lives in
sys.path.insert(0, str(Path(__file__).resolve().parent))             # scripts/train.py's helpers

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from configs.config import load_config  # noqa: E402
from data.dataset import MotionDataset, collate_fn  # noqa: E402
from data.sync_order import GlobalOrder, RankMicroBatches, StreamView, keys_sha  # noqa: E402
from data.transforms import MotionNormalizer, get_vlm_image_transform  # noqa: E402
from models.motion_generator import MotionGenerator  # noqa: E402
from training.sync_trainer import LrPlan, SyncTrainer, frozen_state, frozen_probe, tensors_sha, trainable_state  # noqa: E402

import train as single      # noqa: E402  scripts/train.py: setup_distributed, create_model_config, normalizer_sha, sha256_file

CODE_FILES = ("scripts/train_sync.py", "scripts/train.py", "data/sync_order.py", "data/mirror_augment.py", "data/dataset.py",
              "data/traj_extract.py", "data/transforms.py", "training/sync_trainer.py", "training/trainer.py",
              "training/flow_matching.py", "models/motion_generator.py", "models/motion_decoder.py",
              "models/vision_language_encoder.py")


def _npu():
    return getattr(torch, "npu", None)


def setup_distributed_shared_cards(per_card: int):
    """Distributed setup with several ranks a card (2026-12-08; SYNC5K_RANKS_PER_CARD=K): the groups the job needs, or
    None when this is not a torchrun job.

    Local rank l*devices + d works on card d, devices = the node's cards, in layer l (0 .. K-1); a layer is one rank
    a card, over every node. Two groups: the card's group (the K ranks on one card, gloo: its barriers and the handle
    of the card's shared buffer, through which the gradients themselves pass) and the cards' group (layer 0
    everywhere, one rank a device, HCCL — it takes no two ranks of a communicator on one device, EI0015). Before each
    step the gradients are averaged over the ranks of the card and then over the cards (SyncTrainer._average_layers):
    the update is the mean over every rank's micro-batches, as DDP gives with one rank a card. The default group is
    gloo over every rank; it carries the lockstep records and the barriers. With one rank a card the job still goes
    through scripts/train.py.
    """
    if "RANK" not in os.environ:
        return None
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank, local_world = int(os.environ["LOCAL_RANK"]), int(os.environ["LOCAL_WORLD_SIZE"])
    if local_world % per_card or world % local_world:
        raise SystemExit(f"SYNC5K_RANKS_PER_CARD={per_card} does not divide the node's {local_world} ranks")
    devices, nodes = local_world // per_card, world // local_world
    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=60))
    _npu().set_device(local_rank % devices)          # before the cards' group: HCCL binds the communicator to this device
    # the card's groups: every rank creates all of them, in the same order (new_group is collective)
    per_card_groups = [[n * local_world + l * devices + d for l in range(per_card)] for n in range(nodes) for d in range(devices)]
    card = [dist.new_group(ranks=r) for r in per_card_groups][(rank // local_world) * devices + local_rank % devices]
    cards = dist.new_group(ranks=[n * local_world + d for n in range(nodes) for d in range(devices)],
                           backend="hccl" if _npu().is_available() else "gloo")
    return {"card": card, "cards": cards, "layers": per_card, "device": local_rank % devices}


def set_seed(seed: int):
    """The same seed on every rank: the initial weights must agree before DDP is wrapped."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if _npu() is not None and _npu().is_available():
        _npu().manual_seed_all(seed)


def code_fingerprints() -> dict:
    """SHA-256 of the files of this job that decide the result, and of their concatenation."""
    root = Path(__file__).resolve().parent.parent
    out = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in CODE_FILES if (root / f).is_file()}
    h = hashlib.sha256()
    for k in sorted(out):
        h.update(k.encode())
        h.update(out[k].encode())
    out["ALL"] = h.hexdigest()
    return out


def latest_checkpoint(run_dir: Path):
    """The checkpoint directory ``train_ckpt/latest`` names, which must be complete."""
    ck = run_dir / "train_ckpt"
    p = ck / "latest"
    if not p.is_file():
        return None
    d = ck / p.read_text().strip()
    if not (d / "COMPLETE").is_file() or not (d / "meta.json").is_file():
        raise RuntimeError(f"{p} names {d.name}, which is not complete")
    return d


def attempt_number(run_dir: Path) -> int:
    """One more than the largest attempt number seen in the run directory."""
    n = 0
    ck = run_dir / "train_ckpt"
    if ck.is_dir():
        for p in ck.glob("*_a[0-9][0-9]"):
            n = max(n, int(p.name.rsplit("_a", 1)[1]))
    if (run_dir / "attempts").is_dir():
        for p in (run_dir / "attempts").glob("*.json"):
            m = re.match(r"(\d+)", p.name)
            if m:
                n = max(n, int(m.group(1)))
    return n + 1


def write_run_record(run_dir: Path, base: dict, trainer, status: str, why: str = ""):
    """The record ops/vla_eval.py reads next to the inference weights (normalizer_sha256, quat_sign_canon), with the
    provenance of the arm run records that applies here."""
    rec = dict(base)
    if trainer is not None:
        rec.update({
            "successful_updates": trainer.successful, "consumed_updates": trainer.consumed,
            "nonfinite_skipped_steps": trainer.skips, "lr_after": trainer.optimizer.param_groups[0]["lr"],
            "lr_steps": trainer.scheduler.steps,
            "final_trainable_sha256": tensors_sha(trainable_state(trainer.raw_model).items()),
        })
    rec.update({"status": status, "why": why, "written": time.strftime("%Y-%m-%dT%H:%M:%S")})
    ckpt = run_dir / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    pub = ckpt / "PUBLISHED"
    if pub.is_file():
        rec["published"] = json.loads(pub.read_text())
        rec["final_model_sha256"] = rec["published"]["sha256"]
    tmp = ckpt / f"run_record.json.tmp{os.getpid()}"
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, ckpt / "run_record.json")


def main():
    ap = argparse.ArgumentParser(description="Synchronous generator training")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--prep-dir", required=True, help="ops/sync5k_prep.py output: pool.json, normalizer.pt")
    ap.add_argument("--max-updates", type=int, required=True, help="Budget in consumed updates (the sheet's: at most 6000)")
    ap.add_argument("--accum", type=int, default=20, help="Micro-batches a rank an update")
    ap.add_argument("--batch-size", type=int, default=0, help="Samples a micro-batch (0 = the config's)")
    ap.add_argument("--plan", default=None,
                    help="Learning-rate plan as JSON segments; default: cosine from the config's learning rate to its "
                         "1%% over --max-updates")
    ap.add_argument("--extend-plan", default=None,
                    help="JSON segments appended to the plan of the resumed checkpoint (a budget beyond its end)")
    ap.add_argument("--tail-loss-weight", type=float, default=0.0, help="Loss weight of tail positions (the arms': 0)")
    ap.add_argument("--milestone-every", type=int, default=600, help="Full checkpoint each N successful updates")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="End the attempt with a full checkpoint once N updates are consumed")
    ap.add_argument("--time-limit", type=float, default=0,
                    help="End the attempt with a full checkpoint at the first update boundary past this many seconds")
    ap.add_argument("--resume", action="store_true", help="Continue from the latest complete checkpoint of the run directory")
    ap.add_argument("--diag-updates", default="", help="Updates whose clipped gradients and stepped weights are kept (comma list)")
    ap.add_argument("--record-keys", action="store_true", help="Write every update's sample keys into updates.jsonl")
    ap.add_argument("--own-records", action="store_true", help="Every rank writes its own per-update record")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    t_start = time.time()
    run_dir = Path(args.run_dir)
    per_card = int(os.environ.get("SYNC5K_RANKS_PER_CARD", "1"))     # ranks a card (1: the layouts of 2026-12-03)
    if per_card not in (1, 2, 3, 4):
        raise SystemExit(f"SYNC5K_RANKS_PER_CARD={per_card}: 1, 2, 3 or 4")
    groups = None
    if per_card > 1:
        groups = setup_distributed_shared_cards(per_card)
    is_distributed = single.setup_distributed() if per_card == 1 else groups is not None
    world = dist.get_world_size() if is_distributed else 1
    rank = dist.get_rank() if is_distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = rank == 0
    host = socket.gethostname().split(".")[0]

    config = load_config(args.config)
    batch = args.batch_size or config.data.batch_size
    seed = int(config.seed)
    set_seed(seed)
    on_npu = _npu() is not None and _npu().is_available()
    device_index = groups["device"] if groups else local_rank
    config.device = f"npu:{device_index}" if on_npu else f"cuda:{device_index}"

    prep = json.load(open(Path(args.prep_dir) / "pool.json"))
    normalizer_file = torch.load(Path(args.prep_dir) / "normalizer.pt", map_location="cpu", weights_only=False)
    episodes = sorted(int(e) for e in prep["episodes"])
    frames_dir = Path(config.data.data_dir) / "frames" / "observation.images.fpv_cam"
    missing = [e for e in episodes if not (frames_dir / f"episode_{e:06d}.pt").is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} training episodes have no frame file (first {missing[0]}): run the preparation step")

    # ---- the dataset: every rank opens the same training episodes with the frozen normalizer
    norm = MotionNormalizer()
    norm.load_state_dict({k: np.asarray(v, dtype=np.float32) for k, v in normalizer_file["state"].items()})
    norm.quat_sign_canon = bool(normalizer_file["quat_sign_canon"])
    ds = MotionDataset(data_dir=config.data.data_dir, image_size=tuple(config.data.image_size),
                       trajectory_length=config.data.trajectory_length,
                       transform=get_vlm_image_transform(config.data.image_size),
                       normalize_motion=config.data.normalize_motion, cache_frames=config.data.cache_frames,
                       cache_dir=config.data.cache_dir, streaming=False, max_episodes=0,
                       prev_chunk_frames=config.model.prev_chunk_frames, cold_start_augment=config.data.cold_start_augment,
                       fit_normalizer=False, quat_sign_canon=config.data.quat_sign_canon, frames_mmap=config.data.frames_mmap)
    ds.set_normalizer(norm)
    ep_set = set(episodes)
    indices = [i for i, s in enumerate(ds.samples) if s[0] in ep_set]
    keys = [tuple(int(v) for v in ds.samples[i]) for i in indices]
    pool_sha, nsha = keys_sha(keys), single.normalizer_sha(norm)
    if pool_sha != prep["keys_sha256"] or len(keys) != prep["n"]:
        raise RuntimeError(f"the pool of this dataset is not the prepared one: {len(keys)} keys here, {prep['n']} prepared "
                           f"(sha {pool_sha[:12]} vs {prep['keys_sha256'][:12]})")
    if nsha != normalizer_file["sha256"]:
        raise RuntimeError("the normalizer read back differs from the prepared one")
    if bool(getattr(norm, "quat_sign_canon", False)) != bool(config.data.quat_sign_canon):
        raise RuntimeError("the dataset normalizer's quaternion sign convention differs from data.quat_sign_canon")
    pool = Subset(ds, indices)
    order = GlobalOrder(len(keys), seed)
    view = StreamView(pool, order)

    # ---- the model, the same initial weights on every rank
    model_config = single.create_model_config(config)
    model = MotionGenerator(model_config)
    model.normalizer = norm
    initial_sha = tensors_sha(trainable_state(model).items())
    probe = frozen_probe(model)
    model = model.to(config.device)

    mine = {"rank": rank, "host": host, "device": config.device, "initial_trainable_sha256": initial_sha,
            "pool_keys_sha256": pool_sha, "normalizer_sha256": nsha, "frozen_probe": probe,
            "attempt": attempt_number(run_dir) if is_main else None}
    if is_distributed:
        gathered = [None] * world
        dist.all_gather_object(gathered, mine)
        gathered.sort(key=lambda r: r["rank"])
    else:
        gathered = [mine]
    for k in ("initial_trainable_sha256", "pool_keys_sha256", "normalizer_sha256", "frozen_probe"):
        if len({r[k] for r in gathered}) != 1:
            raise RuntimeError(f"the ranks disagree on {k}: {[r[k][:12] for r in gathered]}")
    attempt = gathered[0]["attempt"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "attempts").mkdir(exist_ok=True)
    code = code_fingerprints()
    backbone = {"name": model_config.vlm_backbone, "model_id": getattr(model.vlm_encoder, "model_id", None),
                "dtype": str(next((p.dtype for n, p in frozen_state(model) if p.dim() > 1), None))}
    frozen_sha = None
    attempt_file = None
    if is_main:
        frozen_sha = tensors_sha(frozen_state(model))          # the whole frozen backbone, once an attempt (rank 0)
        print(f"[attempt {attempt}] frozen backbone sha256 {frozen_sha}", flush=True)
        attempt_file = run_dir / "attempts" / f"{attempt:02d}_{time.strftime('%Y%m%d_%H%M%S')}_r0.json"
        attempt_file.write_text(json.dumps({
            "attempt": attempt, "world": world, "ranks_per_card": per_card, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "argv": sys.argv,
            "ranks": [{k: r[k] for k in ("rank", "host", "device")} for r in gathered],
            "config_sha256": single.sha256_file(args.config), "code": code, "frozen_sha256": frozen_sha,
            "backbone": backbone, "initial_trainable_sha256": initial_sha, "pool_keys_sha256": pool_sha,
            "normalizer_sha256": nsha}, indent=1))

    # ---- the plan and the cursor
    lr = float(config.training.learning_rate)
    cursor = {"successful": 0, "consumed": 0, "skips": 0}
    handover = None                      # set when this attempt's layout (ranks x micro-batches a rank) is not the checkpoint's
    if args.resume:
        d0 = latest_checkpoint(run_dir)
        if d0 is None:
            raise RuntimeError("--resume: the run directory has no complete checkpoint")
        meta0 = json.load(open(d0 / "meta.json"))
        plan = LrPlan(meta0["plan"] + (json.loads(args.extend_plan) if args.extend_plan else []))
        cursor = {k: meta0[k] for k in cursor}
        # rank 0 holds the full fingerprint (it alone hashes the whole frozen backbone); the other ranks check
        # nothing here and get the verdict from the collective that follows
        if is_main and meta0.get("frozen_sha256") not in (None, frozen_sha):
            raise RuntimeError("the frozen backbone of this attempt is not the one the earlier attempts ran on")
        if meta0["pool_keys_sha256"] != pool_sha or meta0["normalizer_sha256"] != nsha:
            raise RuntimeError("the data of this attempt is not the data the checkpoint was trained on")
        if (int(meta0["world_size"]), int(meta0["accum"])) != (world, args.accum):
            # the same global batch read as W*A micro-batches (training/sync_trainer.py resume): which rank takes a
            # micro-batch changes, the update does not
            handover = {"from": [int(meta0["world_size"]), int(meta0["accum"])], "to": [world, args.accum],
                        "checkpoint": d0.name, "at_update": int(meta0["consumed"])}
            if is_main:
                print(f"[attempt {attempt}] layout handover: the checkpoint was made at {handover['from'][0]} ranks x "
                      f"{handover['from'][1]} micro-batches, this attempt runs {world} x {args.accum}; global batch "
                      f"{world * args.accum * batch} unchanged, from update {handover['at_update']}", flush=True)
    else:
        plan = (LrPlan(json.loads(args.plan)) if args.plan else
                LrPlan([{"from": 1, "until": args.max_updates, "type": "cosine", "start": lr, "end": lr * 0.01}]))
    if args.max_updates > plan.last_update:
        raise SystemExit(f"--max-updates {args.max_updates} runs past the learning-rate plan (ends at update {plan.last_update}); "
                         f"extend the plan explicitly")
    if latest_checkpoint(run_dir) is not None and not args.resume:
        raise SystemExit("the run directory holds a checkpoint and --resume was not given: refusing to train update 0 again here")
    if cursor["consumed"] >= args.max_updates:
        raise SystemExit(f"the checkpoint is at update {cursor['consumed']}: the budget of {args.max_updates} is used up")

    milestones = set(range(args.milestone_every, args.max_updates + 1, args.milestone_every)) if args.milestone_every > 0 else set()
    milestones.add(args.max_updates)
    stop_update = args.max_updates
    if args.stop_after and args.stop_after > cursor["consumed"]:
        stop_update = min(stop_update, args.stop_after)
    if attempt_file is not None and args.resume:               # the attempt's record gets what the resume found
        rec = json.loads(attempt_file.read_text())
        rec.update({"resumed_from": d0.name, "layout_handover": handover})
        attempt_file.write_text(json.dumps(rec, indent=1))

    trainer_sync = {
        "run_dir": str(run_dir), "seed": seed, "batch_size": batch, "attempt": attempt, "milestones": milestones,
        "ranks_per_card": per_card,
        "share_dir": os.environ.get("SYNC5K_SHARE_DIR", "/tmp"),      # the cards' shared buffers when there is no memfd
        "diag_updates": [int(x) for x in args.diag_updates.split(",") if x.strip()], "record_keys": args.record_keys,
        "own_records": args.own_records, "log_every": args.log_every, "max_updates": args.max_updates,
        "pool_keys_sha256": pool_sha, "pool_positions": len(keys), "normalizer_sha256": nsha,
        "frozen_sha256": frozen_sha, "backbone": backbone, "hosts": [f"{r['host']} {r['device']}" for r in gathered],
        "config_sha256": single.sha256_file(args.config), "code_sha256": code["ALL"],
        "model_config": dataclasses.asdict(model_config) if dataclasses.is_dataclass(model_config) else str(model_config),
        **cursor,
    }
    if is_main:
        print(f"Using device: {config.device}; world {world}; attempt {attempt}; pool {len(keys)} positions over "
              f"{len(episodes)} episodes = {len(keys) / (world * args.accum * batch):.2f} updates an epoch; global batch "
              f"{world * args.accum * batch}; plan {plan.segments}; milestones {sorted(milestones)}; "
              f"cursor {cursor}; stop at update {stop_update}", flush=True)
        print(f"[run_record] initial trainable sha256: {initial_sha}\n[run_record] normalizer sha256:       {nsha}", flush=True)

    sampler = RankMicroBatches(order, rank, world, args.accum, batch, cursor["consumed"], stop_update)
    loader = DataLoader(view, batch_sampler=sampler, num_workers=0, pin_memory=False, collate_fn=collate_fn)
    training_config = {
        "num_epochs": 0, "accumulation_steps": args.accum, "learning_rate": lr, "vlm_lr": config.training.vlm_lr,
        "weight_decay": config.training.weight_decay, "betas": tuple(config.training.betas),
        "max_grad_norm": config.training.max_grad_norm, "checkpoint_dir": str(run_dir), "checkpoint_every": 0,
        "eval_every": 0, "max_updates": args.max_updates, "snapshot_updates": (),
        "inpaint_prev_chunk": config.model.inpaint_prev_chunk, "prev_chunk_frames": config.model.prev_chunk_frames,
        "tail_loss_weight": args.tail_loss_weight, "config_path": args.config, "eval_episode_idx": 0, "use_wandb": False,
        "wandb_project": "generator", "wandb_run_name": run_dir.name,
        "sync": {"world": world, "accum": args.accum, "batch_size": batch, "plan": plan.segments, "attempt": attempt,
                 "seed": seed, "pool_keys_sha256": pool_sha, "normalizer_sha256": nsha, "code_sha256": code["ALL"]},
    }
    base_record = {
        "arm": run_dir.name, "kind": "sync5k", "config_path": args.config, "config_sha256": single.sha256_file(args.config),
        "seed": seed, "world_size": world, "ranks_per_card": per_card, "accum": args.accum, "batch_size": batch,
        "global_batch": world * args.accum * batch,
        "max_updates": args.max_updates, "learning_rate": lr, "plan": plan.segments, "milestones": sorted(milestones),
        "tail_loss_weight": args.tail_loss_weight, "data_dir": config.data.data_dir, "train_episodes": episodes,
        "layout_handover": handover,
        "train_pool_samples": len(keys), "pool_keys_sha256": pool_sha, "prep_dir": args.prep_dir,
        "normalizer_sha256": nsha, "quat_sign_canon": bool(getattr(norm, "quat_sign_canon", False)),
        "initial_trainable_sha256": initial_sha,
        "mirror_augment": {"tag": order.tag, "rule": "R16's pairs on consecutive stream positions, one of two"},
        "frames_mmap": bool(config.data.frames_mmap), "code_sha256": code["ALL"], "backbone": backbone,
        "frozen_sha256": frozen_sha,
    }
    if is_main:
        write_run_record(run_dir, base_record, None, "started", f"attempt {attempt}")

    trainer = SyncTrainer(model, loader, training_config, config.device, plan=plan.segments, sync=trainer_sync,
                          layers=groups["layers"] if groups else 1, card_group=groups["card"] if groups else None,
                          cards_group=groups["cards"] if groups else None)
    trainer.sync["on_milestone"] = lambda tr, why: write_run_record(run_dir, base_record, tr, "checkpoint " + why, why)
    if args.time_limit > 0:
        trainer.sync["stop_hook"] = (lambda: "time-limit" if time.time() - t_start > args.time_limit else None)
    if args.resume:
        trainer.resume(d0)
    reason = trainer.train_sync(stop_update)
    if is_main:
        write_run_record(run_dir, base_record, trainer, "ended", reason)
        print(f"[run_record] attempt {attempt} ended ({reason}): successful {trainer.successful}, consumed {trainer.consumed}, "
              f"skipped {trainer.skips}; wall {time.time() - t_start:.0f} s", flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
