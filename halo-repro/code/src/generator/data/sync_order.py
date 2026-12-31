#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Global sample order of the synchronous training job (2026-12-03, HALO-VLA转向执行单 section 3).

The pool is the training positions of a dataset in its own order (every window of every training episode in
episode order, then the episode's cold-start windows). The stream is endless: epoch e is one permutation of the
pool drawn from torch.Generator seeded with (seed, e), and the epochs follow one another, so a micro-batch may
straddle two epochs and nothing is dropped or repeated at the boundary.

Micro-batch m (counted globally) holds the stream positions [m*B, (m+1)*B). Update u (0-based count of the
updates consumed) is made of the W*A micro-batches u*W*A ... (u+1)*W*A - 1, W ranks with A micro-batches each;
rank r takes its A micro-batches u*W*A + r*A + a, a < A. The order therefore depends on the stream position
alone: it is the same for every way of laying the update out on ranks, and it replays after a restart from the
consumed-update count. The trainer seeds the noise, the timesteps and the dropout masks of micro-batch m with
(seed, m) for the same reason.

Mirroring follows R16's rule on pairs of consecutive stream positions (2i, 2i+1): the one picked by the lowest
bit of SHA256("<tag>/<seed>/<i>") is seen mirrored, so one position in two (data/mirror_augment.py).
"""

from __future__ import annotations

import hashlib
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from .mirror_augment import JOINT_NAMES, mirror_flag, mirrored_view

MIRROR_TAG = "halo-vla-mirror"


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed of epoch ``epoch``'s permutation."""
    return (seed * 1_000_003 + epoch) % (2 ** 63 - 1)


def micro_seed(seed: int, micro: int) -> int:
    """Seed of the noise, timesteps and dropout masks of global micro-batch ``micro``."""
    return (seed * 1_000_003 + micro * 7919 + 1) % (2 ** 31 - 1)


class GlobalOrder:
    """The endless stream of pool positions and its mirror flags."""

    def __init__(self, n: int, seed: int, tag: str = MIRROR_TAG):
        if n <= 0:
            raise ValueError(f"the pool is empty (n={n})")
        self.n, self.seed, self.tag = int(n), int(seed), tag
        self._epoch, self._perm = None, None

    def permutation(self, epoch: int) -> torch.Tensor:
        """Epoch ``epoch``'s permutation of the pool (kept for the epoch in progress)."""
        if epoch != self._epoch:
            g = torch.Generator().manual_seed(epoch_seed(self.seed, epoch))
            self._perm, self._epoch = torch.randperm(self.n, generator=g), epoch
        return self._perm

    def position(self, p: int) -> int:
        """Pool position of stream position ``p``."""
        epoch, offset = divmod(p, self.n)
        return int(self.permutation(epoch)[offset])

    def mirror(self, p: int) -> bool:
        """Whether stream position ``p`` is seen mirrored."""
        return (p & 1) == mirror_flag(self.tag, self.seed, p >> 1)

    def describe(self, p: int) -> Dict[str, int]:
        return {"position": self.position(p), "mirror": int(self.mirror(p)), "epoch": p // self.n}


class StreamView(Dataset):
    """Index = stream position: the pool position the order puts there, mirrored where the rule says so.

    ``base`` is a ``Subset`` of ``MotionDataset`` over the training episodes. The mirrored target is the
    reflected physical window through the dataset's normalizer (the path of R16's cached views), and the
    image is the sample's frame flipped horizontally (data/mirror_augment.py).
    """

    def __init__(self, base, order: GlobalOrder):
        self.base, self.order = base, order
        self.ds = base.dataset
        self.indices = base.indices
        self.dataset = self.ds                    # what a run record reads back as ``train_loader.dataset.dataset``
        self.normalizer = self.ds.get_normalizer()
        names = list(self.ds.info["features"]["action"]["names"])
        if names != JOINT_NAMES:
            raise ValueError("the dataset's joint order is not the G1 order this mirroring was derived for")
        if self.ds.normalize_motion and self.normalizer is None:
            raise ValueError("normalize_motion is on but the dataset has no normalizer")
        if order.n != len(base):
            raise ValueError(f"the order is over {order.n} positions, the pool has {len(base)}")

    def __len__(self) -> int:
        return 1 << 62                                 # the stream does not end

    def key(self, p: int):
        """(episode_idx, start_frame, cold_k) of stream position ``p``."""
        return tuple(int(v) for v in self.ds.samples[self.indices[self.order.position(p)]])

    def __getitem__(self, p: int) -> Dict:
        sample = self.base[self.order.position(p)]
        if self.order.mirror(p):
            sample = mirrored_view(self.ds, self.normalizer, self.key(p), sample)
        return sample


class RankMicroBatches:
    """Batch sampler: the micro-batches of one rank for the updates ``first`` .. ``stop`` - 1.

    ``micro(u, a)`` is the global number of the rank's micro-batch ``a`` of update ``u``; the batch is the
    list of the stream positions of that micro-batch. A rank with ``world`` = 1 and ``accum`` = W*A takes
    every micro-batch of every update itself: the single-process reference of the joint update.
    """

    def __init__(self, order: GlobalOrder, rank: int, world: int, accum: int, batch_size: int,
                 first_update: int, stop_update: int):
        if not 0 <= rank < world or accum < 1 or batch_size < 1 or first_update > stop_update:
            raise ValueError((rank, world, accum, batch_size, first_update, stop_update))
        self.order, self.rank, self.world, self.accum, self.batch_size = order, rank, world, int(accum), int(batch_size)
        self.first, self.stop = int(first_update), int(stop_update)
        self.yielded: List[List[int]] = []          # micro-batch numbers, in the order they were yielded

    def micro(self, u: int, a: int) -> int:
        return u * self.world * self.accum + self.rank * self.accum + a

    def __iter__(self):
        for u in range(self.first, self.stop):
            for a in range(self.accum):
                m = self.micro(u, a)
                self.yielded.append(m)
                yield list(range(m * self.batch_size, (m + 1) * self.batch_size))

    def __len__(self) -> int:
        return (self.stop - self.first) * self.accum


def keys_sha(keys) -> str:
    """SHA-256 over ordered (episode_id, start_frame, cold_k) keys, one 'ep/start/cold' per line
    (the convention of the arm run records)."""
    return hashlib.sha256("\n".join(f"{e}/{s}/{c}" for e, s, c in keys).encode()).hexdigest()
