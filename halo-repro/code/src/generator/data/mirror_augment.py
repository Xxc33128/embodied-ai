#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""On-the-fly sagittal mirroring of motion-tracking samples.

The reflection is the one R16 applied when it built its frozen mirrored views (``r16_mirror_cpu.py``,
``reflect_window``): the joints change places left <-> right with a sign per joint, the lateral pelvis
displacement (column 30) changes sign, and the pelvis quaternion (w, x, y, z) is multiplied by
(1, -1, 1, -1). The image is flipped horizontally. R16 rendered its mirrored view from the camera
mirrored about the sagittal plane (1 mm off it) and flipped the frame; on its cache a horizontal flip
of the stored frame is within 1.6/255 of that render on average, and the reflected targets are bitwise
equal to its ``trajectory_mirrored`` (``ops/vla_mirror_test.py``).

Which positions are mirrored follows R16's rule: of every two consecutive positions of the sample
order, the one picked by the lowest bit of SHA256("<tag>/<seed>/<i>"), so one in two, decided by the
position index alone and never by a direction label.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict

import torch
from torch.utils.data import Dataset

# The robot's joints in the dataset's column order, the joint each one swaps with, and the sign of the
# swap. Derived from the G1 model's joint axes as R16 did it and checked against its cache; a dataset
# whose joint order differs is refused.
JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
PEER = torch.tensor([JOINT_NAMES.index(n.replace("left_", "right_", 1) if n.startswith("left_")
                                     else n.replace("right_", "left_", 1) if n.startswith("right_") else n)
                     for n in JOINT_NAMES])
SIGN = torch.tensor([1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1],
                    dtype=torch.float32)
QUAT_SIGNS = torch.tensor([1.0, -1.0, 1.0, -1.0])   # wxyz under the reflection S R S, S = diag(1, -1, 1)


def mirror_flags(n: int, seed: int, tag: str = "halo-vla-mirror") -> list:
    """One flag per position of the sample order: 1 where the mirrored view is used (R16's rule)."""
    flags = [0] * n
    for i in range(n // 2):
        flags[2 * i + mirror_flag(tag, seed, i)] = 1
    return flags


def reflect_trajectory(traj: torch.Tensor) -> torch.Tensor:
    """The mirror image of one window ``[T, 36]`` in physical units (a new tensor)."""
    out = traj.clone()
    out[:, PEER] = traj[:, :29] * SIGN
    out[:, 30] = -traj[:, 30]
    out[:, 32:36] = traj[:, 32:36] * QUAT_SIGNS
    return out


def mirror_flag(tag: str, seed: int, i: int) -> int:
    """R16's rule for the pair of positions (2i, 2i+1): the index offset, 0 or 1, that is seen mirrored."""
    return hashlib.sha256(f"{tag}/{seed}/{i}".encode("ascii")).digest()[0] & 1


def mirrored_view(ds, normalizer, key, sample) -> Dict[str, Any]:
    """The mirrored view of the sample ``sample`` of the window ``key = (episode_idx, start_frame, cold_k)``
    of dataset ``ds``: the reflected physical window through the dataset's normalizer (the path R16's replay
    took for its cached views), and the sample's frame flipped horizontally."""
    ep_idx, start_frame, cold_k = key
    # the dataset empties its parquet cache after fitting the normalizer and does not refill it; read once here
    parquet = ds._parquet_cache.get(ep_idx)
    if parquet is None:
        parquet = ds._read_parquet(ds.local_dir / "data" / f"episode_{ep_idx:06d}.parquet")
        ds._parquet_cache[ep_idx] = parquet
    traj = reflect_trajectory(ds._extract_sample_trajectory(parquet, start_frame, cold_k))
    if ds.normalize_motion and normalizer is not None:
        traj = normalizer.normalize(traj)
    out = dict(sample)
    out["trajectory"] = traj
    out["rgb"] = sample["rgb"].flip(-1)
    return out


class MirrorAugment(Dataset):
    """Index i -> the i-th position of a ``Subset`` of ``MotionDataset``, mirrored where ``flags[i]`` is 1.

    The mirrored target is the reflected physical window through the dataset's own normalizer, which is
    the path R16's replay took for its cached views; the image is the sample's frame flipped.
    """

    def __init__(self, base, flags: list):
        self.base = base
        self.ds = base.dataset
        self.indices = base.indices
        self.dataset = self.ds              # what the run record reads back as ``train_loader.dataset.dataset``
        self.flags = list(flags)
        if len(self.flags) != len(self.base):
            raise ValueError(f"{len(self.flags)} flags for {len(self.base)} positions")
        self.normalizer = self.ds.get_normalizer()
        names = list(self.ds.info["features"]["action"]["names"])
        if names != JOINT_NAMES:
            raise ValueError("the dataset's joint order is not the G1 order this mirroring was derived for")
        self.mirrored = 0

    def __len__(self) -> int:
        return len(self.base)

    def key(self, i: int):
        return tuple(int(v) for v in self.ds.samples[self.indices[i]])

    def __getitem__(self, i: int) -> Dict[str, Any]:
        sample = self.base[i]
        if not self.flags[i]:
            return sample
        self.mirrored += 1
        return mirrored_view(self.ds, self.normalizer, self.key(i), sample)
