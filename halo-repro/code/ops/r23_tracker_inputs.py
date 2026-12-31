"""Round-trip the six registered R23 windows on CPU, optionally writing tracker CSVs."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


WEIGHT = "h3_m_t0_s42"
SEED = 11
STARTS = {15001: (0, 124), 16001: (0, 120), 16013: (0, 116)}
MANIFEST_SHA = "4fae8532bd9ec82c2aa59ef2dacdc524814d6fc3327fb7cedf7a5c5f5c0bbcda"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rotation_angles(q, reference):
    q = np.asarray(q, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    reference = reference / np.linalg.norm(reference, axis=1, keepdims=True)
    dot = np.abs(np.sum(q * reference, axis=1))
    return 2 * np.arccos(np.clip(dot, 0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/data/halo/halo-repo"))
    parser.add_argument("--archive", type=Path, default=Path("/data/halo/diag/r22"))
    parser.add_argument("--csv-dir", type=Path, help="write the verified 12 CSVs to a new directory")
    args = parser.parse_args()
    sys.path[:0] = [str(args.repo / subdir) for subdir in
                    ("generator", "system/halo_system/lib", "tracker/data/scripts")]
    from data.quaternion import quat_multiply, quat_rotate_vector, yaw_of, yaw_quat
    from inference import motion_plan_to_qpos
    import datagen_to_csv as convert

    manifest = json.loads((args.archive / "manifest.json").read_text())
    stored_sha = manifest.pop("sha256")
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == stored_sha == MANIFEST_SHA
    sources = {s["episode_id"]: s for s in manifest["sources"]}
    assert set(sources) == set(STARTS)
    sofa_xy, sofa_yaw = convert.sofa_pose()
    rows, files = [], {}
    for ep, starts in STARTS.items():
        src = sources[ep]
        dataset = Path(src["dataset_dir"])
        parquet = Path(src["parquet"])
        assert digest(parquet) == src["parquet_sha256"]
        times = pq.read_table(parquet, columns=["timestamp"]).column(0).to_numpy()
        fps = json.loads((dataset / "meta/info.json").read_text())["fps"]
        assert fps == 30 and np.allclose(np.diff(times), 1 / fps, rtol=0, atol=1e-6)
        [(tag, absolute, spec, _)] = list(convert.read_parquet(dataset))
        assert int(tag.split("ep")[-1]) == ep and len(absolute) == len(times) == src["L"]
        chair_xy, chair_yaw, asset = convert._chair(spec)
        canonical, _ = convert.to_sofa_frame(absolute, chair_xy, chair_yaw, sofa_xy, sofa_yaw)
        for start in starts:
            path = args.archive / "eval" / WEIGHT / str(ep) / f"natural__{WEIGHT}__{SEED}__s{start}.pt"
            rec = torch.load(path, map_location="cpu", weights_only=False)
            assert (rec["weight"], rec["seed"], rec["episode_idx"], rec["frame_idx"]) == (WEIGHT, SEED, ep, start)
            n = rec["real"]
            assert n == min(manifest["T"], len(times) - start)
            assert n == next(w["real"] for w in src["windows"] if w["start"] == start)
            p = manifest["P"]
            gt = rec["gt"].numpy()
            anchor = absolute[start]
            yaw = yaw_quat(yaw_of(anchor[3:7]))
            for arm in ("gt", "pred"):
                data = rec[arm].numpy()
                assert data.shape == (manifest["T"], 36) and np.isfinite(data[:n]).all()
                joints, pos, quat = np.split(data[:n], (29, 32), axis=1)
                norms = np.linalg.norm(quat, axis=1)
                assert norms.min() > 1e-6
                prefix_error = float(np.max(np.abs(data[:p] - gt[:p])))
                assert prefix_error < 1e-5
                world = np.column_stack((anchor[:3] + quat_rotate_vector(yaw, pos),
                                         quat_multiply(yaw, quat), joints))
                sofa, _ = convert.to_sofa_frame(world, chair_xy, chair_yaw, sofa_xy, sofa_yaw)
                csv = motion_plan_to_qpos(sofa[:, 7:], sofa[:, :3], sofa[:, 3:7])
                buffer = io.StringIO()
                np.savetxt(buffer, csv, fmt="%.10f", delimiter=",")
                buffer.seek(0)
                back = np.loadtxt(buffer, delimiter=",")
                assert np.allclose(back, convert.to_csv_rows(sofa, hold_frames=0), atol=1e-7, rtol=0)
                name = f"labsofa_ep{ep}_s{start}_{arm}.csv"
                files[name] = buffer.getvalue().encode()
                steps = rotation_angles(quat[1:], quat[:-1])
                worst = p + int(steps[p - 1:].argmax())
                row = dict(episode=ep, start=start, real=n, fps=fps, arm=arm, target_asset=asset,
                           tensor_sha256=digest(path), csv=name, csv_sha256=hashlib.sha256(files[name]).hexdigest(),
                           prefix_max_abs=prefix_error, raw_quat_norm_range=[float(norms.min()), float(norms.max())],
                           quat_norm_min_frame=int(norms.argmin()), rot_seam_deg=float(np.degrees(steps[p - 1])),
                           rot_tail_peak_deg=float(np.degrees(steps[worst - 1])), rot_tail_peak_frame=worst,
                           joint_seam_max_rad=float(np.abs(joints[p] - joints[p - 1]).max()),
                           pelvis_seam_m=float(np.linalg.norm(pos[p] - pos[p - 1])))
                if arm == "gt":
                    reference = canonical[start:start + n]
                    row["gt_max_pos_m"] = float(np.linalg.norm(back[:, :3] - reference[:, :3], axis=1).max())
                    row["gt_max_joint_rad"] = float(np.abs(back[:, 7:] - reference[:, 7:]).max())
                    row["gt_max_rot_rad"] = float(rotation_angles(back[:, [6, 3, 4, 5]], reference[:, 3:7]).max())
                    assert row["gt_max_pos_m"] < 1e-5 and row["gt_max_joint_rad"] < 1e-5
                    assert row["gt_max_rot_rad"] < 1e-4
                rows.append(row)
    if args.csv_dir:
        args.csv_dir.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            (args.csv_dir / name).write_bytes(content)
    print(json.dumps(dict(manifest_sha256=MANIFEST_SHA, weight=WEIGHT, seed=SEED, rows=rows),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
