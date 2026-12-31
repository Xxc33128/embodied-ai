#!/usr/bin/env python3
"""Pairing test (2026-12-09): the ten demo windows as tracker inputs, on CPU — prediction and truth, in the sofa frame.

    docker exec -i halo-npu /data/halo/envs/gen-venv/bin/python /data/halo/ops/pair3_inputs.py --out OUT_DIR

For every window of the playback demo's selection (ops/vla_playback_select.py: the new weights vla_d5000_s42,
sampling seed 11) and for both arms — pred: the archived prediction, gt: the clip's own frames — the 36-row window
is put back into the room (the inverse of the dataset's representation; exact on the truth), lifted to z = 0 at the
floor, and moved by the one rigid planar transform that puts the episode's chair onto the lab sofa
(tracker/data/scripts/datagen_to_csv.py: the sofa's mesh is the datagen arm_chair mesh, and the tracker's own
training clips were bound the same way). Nothing is filtered or repaired: the prediction goes in as archived.

Writes OUT_DIR/csv/labsofa_w<window>_ep<episode>_s<start>_<arm>.csv (xyz, quat xyzw, 29 joints at 30 fps, cut to
the window's real frames, no hold frames) for tracker/data/scripts/extract_sequences.py, and OUT_DIR/cpu_inputs.json
(one row a CSV: hashes, round-trip errors of the truth, the transform, the reference's own steps and jumps).
"""
import argparse
import glob
import hashlib
import io
import json
import os
import sys

import numpy as np
import torch

REPO = "/data/halo/halo-repo"
FARM = "/data/halo/diag/vla2/farm5k"
EVAL_ROOT = "/data/halo/diag/vla2/sync5k/eval_v10"
SELECTION = "/data/halo/diag/vla2/sync5k/playback/selection.json"
NEW = "vla_d5000_s42"
P = 15                                    # the given context, frames


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rotation_angles(q, reference):
    q = np.asarray(q, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    reference = reference / np.linalg.norm(reference, axis=1, keepdims=True)
    return 2 * np.arccos(np.clip(np.abs(np.sum(q * reference, axis=1)), 0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    sys.path[:0] = [a.repo + "/generator", a.repo + "/tracker/data/scripts"]
    from data.quaternion import quat_multiply, quat_rotate_vector, yaw_of, yaw_quat
    import datagen_to_csv as convert

    sofa_xy, sofa_yaw = convert.sofa_pose()
    # the sofa faces (cos, sin) of (yaw - pi/2): the yaw a robot seated on it has (the chairs' seat_yaw is the same)
    face = np.array([np.cos(sofa_yaw - np.pi / 2), np.sin(sofa_yaw - np.pi / 2)])
    side = np.array([-face[1], face[0]])
    sel = json.load(open(SELECTION))
    order, by = [], {}
    for s in sel:                                           # the selection's order, new weights first for every window
        key = (s["room"], s["ep"], s["st"])
        if key not in by:
            order.append(key)
            by[key] = {}
        by[key][s["weight"]] = s
    assert all(NEW in w for w in by.values()) and len(order) == 10
    out = a.out
    os.makedirs(out + "/csv", exist_ok=True)                # an empty one left by an earlier try is fine, CSVs are not
    assert not glob.glob(f"{out}/csv/*.csv"), "CSVs exist in the output directory already"
    rows, windows = [], []
    for k, key in enumerate(order, 1):
        room, ep, st = key
        it = by[key][NEW]
        real = int(it["real"])
        hits = glob.glob(f"{FARM}/{room}/r0/s*/{room}/episodes/episode_{ep}")
        assert len(hits) == 1, (key, hits)
        spec = json.load(open(f"{hits[0]}/meta.json"))["episode_spec"]
        floor_z = float(spec["floor_z"])
        chair_xy, chair_yaw, asset = convert._chair(spec)
        absolute = np.load(f"{hits[0]}/traj.npz")["qpos"].astype(np.float64)      # placed: xyz, wxyz, 29 joints
        assert absolute.shape[1] == 36 and len(absolute) == it["L"] and st + real <= len(absolute)
        absolute[:, 2] -= floor_z                                                   # the tracker's floor is z = 0
        anchor = absolute[st]
        yaw = yaw_quat(yaw_of(anchor[3:7]))
        pf = f"{EVAL_ROOT}/{NEW}/{ep}/natural__{NEW}__{it['seed']}__s{st}.pt"
        rec = torch.load(pf, map_location="cpu", weights_only=True)
        assert int(rec["frame_idx"]) == st and int(rec["episode_idx"]) == ep and int(rec["real"]) == real
        assert tuple(rec["pred"].shape) == (150, 36)
        gt = rec["gt"].numpy()
        window = {"window": k, "room": room, "episode": ep, "start": st, "real": real, "class": it["cls"], "L": int(it["L"]),
                  "floor_z": floor_z, "chair": {"xy": chair_xy.round(6).tolist(), "yaw": round(float(chair_yaw), 6), "asset": asset},
                  "prediction_file": pf, "prediction_sha256": sha256(pf), "traj_sha256": sha256(f"{hits[0]}/traj.npz"),
                  "read": it["read"], "gt_fwd": it["gt_fwd"], "gt_lat": it["gt_lat"]}
        canonical, dyaw = convert.to_sofa_frame(absolute[st:st + real], chair_xy, chair_yaw, sofa_xy, sofa_yaw)
        window["dyaw_rad"] = round(float(dyaw), 6)
        for arm in ("pred", "gt"):
            data = rec[arm].numpy()[:real].astype(np.float64)
            assert data.shape == (real, 36) and np.isfinite(data).all()
            joints, pos, quat = np.split(data, (29, 32), axis=1)
            norms = np.linalg.norm(quat, axis=1)
            assert norms.min() > 1e-6
            # the first P rows are the given context; a quaternion and its negative are the same rotation
            qa = quat[:P] * np.where(np.sum(quat[:P] * gt[:P, 32:36], axis=1, keepdims=True) < 0, -1.0, 1.0)
            prefix_error = float(max(np.abs(data[:P, :32] - gt[:P, :32]).max(), np.abs(qa - gt[:P, 32:36]).max()))
            assert prefix_error < 1e-5, (key, arm, prefix_error)
            # anchor already has the floor removed, and the window's z is relative to it: no height change here
            world = np.column_stack((anchor[:3] + quat_rotate_vector(yaw, pos), quat_multiply(yaw, quat), joints))
            sofa, _ = convert.to_sofa_frame(world, chair_xy, chair_yaw, sofa_xy, sofa_yaw)
            csv = convert.to_csv_rows(sofa, hold_frames=0)
            buffer = io.StringIO()
            np.savetxt(buffer, csv, fmt="%.10f", delimiter=",")
            back = np.loadtxt(io.StringIO(buffer.getvalue()), delimiter=",")
            name = f"labsofa_w{k:02d}_ep{ep}_s{st}_{arm}.csv"
            open(f"{out}/csv/{name}", "w").write(buffer.getvalue())
            rot = rotation_angles(quat[1:], quat[:-1])        # rot[i]: frames i -> i + 1
            gen = slice(P - 1, None)                          # the generated part's own steps: 14 -> 15 on to the last frame
            dj, dp = np.diff(joints[gen], axis=0), np.diff(pos[gen], axis=0)
            rel = sofa[:, :2] - sofa_xy
            row = dict(window=k, room=room, episode=ep, start=st, real=real, fps=30, arm=arm, cls=it["cls"],
                       csv=name, csv_sha256=hashlib.sha256(open(f"{out}/csv/{name}", "rb").read()).hexdigest(),
                       csv_float_roundtrip_max=float(np.abs(back - csv).max()), dyaw_rad=round(float(dyaw), 6),
                       prefix_max_abs=prefix_error,
                       raw_quat_norm_range=[float(norms.min()), float(norms.max())], quat_norm_min_frame=int(norms.argmin()),
                       rot_seam_deg=float(np.degrees(rot[P - 1])), rot_gen_max_deg=float(np.degrees(rot[gen].max())),
                       rot_gen_max_at=int(P + rot[gen].argmax()),
                       joint_seam_max_rad=float(np.abs(dj[0]).max()),
                       joint_gen_max_step_rad=float(np.abs(dj).max()),
                       pelvis_seam_m=float(np.linalg.norm(dp[0])),
                       pelvis_gen_max_step_m=float(np.linalg.norm(dp, axis=1).max()),
                       pelvis_gen_mean_speed_m_s=float(np.linalg.norm(dp, axis=1).mean() * 30),
                       pelvis_height_m=[float(sofa[0, 2]), float(sofa[P - 1:, 2].min()), float(sofa[P - 1:, 2].max()), float(sofa[-1, 2])],
                       start_rel_sofa_m=[float(rel[0] @ face), float(rel[0] @ side)], end_rel_sofa_m=[float(rel[-1] @ face), float(rel[-1] @ side)])
            if arm == "gt":
                ref = convert.to_csv_rows(canonical, hold_frames=0)
                row.update(gt_max_pos_m=float(np.linalg.norm(back[:, :3] - ref[:, :3], axis=1).max()),
                           gt_max_joint_rad=float(np.abs(back[:, 7:] - ref[:, 7:]).max()),
                           gt_max_rot_rad=float(rotation_angles(back[:, [6, 3, 4, 5]], ref[:, [6, 3, 4, 5]]).max()))   # CSV rows are xyzw
                assert row["gt_max_pos_m"] < 1e-5 and row["gt_max_joint_rad"] < 1e-5 and row["gt_max_rot_rad"] < 1e-4, row
            rows.append(row)
            window[arm] = {k2: v for k2, v in row.items() if k2 not in ("csv", "csv_sha256", "episode", "start", "real", "arm", "room")}
        windows.append(window)
    json.dump({"what": "pairing test inputs: the ten demo windows, prediction and truth, in the lab-sofa frame (2026-12-09)",
               "weight": NEW, "seed": int(sel[0]["seed"]), "selection": SELECTION, "selection_sha256": sha256(SELECTION),
               "sofa": {"xy": sofa_xy.round(6).tolist(), "yaw": round(float(sofa_yaw), 6), "urdf": str(convert.SOFA_URDF)},
               "datagen_to_csv_sha256": sha256(a.repo + "/tracker/data/scripts/datagen_to_csv.py"),
               "script_sha256": sha256(os.path.abspath(__file__)), "rows": rows, "windows": windows},
              open(f"{out}/cpu_inputs.json", "w"), indent=1, allow_nan=False)
    print(f"wrote {len(rows)} CSVs and cpu_inputs.json to {out}; sofa xy={sofa_xy.round(4).tolist()} yaw={sofa_yaw:.4f}")
    for w in windows:
        p, g = w["pred"], w["gt"]
        print(f"w{w['window']:02d} {w['class']:8s} ep{w['episode']} s{w['start']:<3d} real {w['real']:3d} dyaw {w['dyaw_rad']:+.3f} | "
              f"start rel sofa fwd {p['start_rel_sofa_m'][0]:+.2f} lat {p['start_rel_sofa_m'][1]:+.2f} | "
              f"pred: rot seam {p['rot_seam_deg']:.1f} deg, gen max rot {p['rot_gen_max_deg']:.1f} deg @f{p['rot_gen_max_at']}, "
              f"pelvis step max {p['pelvis_gen_max_step_m']:.3f} m, speed mean {p['pelvis_gen_mean_speed_m_s']:.2f} m/s, "
              f"joint step max {p['joint_gen_max_step_rad']:.2f} rad, pelvis z {p['pelvis_height_m'][1]:.2f}-{p['pelvis_height_m'][2]:.2f} | "
              f"gt: pos {g['gt_max_pos_m']:.1e} rot {g['gt_max_rot_rad']:.1e}")


if __name__ == "__main__":
    main()
