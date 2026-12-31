"""R23 step A verification: every NPZ against its CSV, independently interpolated (CPU, numpy only).

  python ops/r23_verify_npz.py NPZ_DIR CSV_DIR CPU_INPUTS.json OUT_JSON

The converter (tracker/data/scripts/extract_sequences.py, Isaac Lab 2.3.2 ``quat_slerp``) resamples
the CSV on the grid ``duration = (n - 1) / 30``, ``t_k = k / 50`` for ``0 <= t_k < duration``. The
expected values here are a float64 re-computation with plain formulas: positions and joints linearly
interpolated between the two neighbouring CSV rows, the root quaternion by shortest-arc spherical
interpolation of the unit-normalised CSV quaternions. Angles come from the relative quaternion
(``2 atan2(|vec|, w)``), which stays accurate for tiny rotations where ``2 acos(dot)`` does not.

Checked per file (tolerances of the R23 order): frame count; every array finite; root translation and
joint error <= 1e-4 (m, rad); root quaternion short-arc angle error <= 1e-3 rad; joints mapped by name
into the Isaac order; the pelvis body of the forward kinematics agrees with the logged root pose.

Reported separately, not folded into the pass flag: where the quaternion error sits. The converter
returns the first of two "nearly identical" quaternions un-interpolated (``|dot|`` within 4 float32
eps of 1); such a frame carries an error of ``tau x pair angle``. At output frames that fall exactly
on a CSV frame the float32 blend can be 0.99999 with the lower index, and the early return then yields
the previous CSV frame's quaternion (the whole pair angle). Also reported: the reference motion's own
largest rotation step and angular velocity at 50 Hz, mapped back to source CSV frames.
"""
import json
import sys
from pathlib import Path

import numpy as np

TOL_POS, TOL_JOINT, TOL_QUAT = 1e-4, 1e-4, 1e-3
SMALL_PAIR = 1.95e-3          # rad; pairs below this are "nearly identical" for the converter
CSV_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


def unit(q):
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def rel_angle(a, b):
    """Row-wise angle of conj(a) * b between unit quaternions (wxyz), stable for tiny angles."""
    w = np.sum(a * b, axis=1)
    av, bv = a[:, 1:], b[:, 1:]
    vec = a[:, :1] * bv - b[:, :1] * av - np.cross(av, bv)
    return 2.0 * np.arctan2(np.linalg.norm(vec, axis=1), np.abs(w))


def slerp(q0, q1, t):
    """Shortest-arc interpolation of unit quaternions, row-wise."""
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where((dot < 0)[:, None], -q1, q1)
    theta = np.arccos(np.clip(np.abs(dot), -1.0, 1.0))
    sin_theta = np.sin(theta)
    t = t[:, None]
    out = (1.0 - t) * q0 + t * q1                                   # exact when theta -> 0, otherwise replaced below
    far = (sin_theta > 1e-9)[:, None]
    out = np.where(far, (np.sin((1.0 - t) * theta[:, None]) * q0 + np.sin(t * theta[:, None]) * q1) / sin_theta[:, None], out)
    return unit(out)


def verify(npz_path, csv_path):
    z = np.load(npz_path, allow_pickle=False)
    csv = np.loadtxt(csv_path, delimiter=",")
    n = csv.shape[0]
    fps_out = int(z["fps"])
    n_out = int(z["root_pos"].shape[0])
    duration = (n - 1) / 30.0
    times = np.arange(n_out, dtype=np.float64) / fps_out
    exact = duration * fps_out
    n_rule = int(round(exact)) if abs(exact - round(exact)) < 1e-9 else int(np.ceil(exact))
    finite = {name: bool(np.isfinite(z[name]).all()) for name in z.files if z[name].dtype.kind == "f"}
    s = times * 30.0
    s = np.where(np.abs(s - np.round(s)) < 1e-9, np.round(s), s)     # frames exactly on a CSV frame
    i0 = np.minimum(np.floor(s).astype(int), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    tau = s - i0
    exp_pos = (1 - tau[:, None]) * csv[i0, :3] + tau[:, None] * csv[i1, :3]
    exp_joint = (1 - tau[:, None]) * csv[i0, 7:] + tau[:, None] * csv[i1, 7:]
    q = unit(csv[:, [6, 3, 4, 5]].astype(np.float64))                # xyzw -> wxyz
    exp_quat = slerp(q[i0], q[i1], tau)
    root_pos, root_quat = z["root_pos"], unit(z["root_quat"].astype(np.float64))
    joint_names = [str(x) for x in z["joint_names"]]
    idx = [joint_names.index(name) for name in CSV_JOINTS]           # CSV order -> Isaac order, by name
    joint = z["joint_pos"][:, idx]
    pos_err = np.linalg.norm(root_pos - exp_pos, axis=1)
    joint_err = np.abs(joint - exp_joint).max(axis=1)
    quat_err = rel_angle(root_quat, exp_quat)
    pair = rel_angle(q[i0], q[i1])
    to_first = rel_angle(root_quat, q[i0])
    small = pair < SMALL_PAIR
    body_names = [str(x) for x in z["body_names"]]
    pelvis_gap = np.linalg.norm(z["body_pos_w"][:, body_names.index("pelvis")] - root_pos, axis=1)
    steps_deg = np.degrees(rel_angle(root_quat[1:], root_quat[:-1]))
    worst = int(steps_deg.argmax()) if steps_deg.size else 0
    w = int(quat_err.argmax())
    res = {
        "npz": Path(npz_path).name, "csv": Path(csv_path).name, "csv_rows": n, "duration_s": duration, "fps": fps_out,
        "frames": n_out, "frames_by_rule": n_rule, "last_time_s": float(times[-1]) if n_out else None,
        "dtypes": {name: str(z[name].dtype) for name in ("root_pos", "root_quat", "joint_pos", "body_pos_w", "joint_vel", "root_ang_vel_w")},
        "shapes": {name: list(z[name].shape) for name in z.files if z[name].ndim > 0},
        "all_arrays_finite": all(finite.values()), "non_finite_arrays": [a for a, ok in finite.items() if not ok],
        "joint_names_match_csv_by_name": sorted(joint_names) == sorted(CSV_JOINTS),
        "isaac_order_is_csv_order": joint_names == CSV_JOINTS,
        "body_names": body_names,
        "root_pos_max_err_m": float(pos_err.max()), "root_pos_max_err_frame": int(pos_err.argmax()),
        "joint_max_err_rad": float(joint_err.max()), "joint_max_err_frame": int(joint_err.argmax()),
        "root_quat_max_err_rad": float(quat_err.max()),
        "root_quat_worst": {"frame": w, "time_s": float(w / fps_out), "source_frames": [int(i0[w]), int(i1[w])], "tau": float(tau[w]),
                            "pair_angle_rad": float(pair[w]), "error_rad": float(quat_err[w]), "npz_to_first_rad": float(to_first[w]),
                            "nearly_identical_pair": bool(small[w]), "npz_is_first_quaternion": bool(to_first[w] < 1e-6)},
        "quat_frames_over_1e-4": int((quat_err > 1e-4).sum()), "quat_frames_over_1e-3": int((quat_err > 1e-3).sum()),
        "nearly_identical_pairs": int(small.sum()),
        "quat_max_err_at_nearly_identical_pairs_rad": float(quat_err[small].max()) if small.any() else 0.0,
        "quat_max_err_elsewhere_rad": float(quat_err[~small].max()) if (~small).any() else 0.0,
        "largest_pair_angle_rad": float(pair.max()), "largest_pair_angle_frame": int(pair.argmax()),
        "pelvis_body_vs_root_pos_max_m": float(pelvis_gap.max()),
        "reference_rotation_max_step_deg": float(steps_deg.max()) if steps_deg.size else 0.0,
        "reference_rotation_max_step_frame_out": worst + 1, "reference_rotation_max_step_time_s": float((worst + 1) / fps_out),
        "reference_rotation_max_step_source_frame": [float(worst * 30.0 / fps_out), float((worst + 1) * 30.0 / fps_out)],
        "reference_ang_vel_max_rad_s": float(np.linalg.norm(z["root_ang_vel_w"], axis=1).max()),
        "reference_lin_vel_max_m_s": float(np.linalg.norm(z["root_lin_vel_w"], axis=1).max()),
        "reference_joint_vel_max_rad_s": float(np.abs(z["joint_vel"]).max()),
    }
    res["translation_and_joint_pass"] = bool(
        n_out == n_rule and res["all_arrays_finite"] and res["joint_names_match_csv_by_name"]
        and res["root_pos_max_err_m"] <= TOL_POS and res["joint_max_err_rad"] <= TOL_JOINT and res["pelvis_body_vs_root_pos_max_m"] <= 1e-3)
    res["passes"] = bool(res["translation_and_joint_pass"] and res["root_quat_max_err_rad"] <= TOL_QUAT)
    return res


def main():
    npz_dir, csv_dir, cpu_json, out_json = sys.argv[1:5]
    rows_cpu = {(r["csv"], r["arm"]): r for r in json.load(open(cpu_json))["rows"]}
    results = []
    for arm in ("gt", "pred"):
        for name in sorted(p for p in Path(npz_dir).glob("labsofa_*.npz")):
            csv_name = name.with_suffix(".csv").name
            key = (csv_name, arm)
            if key not in rows_cpu:
                continue
            r = verify(str(name), str(Path(csv_dir) / csv_name))
            r["episode"], r["start"], r["arm"] = rows_cpu[key]["episode"], rows_cpu[key]["start"], arm
            r["csv_rows_by_cpu_record"] = rows_cpu[key]["real"]
            results.append(r)
            print("%-26s %-4s %3d -> %3d f | pos %.1e m  joint %.1e rad  quat %.2e rad (f%d, src %d->%d tau %.2f, pair %.1e%s) | "
                  "quat>1e-4: %d f, near-identical pairs %d (max %.1e), elsewhere max %.1e | ref max rot step %6.2f deg (src %.1f-%.1f, t=%.2f s) w %.0f rad/s | %s" % (
                      r["npz"].replace("labsofa_", "").replace(".npz", ""), arm, r["csv_rows"], r["frames"], r["root_pos_max_err_m"],
                      r["joint_max_err_rad"], r["root_quat_max_err_rad"], r["root_quat_worst"]["frame"],
                      r["root_quat_worst"]["source_frames"][0], r["root_quat_worst"]["source_frames"][1], r["root_quat_worst"]["tau"],
                      r["root_quat_worst"]["pair_angle_rad"], " NPZ==first" if r["root_quat_worst"]["npz_is_first_quaternion"] else "",
                      r["quat_frames_over_1e-4"], r["nearly_identical_pairs"], r["quat_max_err_at_nearly_identical_pairs_rad"],
                      r["quat_max_err_elsewhere_rad"], r["reference_rotation_max_step_deg"],
                      r["reference_rotation_max_step_source_frame"][0], r["reference_rotation_max_step_source_frame"][1],
                      r["reference_rotation_max_step_time_s"], r["reference_ang_vel_max_rad_s"],
                      "PASS" if r["passes"] else ("QUAT OVER" if r["translation_and_joint_pass"] else "FAIL")))
    passed = sum(1 for r in results if r["passes"])
    tj = sum(1 for r in results if r["translation_and_joint_pass"])
    print("interface check: translation/joint/frames/finite/names %d/%d; with the quaternion tolerance too: %d/%d "
          "(pos <= %g m, joint <= %g rad, quat <= %g rad)" % (tj, len(results), passed, len(results), TOL_POS, TOL_JOINT, TOL_QUAT))
    json.dump({"tolerances": {"pos_m": TOL_POS, "joint_rad": TOL_JOINT, "quat_rad": TOL_QUAT}, "passed": passed,
               "translation_and_joint_pass": tj, "files": len(results), "results": results}, open(out_json, "w"), indent=1)
    print("->", out_json)


if __name__ == "__main__":
    main()
