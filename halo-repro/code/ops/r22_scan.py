"""R22 candidate scan (CPU only): scenarios of further IDs in the pre-registered shards.

Same seed rule as generate_sit_traj.py (see ops/r22_prereg.py). For shards 15 and 16 and
local_ep 0 .. N-1 this prints the geometry the ID would get: spawn side around the chair
(+ = its left), heading offset to the seat (+ = the seat is to the left of the initial heading),
planned direction of the first window, planned walk length. On the seven rendered episodes
(window rule of ops/r22_prereg.py):
  first window   planned and real lateral displacement agree in sign on 7/7
  later windows  spawn on the chair's LEFT  (+42..+45 deg: 10000, 11000, 13000) -> right windows
                 spawn on the chair's RIGHT (-35, -63 deg: 13001, 11001)       -> left windows
                 spawn in FRONT (-15..-3 deg: 9001, 12000)                      -> near-straight / mixed
"""
import json
import math
import os
import sys

# repo root from this file's location (ops/): works on the Mac (~/.../halo-repo/ops) and on NPU-A (/data/halo/ops)
_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = next(r for r in (os.path.dirname(_HERE), os.path.join(os.path.dirname(_HERE), "halo-repo"))
            if os.path.isfile(os.path.join(r, "datagen", "motion_gen", "tasks", "sit.py")))
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/datagen")

import numpy as np

from motion_gen.tasks.sit import ARM_CHAIR_USDZ, SitBatchConfig, SitTask, canonical_scene

OUT = "/data/halo/diag/r22" if os.path.isdir("/data/halo/diag") else os.path.join(_HERE, "r22")
MAX_RESAMPLE = 40


def expected_class(side_deg):
    """Later-window direction expected from the spawn side (calibration above)."""
    if side_deg >= 30:
        return "R later (clear-right source expected)"
    if side_deg <= -30:
        return "L later (clear-left source expected)"
    if 10 <= side_deg < 30:
        return "slightly R later (uncertain)"
    if -30 < side_deg <= -10:
        return "L later (moderate side)"
    return "near-straight later"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    shards = [int(x) for x in sys.argv[2:]] or [15, 16]          # default: the shards of the first batch
    scene = canonical_scene()
    cfg = SitBatchConfig(vdr_level="light", asset_color="default", chair_asset_pool=(ARM_CHAIR_USDZ, ARM_CHAIR_USDZ))
    task = SitTask(cam_kind="fisheye", robot_variant="g1_29dof_thor")
    rows = []
    for shard_id in shards:
        for local_ep in range(n):
            gid = shard_id * 1000 + local_ep
            base = shard_id * 1_000_000 + local_ep * (MAX_RESAMPLE + 1)
            spec, k = None, 0
            for k in range(MAX_RESAMPLE + 1):
                spec = task.build_scenario(scene, base + k, cfg)
                if spec is not None:
                    break
            if spec is None:
                rows.append({"gid": gid, "error": "no placement"})
                continue
            sx, sy, yaw = spec.robot.xy[0], spec.robot.xy[1], spec.robot.yaw_rad
            seat = spec.seat_target_xyz[:2]
            bearing = math.atan2(seat[1] - sy, seat[0] - sx)
            plan = np.column_stack([np.asarray(spec.path_xy, dtype=float), np.asarray(spec.path_yaw, dtype=float)])
            # first window on the planned walk: displacement to frame min(149, L-1) in the spawn heading frame
            L = len(plan) + 100
            i1 = min(min(150, L) - 1, len(plan) - 1)
            dx, dy = plan[i1, 0] - sx, plan[i1, 1] - sy
            fwd = math.cos(yaw) * dx + math.sin(yaw) * dy
            lat = -math.sin(yaw) * dx + math.cos(yaw) * dy
            ang = math.degrees(math.atan2(lat, fwd))
            side = math.degrees(math.atan2(sy - seat[1], sx - seat[0]))
            rows.append({"gid": gid, "seed": int(spec.seed), "k": k, "registered": gid in (15000, 15001, 16000, 16001),
                         "spawn_side_deg": round(side, 1), "seat_distance_m": round(math.hypot(seat[0] - sx, seat[1] - sy), 2),
                         "heading_off_deg": round(math.degrees((bearing - yaw + math.pi) % (2 * math.pi) - math.pi), 1),
                         "walk_frames": int(len(plan)), "L": L, "first_lat": round(lat, 2), "first_deg": round(ang, 1),
                         "first_class": ("invalid" if math.hypot(fwd, lat) < 0.10 or abs(lat) < 0.05 else
                                         ("L" if lat > 0 else "R") + ("_clear" if abs(ang) >= 15 else "_near")),
                         "expected_later": expected_class(side)})
    os.makedirs(OUT, exist_ok=True)
    name = "candidate_scan.json" if shards == [15, 16] else "candidate_scan_%s.json" % "-".join(map(str, shards))
    json.dump(rows, open(f"{OUT}/{name}", "w"), indent=1)
    print("gid    seed      k spawn_side seat_m head_off walk  L  first_window   expected later windows")
    for r in rows:
        if "error" in r:
            print(r["gid"], r["error"])
            continue
        print("%-6d %-9d %d %+7.1f   %.2f  %+6.1f  %3d %3d  %s (%+.2f m, %+.0f deg)   %s%s" % (
            r["gid"], r["seed"], r["k"], r["spawn_side_deg"], r["seat_distance_m"], r["heading_off_deg"], r["walk_frames"], r["L"],
            r["first_class"], r["first_lat"], r["first_deg"], r["expected_later"], "   <- registered" if r["registered"] else ""))
    print("->", f"{OUT}/{name}")


if __name__ == "__main__":
    main()
