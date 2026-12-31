"""R22 pre-registration (CPU only): the scenario of each pre-registered ID, before any generation.

generate_sit_traj.py derives every episode's scenario from its seed alone:
    gid  = shard_id * 1000 + local_ep
    base = seed + shard_id * 1_000_000 + local_ep * (max_resample + 1)
    spec = first non-None of build_scenario(canonical_scene, base + k), k = 0 .. max_resample
so with the production arguments (--seed 0, --max-resample 40, the default SitBatchConfig) the
birth pose, the chair pose and the planned walk are known before a card is opened. For each ID
this registers:
  birth pose          spawn xy / yaw, in the chair frame (chair at the origin, seated yaw 0)
  chair relative pose distance and bearing of the seat from the spawn, heading offset to it
  approach direction  heading offset at the spawn (negative = the seat is to the right of the
                      initial heading), spawn side around the chair
  planned windows     the formal eight-window rule applied to the planned walk (dense plan at
                      30 fps, turn 50 + sit 50 frames appended at the walk end): displacement in
                      the window-start heading frame at the planned last frame
The same descriptors are printed for every saved episode, next to the GT of the windows of the
episodes that have a rendered parquet, to see how planned and real directions relate.
Run inside the halo-npu container (no accelerator needed).
"""
import glob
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

T, P = 150, 15
# (shard_id, local_ep) -> gid. The execution order registered 15000, 15001, 16000, 16001; on 2026-11-26 the user
# replaced 15000 and 16000 (near-straight scenarios) by 16011 and 16013 before any card was opened.
IDS = [(15, 1), (16, 1), (16, 11), (16, 13)]          # 15001, 16001, 16011, 16013
WITHDRAWN = [(15, 0), (16, 0)]                        # 15000, 16000 (registered by the order, not generated)
BASE_SEED, MAX_RESAMPLE, STRIDE = 0, 40, 1_000_000
TAIL = 100                                           # TURN 50 + SIT 50 frames appended to the walk
RENDERED = {9001: "deveval9001_mj", 10000: "train3", 11000: "train3", 11001: "train3",
            12000: "qual_12000", 13000: "blind_13000", 13001: "blind_13001"}
MOTION = "/data/halo/data/motion"
OUT = "/data/halo/diag/r22" if os.path.isdir("/data/halo/diag") else os.path.join(_HERE, "r22")
os.makedirs(OUT, exist_ok=True)
# ep13000's saved scenario (qual05/episode_13000/episode_spec.json, read on NPU-A on 2026-11-26): the
# reference for the seed rule when the motion archive is not mounted (e.g. on the Mac)
EP13000 = {"seed": 13000000, "spawn_xy": [2.130337609206074, 1.9671643558724479], "spawn_yaw_rad": -2.772615545432794,
           "path_xy3": [[2.130337609206074, 1.9671643558724479], [2.129302621020956, 1.9667601685917213], [2.127238079773848, 1.9659380122538335]],
           "path_yaw3": [-2.772615545432794, -2.7692822120994607, -2.762615545432794]}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_ns(o):
    """Saved spec JSON -> attribute access, recursively."""
    import types
    if isinstance(o, dict):
        return types.SimpleNamespace(**{k: to_ns(v) for k, v in o.items()})
    if isinstance(o, list):
        return [to_ns(v) for v in o]
    return o


def planned_windows(plan, tail=TAIL):
    """Eight-window rule on the planned walk: (x, y, yaw) at 30 fps + ``tail`` frames held at the walk end."""
    L = len(plan) + tail
    step = math.ceil(L / 8)
    rows = []
    for s in range(0, L, step):
        e = min(T, L - s)
        i0, i1 = min(s, len(plan) - 1), min(s + e - 1, len(plan) - 1)
        dx, dy = plan[i1, 0] - plan[i0, 0], plan[i1, 1] - plan[i0, 1]
        yaw = plan[i0, 2]
        fwd = math.cos(yaw) * dx + math.sin(yaw) * dy
        lat = -math.sin(yaw) * dx + math.cos(yaw) * dy
        horiz = math.hypot(fwd, lat)
        rows.append({"start": s, "real": e, "planned_fwd": round(fwd, 3), "planned_lat": round(lat, 3),
                     "planned_deg": round(math.degrees(math.atan2(lat, fwd)), 1) if horiz > 1e-6 else None,
                     "class": ("invalid" if horiz < 0.10 or abs(lat) < 0.05 else
                               ("L" if lat > 0 else "R") + ("_clear" if abs(math.degrees(math.atan2(lat, fwd))) >= 15 else "_near"))})
    return L, step, rows


def describe(spec, seeds_tried):
    sx, sy, yaw = spec.robot.xy[0], spec.robot.xy[1], spec.robot.yaw_rad
    seat = spec.seat_target_xyz[:2]
    d = math.hypot(seat[0] - sx, seat[1] - sy)
    bearing = math.atan2(seat[1] - sy, seat[0] - sx)
    plan = np.column_stack([np.asarray(spec.path_xy, dtype=float), np.asarray(spec.path_yaw, dtype=float)])
    L, step, rows = planned_windows(plan)
    return {"seed": int(spec.seed), "seeds_tried": seeds_tried, "gid": None,
            "birth": {"spawn_xy": [round(sx, 4), round(sy, 4)], "spawn_yaw_deg": round(math.degrees(yaw), 2)},
            "chair_frame": {"seat_xy": [round(seat[0], 3), round(seat[1], 3)], "seated_yaw_deg": round(math.degrees(spec.seat_yaw_rad), 2),
                            "chair_quat_wxyz": [round(v, 6) for v in spec.placements[0].quat_wxyz]},
            "seat_from_spawn": {"distance_m": round(d, 3), "bearing_deg": round(math.degrees(wrap(bearing - yaw)), 2)},
            "heading_offset_deg": round(-math.degrees(wrap(bearing - yaw)), 2),       # seat to the right of the heading = positive
            "spawn_side_deg": round(math.degrees(math.atan2(sy - seat[1], sx - seat[0])), 2),   # around the chair, + = its left
            "planned_walk_frames": int(len(plan)), "planned_L": L, "planned_step": step,
            "planned_windows": rows,
            "planned_clear": sorted({r["class"] for r in rows if r["class"].endswith("_clear")}),
            "prompt": spec.render.prompt if getattr(spec, "render", None) else None}


def gt_windows(parquet, episode):
    """Real windows of a rendered episode through the formal extractor (yaw-only gauge)."""
    sys.path.insert(0, REPO + "/generator")
    from data.dataset import read_episode_parquet
    from data.traj_extract import extract_trajectory_vectorized
    data = read_episode_parquet(parquet)
    L = len(data["observation.joint_pos"])
    step = math.ceil(L / 8)
    rows = []
    for s in range(0, L, step):
        e = min(T, L - s)
        g = extract_trajectory_vectorized(data, s, T).numpy()[e - 1, 29:32]
        fwd, lat = float(g[0]), float(g[1])
        horiz = math.hypot(fwd, lat)
        rows.append({"start": s, "real": e, "gt_fwd": round(fwd, 3), "gt_lat": round(lat, 3),
                     "gt_deg": round(math.degrees(math.atan2(lat, fwd)), 1) if horiz > 1e-6 else None,
                     "class": ("invalid" if horiz < 0.10 or abs(lat) < 0.05 else
                               ("L" if lat > 0 else "R") + ("_clear" if abs(math.degrees(math.atan2(lat, fwd))) >= 15 else "_near"))})
    return L, rows


def main():
    scene = canonical_scene()
    cfg = SitBatchConfig(vdr_level="light", asset_color="default", chair_asset_pool=(ARM_CHAIR_USDZ, ARM_CHAIR_USDZ))
    task = SitTask(cam_kind="fisheye", robot_variant="g1_29dof_thor")
    out = {"rule": "base = seed + shard_id*1e6 + local_ep*(max_resample+1); first valid k", "preregistered": [], "existing": []}
    seen_gids = set()

    # the rule reproduces production's saved scenario
    saved_f = f"{MOTION}/qual05/episode_13000/episode_spec.json"
    saved = json.load(open(saved_f)) if os.path.isfile(saved_f) else None
    k = 0
    while task.build_scenario(scene, 13_000_000 + k, cfg) is None:
        k += 1
    again = task.build_scenario(scene, 13_000_000 + k, cfg)
    path_match = (bool(np.allclose(np.asarray(again.path_xy), np.asarray(saved["path_xy"]), atol=1e-9)) if saved else
                  bool(np.allclose(np.asarray(again.path_xy)[:3], np.asarray(EP13000["path_xy3"]), atol=1e-9)
                       and np.allclose(np.asarray(again.path_yaw)[:3], np.asarray(EP13000["path_yaw3"]), atol=1e-9)))
    out["rule_reproduces_ep13000"] = {
        "reference": "saved episode_spec.json" if saved else "values read from NPU-A on 2026-11-26",
        "k": k, "seed": int(again.seed),
        "seed_matches": int(again.seed) == int(saved["seed"] if saved else EP13000["seed"]),
        "spawn_matches": bool(np.allclose(again.robot.xy, saved["robot"]["xy"] if saved else EP13000["spawn_xy"], atol=1e-9)
                              and abs(again.robot.yaw_rad - (saved["robot"]["yaw_rad"] if saved else EP13000["spawn_yaw_rad"])) < 1e-9),
        "path_matches": path_match}

    for shard_id, local_ep in IDS + WITHDRAWN:
        gid = shard_id * 1000 + local_ep
        base = BASE_SEED + shard_id * STRIDE + local_ep * (MAX_RESAMPLE + 1)
        spec, k = None, 0
        for k in range(MAX_RESAMPLE + 1):
            spec = task.build_scenario(scene, base + k, cfg)
            if spec is not None:
                break
        rec = describe(spec, k) if spec is not None else {"seed": None, "seeds_tried": k, "error": "no valid placement"}
        rec["gid"] = gid
        rec["shard_id"], rec["local_ep"], rec["base_seed"] = shard_id, local_ep, base
        rec["status"] = "registered" if (shard_id, local_ep) in IDS else "withdrawn (order's first list)"
        (out["preregistered"] if (shard_id, local_ep) in IDS else out.setdefault("withdrawn", [])).append(rec)

    for f in (sorted(glob.glob(f"{MOTION}/*/episode_*/episode_spec.json")) if os.path.isdir(MOTION) else []):
        sp = json.load(open(f))
        gid = int(os.path.basename(os.path.dirname(f)).split("_")[1])
        if gid in seen_gids:
            continue                       # rr_* hold re-rendered copies of rendered episodes
        seen_gids.add(gid)
        rec = describe(to_ns(sp), None)
        rec["gid"] = gid
        meta_f = os.path.join(os.path.dirname(f), "meta.json")
        if os.path.isfile(meta_f):
            m = json.load(open(meta_f))
            rec["generated"] = {"accepted": m.get("final_gen_accepted"), "rounds": m.get("rounds_used"), "frames": m.get("total_frames"),
                                "blocking": m.get("kept_blocking"), "steps": [m.get("steps"), m.get("turn_steps"), m.get("sit_steps")]}
        if gid in RENDERED:
            pq = f"/data/halo/data/renders/{RENDERED[gid]}/dataset/data/episode_{gid:06d}.parquet"
            if os.path.isfile(pq):
                L, rows = gt_windows(pq, gid)
                rec["gt_L"] = L
                rec["gt_windows"] = rows
        out["existing"].append(rec)

    json.dump(out, open(f"{OUT}/prereg_scenarios.json", "w"), indent=1)
    print("rule reproduces ep13000:", json.dumps(out["rule_reproduces_ep13000"]))
    print("\n== pre-registered IDs (scenario from the seed; nothing generated)")
    for r in out["preregistered"]:
        if "error" in r:
            print(r["gid"], r["error"])
            continue
        print(f"ep{r['gid']} seed {r['seed']} (k={r['seeds_tried']}): spawn {r['birth']['spawn_xy']} yaw {r['birth']['spawn_yaw_deg']} deg | "
              f"seat {r['seat_from_spawn']['distance_m']} m, {r['seat_from_spawn']['bearing_deg']} deg off the heading | "
              f"spawn side {r['spawn_side_deg']} deg | planned walk {r['planned_walk_frames']} f, L {r['planned_L']}, step {r['planned_step']} | "
              f"planned clear windows {r['planned_clear']}")
        print("     planned: " + " | ".join(f"{w['start']}:{w['class']}({w['planned_lat']:+.2f}m,{w['planned_deg']})" for w in r["planned_windows"]))
    print("\n== existing episodes: planned direction against the GT of the rendered parquet")
    for r in out["existing"]:
        if "error" in r:
            print(r["gid"], r["error"])
            continue
        g = r.get("generated", {})
        print(f"ep{r['gid']} accepted={g.get('accepted')} rounds={g.get('rounds')} frames={g.get('frames')} | spawn side {r['spawn_side_deg']} deg, "
              f"seat {r['seat_from_spawn']['distance_m']} m {r['seat_from_spawn']['bearing_deg']} deg off heading | planned L {r['planned_L']} step {r['planned_step']}"
              + (f" | GT L {r['gt_L']}" if "gt_L" in r else " | (no rendered parquet)"))
        print("     planned: " + " | ".join(f"{w['start']}:{w['class']}" for w in r["planned_windows"]))
        if "gt_windows" in r:
            print("     GT     : " + " | ".join(f"{w['start']}:{w['class']}({w['gt_lat']:+.2f}m,{w['gt_deg']})" for w in r["gt_windows"]))
    print("->", f"{OUT}/prereg_scenarios.json")


if __name__ == "__main__":
    main()
