"""R22 manifest: the frozen list of sources, weights and readouts, built before any new-source prediction.

  sources   one rendered episode per entry (--source ID=DATASET_DIR): parquet rows -> L, the formal
            eight-window rule (starts = range(0, L, ceil(L/8))), and the GT of every window registered
            at its last real frame through the formal extractor: horizontal displacement, lateral,
            bearing, real frames, validity (horizontal >= 0.10 m and |lateral| >= 0.05 m), side, and
            the class near-straight (|bearing| < 15 deg), clear (>= 15 deg) or backward (fwd < 0).
            A window whose real part does not reach beyond the 15-frame prefix is not scored.
  generated --generated ID=EPISODE_DIR keeps, with the source or in "outcomes", what the generator
            wrote for that id (gate result, rounds, steps, fingerprints); --outcome ID=TEXT registers
            an id without an episode directory (stopped at the cap, yielded, ...). All by id order.
  scene     fingerprint of the room the episodes are rendered in (every file below the scene dir).
  weights   the nine frozen checkpoints: five recipe weights, three same-period controls and eq3t,
            each checked against the reviewer's full SHA-256 list before it is listed.
  seeds     the registered 24 sampling seeds; T = 150, P = 15.
The evaluator and the reporter read only this file. Run inside the halo-npu container.
"""
import argparse
import hashlib
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(_HERE) if os.path.isdir(os.path.join(os.path.dirname(_HERE), "generator")) else "/data/halo/halo-repo"
sys.path.insert(0, REPO + "/generator")

import numpy as np

from data.dataset import read_episode_parquet
from data.traj_extract import extract_trajectory_vectorized

T, P = 150, 15
SEEDS = [11, 22, 33] + list(range(1, 11)) + list(range(12, 22)) + [24]
WEIGHTS = [  # name, path, group
    ("h3_m_t0_s42", "/data/halo/diag/r20/ckpt/h3_m_t0_s42/final_model.pt", "candidate"),
    ("h3_m_t0_s43", "/data/halo/diag/r20/ckpt/h3_m_t0_s43/final_model.pt", "candidate"),
    ("h3_m_t0_s44", "/data/halo/diag/r20/ckpt/h3_m_t0_s44/final_model.pt", "candidate"),
    ("h3_m_t0_s45", "/data/halo/diag/r20/ckpt/h3_m_t0_s45/final_model.pt", "candidate"),
    ("h3_m_t0_s46", "/data/halo/diag/r20/ckpt/h3_m_t0_s46/final_model.pt", "candidate"),
    ("h3_n_t0_s42", "/data/halo/diag/r20/ckpt/h3_n_t0_s42/final_model.pt", "control"),
    ("h3_n_t0_s43", "/data/halo/diag/r20/ckpt/h3_n_t0_s43/final_model.pt", "control"),
    ("h3_n_t0_s44", "/data/halo/diag/r20/ckpt/h3_n_t0_s44/final_model.pt", "control"),
    ("eq3t_u214", "/data/halo/diag/eq3t_ckpt/final_model.pt", "eq3t"),
]
PAIRS = [("h3_n_t0_s42", "h3_m_t0_s42"), ("h3_n_t0_s43", "h3_m_t0_s43"), ("h3_n_t0_s44", "h3_m_t0_s44")]
# locked verdict (R22 execution order, item 5): stated here so the reporter cannot drift from it
VERDICT = {
    "coverage": "at least two sources with a valid window; one with a natural clear-left window and "
                "another one with a natural clear-right window",
    "candidates_balanced_min": 0.75, "candidates_min_count": 4,
    "pairs_min_count": 2, "pair_gain_min": 0.05,
    "pooled_clear_hit_min": {"L_clear": 0.60, "R_clear": 0.60},
}
CLASSES = ("L_clear", "R_clear", "L_near", "R_near", "backward", "invalid")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dir_fingerprint(root):
    """sha256 over the sorted (relative path, content sha256) of every file below root."""
    lines = []
    for d, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            p = os.path.join(d, f)
            lines.append(f"{os.path.relpath(p, root)}:{sha256_file(p) if os.path.isfile(p) else 'link'}")
    return {"dir": root, "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(), "files": len(lines)}


def generation_record(ep_dir):
    """What the generator wrote for one id: gate result, rounds, steps and fingerprints."""
    meta_p = os.path.join(ep_dir, "meta.json")
    spec = os.path.join(ep_dir, "episode_spec.json")
    if not os.path.isfile(meta_p):
        return {"episode_dir": ep_dir, "present": False}
    m = json.load(open(meta_p))
    return {"episode_dir": ep_dir, "present": True, "meta_sha256": sha256_file(meta_p),
            "episode_spec_sha256": sha256_file(spec) if os.path.isfile(spec) else None,
            **{k: m.get(k) for k in ("final_gen_accepted", "rounds_used", "kept_blocking", "kept_score", "steps",
                                     "turn_steps", "sit_steps", "total_frames", "batch", "tier", "n_max_retry",
                                     "n_candidates", "n_passed", "phases", "scene", "prompt")}}


def window_class(fwd, lat):
    if math.hypot(fwd, lat) < 0.10 or abs(lat) < 0.05:
        return "invalid"
    if fwd < 0:
        return "backward"
    side = "L" if lat > 0 else "R"
    return side + ("_clear" if abs(math.degrees(math.atan2(lat, fwd))) >= 15 else "_near")


def register_source(episode_id, dataset_dir, role):
    parquet = os.path.join(dataset_dir, "data", f"episode_{episode_id:06d}.parquet")
    data = read_episode_parquet(parquet)
    L = len(data["observation.joint_pos"])
    step = math.ceil(L / 8)
    rows = []
    for s in range(0, L, step):
        real = min(T, L - s)
        g = extract_trajectory_vectorized(data, s, T).numpy()[real - 1, 29:32]
        fwd, lat = float(g[0]), float(g[1])
        # a window that ends inside the 15-frame GT prefix has no prediction to score
        valid = real > P and window_class(fwd, lat) != "invalid"
        rows.append({"start": s, "real": real, "gt_fwd": round(fwd, 4), "gt_lat": round(lat, 4),
                     "gt_horiz": round(float(np.hypot(fwd, lat)), 4),
                     "gt_deg": round(math.degrees(math.atan2(lat, fwd)), 1) if math.hypot(fwd, lat) > 1e-6 else None,
                     "valid": bool(valid), "class": window_class(fwd, lat)})
    meta = os.path.join(dataset_dir, "meta", "episodes.jsonl")
    episodes = [json.loads(l) for l in open(meta) if l.strip()] if os.path.isfile(meta) else []
    return {"episode_id": episode_id, "role": role, "dataset_dir": dataset_dir, "parquet": parquet,
            "parquet_sha256": sha256_file(parquet), "L": L, "step": step, "starts": [r["start"] for r in rows],
            "windows": rows, "tasks": episodes[0].get("tasks") if episodes else None,
            "classes": {c: sum(r["class"] == c for r in rows) for c in CLASSES}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", default=[], help="ID=DATASET_DIR (repeatable); new sources, role 'new'")
    ap.add_argument("--reference-source", action="append", default=[],
                    help="ID=DATASET_DIR of an already observed source (role 'reference'); never enters the verdict")
    ap.add_argument("--generated", action="append", default=[],
                    help="ID=EPISODE_DIR of the generator's output (repeatable); kept with its source or under outcomes")
    ap.add_argument("--outcome", action="append", default=[], help="ID=TEXT for an id without an episode directory")
    ap.add_argument("--scene-dir", default="/data/halo/data/scenes/room01", help="room the episodes are rendered in")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    expected = {}
    for line in open(os.path.join(_HERE, "r21_review", "weights.sha256")):
        digest, path = line.split()
        expected[path] = digest
    weights = []
    for name, path, group in WEIGHTS:
        digest = sha256_file(path)
        if digest != expected.get(path):
            sys.exit(f"{name}: sha256 {digest} is not the frozen one {expected.get(path)}")
        weights.append({"name": name, "path": path, "sha256": digest, "group": group,
                        "training_seed": int(name.split("_s")[-1]) if group != "eq3t" else None})
    sources = [register_source(int(x.split("=")[0]), x.split("=", 1)[1], "new") for x in a.source]
    references = [register_source(int(x.split("=")[0]), x.split("=", 1)[1], "reference") for x in a.reference_source]
    rendered = {s["episode_id"]: s for s in sources + references}
    for s in sources + references:                       # fingerprints of the render, next to the parquet's
        for name, rel in (("render_info", "meta/info.json"), ("render_meta", f"../episodes/episode_{s['episode_id']}/meta.json")):
            p = os.path.normpath(os.path.join(s["dataset_dir"], rel))
            if os.path.isfile(p):
                s[name] = {"path": p, "sha256": sha256_file(p)}
    outcomes = {}
    for x in a.generated:
        gid, ep_dir = int(x.split("=")[0]), x.split("=", 1)[1]
        rec = generation_record(ep_dir)
        if gid in rendered:
            rendered[gid]["generation"] = rec
        else:
            outcomes[gid] = dict(rec, status="rejected by the formal gate" if rec.get("final_gen_accepted") is False
                                 else "generated, not rendered")
    for x in a.outcome:
        gid, text = int(x.split("=")[0]), x.split("=", 1)[1]
        outcomes[gid] = dict(outcomes.get(gid, {}), status=text)
    man = {"T": T, "P": P, "seeds": SEEDS, "weights": weights, "sources": sources, "reference_sources": references,
           "outcomes": {str(k): outcomes[k] for k in sorted(outcomes)},
           "scene": dir_fingerprint(a.scene_dir) if os.path.isdir(a.scene_dir) else None,
           "pairs": PAIRS, "verdict": VERDICT, "classes": CLASSES, "note": a.note,
           "rule": "starts = range(0, L, ceil(L/8)); scores at the last real frame; valid = horizontal >= 0.10 m "
                   "and |lateral| >= 0.05 m; clear = |bearing| >= 15 deg, near-straight < 15 deg, backward = fwd < 0; "
                   "a window whose real part does not reach beyond the 15-frame prefix is not scored"}
    man["sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print(f"weights: {len(weights)} frozen (full SHA-256 checked)")
    for s in sources + references:
        print(f"ep{s['episode_id']} [{s['role']}] L={s['L']} step={s['step']} classes={json.dumps(s['classes'])}")
        print("   " + " | ".join(f"{r['start']}:{r['class']}({r['gt_lat']:+.2f}m,{r['gt_deg']}deg,{r['real']}f)" for r in s["windows"]))
    for gid, o in man["outcomes"].items():
        print(f"ep{gid} [outcome] {o.get('status')} accepted={o.get('final_gen_accepted')} rounds={o.get('rounds_used')}")
    if man["scene"]:
        print(f"scene {man['scene']['dir']}: {man['scene']['files']} files, sha256 {man['scene']['sha256']}")
    print("manifest sha256", man["sha256"], "->", a.out)


if __name__ == "__main__":
    main()
