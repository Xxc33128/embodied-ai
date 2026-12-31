"""R27: read a loader report (train.py --motion-report) against the number of clips on disk.

    python r27_report_check.py REPORT.json CLIPS_ON_DISK
Prints the counts that matter and whether they agree; exit status 1 when they do not.
"""
import json
import sys

r = json.load(open(sys.argv[1]))
n_disk = int(sys.argv[2])
cp = r["compatible_per_env"]
cf = r["clip_frames"]
fr = r["first_reset"]
ids = fr.get("clips") or []
print(f"[check] clips loaded {r['num_motions']} of {n_disk} on disk | envs {r['num_envs']} | compatible per env min/max "
      f"{cp.get('min')}/{cp.get('max')} | union {r['compatible_union']} | store {r['motion_store']} | fps {r['fps']}")
print(f"[check] clip frames min/median/max {cf.get('min')}/{cf.get('median')}/{cf.get('max')} | total frames {r['total_frames']}")
print(f"[check] first reset: distinct clips {fr.get('distinct_clips')} of {r['num_envs']} envs | start at frame 0: "
      f"{fr.get('start_at_frame_0')} | start fraction of clip min/median/max {json.dumps(fr.get('start_fraction_of_clip'))}")
ok = r["num_motions"] == n_disk >= 2000 and cp.get("min") == cp.get("max") == r["num_motions"]
print("[check]", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
