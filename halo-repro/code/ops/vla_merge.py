"""Merge per-episode render directories into one dataset directory by symlinks, so that one MotionDataset can
train on many sources. Nothing is copied. CPU only.

  python /data/halo/ops/vla_merge.py OUT_DIR --source DATASET_DIR [--source ...]   or   --source-list FILE

Each source is the ``dataset`` directory of one rendered episode (``data/``, ``frames/``, ``videos/``,
``meta/``). The merged directory gets ``meta/info.json`` (the first source's, with the totals updated),
``meta/episodes.jsonl`` (every episode, sorted by episode index), ``meta/tasks.jsonl`` (the union), and for
every episode a symlink to its parquet, its frame tensor, its videos and its episode spec. ``SOURCES.json``
lists episode -> source directory with the SHA-256 of the parquet and of the frame tensor. A source whose
parquet or frame tensor is missing is refused, and so is a repeated episode index.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def link(src, dst):
    if not src.is_file():
        raise FileNotFoundError(str(src))
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.realpath(src), dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--source", action="append", default=[])
    ap.add_argument("--source-list", default=None, help="file with one dataset directory per line; # starts a comment")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-hash", action="store_true", help="skip the SHA-256 of parquet and frames")
    a = ap.parse_args()
    sources = list(a.source)
    if a.source_list:
        sources += [l.strip() for l in open(a.source_list) if l.strip() and not l.startswith("#")]
    sources = sorted(set(os.path.abspath(s) for s in sources))
    assert sources, "no source"
    out = Path(os.path.abspath(a.out))
    assert not out.exists(), f"{out} exists already"
    out.mkdir(parents=True)
    episodes, tasks, rows, first_info = [], {}, [], None
    for s in sources:
        s = Path(s)
        info = json.loads((s / "meta/info.json").read_text())
        first_info = first_info or info
        for line in (s / "meta/episodes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            e = int(d["episode_index"])
            stem = f"episode_{e:06d}"
            pq, fr = s / "data" / f"{stem}.parquet", s / "frames/observation.images.fpv_cam" / f"{stem}.pt"
            if not pq.is_file() or not fr.is_file():
                raise SystemExit(f"ep {e}: parquet or frame tensor missing under {s}")
            if any(x["episode_index"] == e for x in episodes):
                raise SystemExit(f"ep {e}: repeated episode index")
            link(pq, out / "data" / pq.name)
            link(fr, out / "frames/observation.images.fpv_cam" / fr.name)
            for vdir in sorted((s / "videos").glob("*")) if (s / "videos").is_dir() else []:
                if (vdir / f"{stem}.mp4").is_file():
                    link(vdir / f"{stem}.mp4", out / "videos" / vdir.name / f"{stem}.mp4")
            spec = s / "episode_specs" / f"{stem}.json"
            if spec.is_file():
                link(spec, out / "episode_specs" / spec.name)
            for t in d.get("tasks", []):
                tasks.setdefault(t, len(tasks))
            episodes.append({"episode_index": e, "tasks": d.get("tasks", []), "length": int(d["length"])})
            rows.append({"episode_index": e, "source": str(s), "length": int(d["length"]),
                         **({} if a.no_hash else {"parquet_sha256": sha256_file(pq), "frames_sha256": sha256_file(fr)})})
    episodes.sort(key=lambda x: x["episode_index"])
    (out / "meta").mkdir(parents=True, exist_ok=True)
    first_info = dict(first_info)
    first_info["total_episodes"] = len(episodes)
    first_info["total_frames"] = int(sum(x["length"] for x in episodes))
    first_info["total_tasks"] = len(tasks)
    (out / "meta/info.json").write_text(json.dumps(first_info, indent=1))
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in episodes))
    (out / "meta/tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in tasks.items()))
    json.dump({"merged": str(out), "note": a.note, "sources": len(sources), "episodes": len(episodes),
               "frames": first_info["total_frames"], "hashed": not a.no_hash, "rows": rows},
              open(out / "SOURCES.json", "w"), indent=1)
    print(f"merged {len(episodes)} episodes from {len(sources)} sources, {first_info['total_frames']} frames -> {out}")
    print("tasks:", sorted(tasks))


if __name__ == "__main__":
    main()
