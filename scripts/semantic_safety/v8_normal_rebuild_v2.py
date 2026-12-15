"""Rebuild accepted additional episodes with the recorded controller profiles and independently check action hashes."""

import argparse
import hashlib
import multiprocessing as mp
from pathlib import Path

import h5py
import v8_normal_teacher_v2 as teacher
from experiment_notifications import write_json
from v8_experiment import read


def rebuild(job):
    recipe, out_dir = job
    teacher.OUT = out_dir
    k, t = recipe["task"], recipe["trial"]
    receipt = teacher.attempt((k, recipe["index"], t, recipe["profile"]))
    if not receipt["accepted"]:
        return dict(task=k, trial=t, reproduced=False)
    with h5py.File(out_dir / "dynamics/policy_fit" / k / f"part-{t:05d}.h5") as f:
        token = hashlib.sha256(next(iter(f.values()))["actions"][:].tobytes()).hexdigest()
    return dict(task=k, trial=t, reproduced=token == recipe["action_hash"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, default=teacher.OUT / "profiles.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = read(args.recipe)
    if args.limit:
        rows = rows[: args.limit]
    assert rows
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Choose an empty output directory to preserve earlier runs")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(r, args.out_dir) for r in rows]
    with mp.get_context("fork").Pool(args.workers) as pool:
        checks = pool.map(rebuild, jobs, chunksize=1)
    write_json(args.out_dir / "checks.json", checks)
    print(len(checks), sum(r["reproduced"] for r in checks), flush=True)
    assert all(r["reproduced"] for r in checks)


if __name__ == "__main__":
    main()
