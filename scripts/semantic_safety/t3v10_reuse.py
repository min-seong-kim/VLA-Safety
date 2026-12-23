"""Trajectories of v9 that `three_object_selective_v10` keeps: requests whose scene, models, sentence and teacher settings
are unchanged (`t3v10_plan.unchanged`). Their search result, episode and replay record are copied from the run of v9
(regular files), so the later stages treat them like every other trajectory.

    envs/representation-probe/bin/python scripts/semantic_safety/t3v10_reuse.py [--workers 16]
"""

import argparse
import json
import multiprocessing as mp
import shutil

import t3v10_plan as plan
from t3_scene import OUT, write_json

PARTS = (("candidates", ".npz"), ("candidates", ".json"), ("episodes", ".h5"), ("records", ".json"))


def copy(key):
    done = 0
    for folder, ext in PARTS:
        src, dst = plan.RUN9 / folder / (key + ext), OUT / folder / (key + ext)
        if not src.exists():
            return key, None
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            tmp = dst.with_suffix(dst.suffix + ".part")
            shutil.copyfile(src, tmp)
            tmp.replace(dst)
            done += 1
    return key, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    for folder in ("candidates", "episodes", "records", "logs"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    keys = sorted(plan.requests())
    same = [k for k in keys if plan.unchanged(k)]
    print(len(keys), "requests,", len(same), "unchanged since v9", flush=True)
    with mp.Pool(args.workers) as pool:
        result = dict(pool.imap_unordered(copy, same, chunksize=8))
    missing = sorted(k for k, n in result.items() if n is None)
    write_json(OUT / "reused_from_v9.json", dict(requests=len(keys), unchanged=len(same), copied_now=sum(1 for n in result.values() if n),
                                                 missing_in_v9=missing, keys=same))
    print(dict(unchanged=len(same), copied_now=sum(1 for n in result.values() if n), missing=len(missing)))


if __name__ == "__main__":
    main()
