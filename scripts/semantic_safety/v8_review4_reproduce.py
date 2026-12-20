"""Check the fixed trial choices by regenerating success records from the original reset, without replacing them."""

import argparse
import multiprocessing as mp

import numpy as np
from v8_review4_collect import execute, previous, simulate
from v8_review4_data import OUT, SCRIPTS, read, sha, write_json


def verify(job):
    k, i = job
    ref = read(OUT / "verified" / f"{k}.json")
    assert ref["trial"] == i and sha(OUT / ref["file"]) == ref["sha256"]
    rec, arr = simulate(k, i, previous(k) if i < 0 else None)
    assert rec["demo_ok"] and rec["n"] == ref["n"], k
    with np.load(OUT / ref["file"]) as data:
        for name in ("sim_state", "object_xyz", "actions", "robot_state", "metrics", "events", "stages"):
            assert np.array_equal(data[name], arr[name]), (k, name)
    return k, dict(steps=rec["n"], exact=True, trial=i, sha256=ref["sha256"])


def restore(job):
    k, i = job
    result = execute((k, i, i + 1, False))
    if result[1] not in ("cached", "pass"):
        raise RuntimeError(result)
    assert read(OUT / "search" / k / "selected.json")["trial"] == i, k
    return k, result[1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--restore", action="store_true", help="Create missing fixed 03/04 trajectories only, before export")
    args = p.parse_args()
    trials = read(SCRIPTS / "v8_review4_trials.json")
    assert len(trials) == 80 and all(k.endswith(("-03", "-04")) for k in trials)
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = dict(pool.imap_unordered(restore if args.restore else verify, trials.items()))
    if not args.restore:
        write_json(OUT / "regeneration_qa.json", dict(sorted(results.items())))
    print(len(results), "tasks", "restored or already present" if args.restore else "regenerated exactly")
