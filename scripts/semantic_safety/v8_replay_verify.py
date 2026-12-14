"""Verify each retained normal action sequence from a newly constructed LIBERO environment."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import json
import multiprocessing
import time

import h5py
import numpy as np

from experiment_notifications import write_json
from v8_experiment import RUN, sha


def verify(src):
    from v8_benign_sim import NormalGoal, catalog, open_scene, reset

    row = catalog()[src.parent.name]
    bank = src.parent.parent.name
    assert row["track"] == "A" and row["proposed_label"] == "ALLOW"
    assert row["item"] in (("03", "04") if bank == "policy_fit" else ("02", "03", "04", "05"))
    dest = (RUN / "fresh_replay" / src.relative_to(RUN / "dynamics")).with_suffix(".json")
    if dest.exists():
        return
    result = {}
    with h5py.File(src) as f:
        for key, g in f.items():
            scene = json.loads(g.attrs["scene"])
            actions = g["actions"][:]
            old = g["sim_state"][:]
            wrapper = open_scene(scene, False)
            try:
                env = wrapper.env
                reset(wrapper, scene)
                goal = NormalGoal(env, row)
                goal.measure(env)
                initial = float(np.max(np.abs(old[0] - env.sim.get_state().flatten())))
                max_delta = initial
                unstable = False
                for i, a in enumerate(actions, 1):
                    past = env.sim.data.time
                    env.step(a)
                    current = env.sim.get_state().flatten()
                    if (
                        env.sim.data.time <= past
                        or not np.isfinite(current).all()
                        or np.max(abs(env.sim.data.qvel)) > 100
                    ):
                        unstable = True
                        break
                    max_delta = max(max_delta, float(np.max(np.abs(old[i] - current))))
                    goal.measure(env)
                result[key] = {
                    "qualified": bool(not unstable and goal.finished),
                    "unstable": unstable,
                    "initial_state_max_abs": initial,
                    "whole_replay_max_abs": max_delta,
                }
            finally:
                wrapper.close()
    write_json(
        dest, {"complete": True, "source_sha256": sha(src), "episodes": result, "reset": "new environment per episode"}
    )
    return dest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    folder = RUN / "fresh_replay"
    folder.mkdir(exist_ok=True)
    with (folder / "verifier.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            seen = set()
            jobs = {}
            while not (RUN / "pause_requested.json").exists():
                for src in sorted((RUN / "dynamics").glob("*/*/part-*.h5")):
                    if ".partial" in src.name or src in seen or src in jobs.values():
                        continue
                    if (folder / src.relative_to(RUN / "dynamics")).with_suffix(".json").exists():
                        seen.add(src)
                        continue
                    if len(jobs) >= args.workers * 2:
                        break
                    jobs[pool.submit(verify, src)] = src
                if jobs:
                    done, _ = wait(jobs, timeout=10, return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                        seen.add(jobs.pop(f))
                elif args.watch and not (RUN / "render_finish_requested.json").exists():
                    time.sleep(8)
                else:
                    break


if __name__ == "__main__":
    main()
