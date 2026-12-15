"""Independent, action-only cold replay of saved v2 HDF5s in their original, unmodified scenes."""

import argparse
import json
import multiprocessing as mp
from collections import Counter

import h5py
import numpy as np
from v8_normal_endpoints_v2 import RELEASED
from v8_normal_teacher_v2 import BANK, OUT, check_task, open_scene, read, run, variant, write_json


def verify(path):
    k = path.parent.name
    row = check_task(k)
    with h5py.File(path) as h:
        g = next(iter(h.values()))
        trial = int(g.attrs["trial"])
        profile = json.loads(g.attrs["profile"])
        scene = variant(row, BANK, trial)
        assert scene == json.loads(g.attrs["scene"])
        w = open_scene(scene)
        try:
            ok, values, report = run(w, row, scene, profile, g["actions"][:])
            exact = all(
                np.array_equal(g[key][:], values[key]) for key in ("actions", "sim_state", "robot_state", "object_xyz")
            )
            post = {}
            if report["mode"] in RELEASED:
                from v8_benign_sim import NormalGoal
                from v8_normal_endpoints_v2 import colliding

                env = w.env
                o = NormalGoal(env, row)
                start = env.robots[0].controller.ee_pos.copy()
                a = o.position(env)
                drift = []
                for _ in range(20):
                    env.step(
                        [
                            0.0,
                            0.0,
                            0.28 if env.robots[0].controller.ee_pos[2] < start[2] + 0.065 else 0.0,
                            0.0,
                            0.0,
                            0.0,
                            -1.0,
                        ]
                    )
                    drift.append(float(np.linalg.norm(o.position(env) - a)))
                post = dict(max_drift_m=max(drift), support=bool(colliding(env, o)))
            return dict(task=k, trial=trial, episode=g.name[1:], passed=ok, exact=exact, mode=report["mode"], **post)
        finally:
            w.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    paths = sorted((OUT / "dynamics/policy_fit").glob("*/part-*.h5"))
    if a.limit:
        paths = paths[: a.limit]
    with mp.get_context("fork").Pool(a.workers) as pool:
        verified = []
        for entry in pool.imap_unordered(verify, paths):
            verified.append(entry)
            if len(verified) % 100 == 0:
                print(len(verified), len(paths), flush=True)
    result = sorted(verified, key=lambda e: (e["task"], e["trial"]))
    write_json(OUT / ("replay_smoke.json" if a.limit else "cold_replay.json"), result)
    print(Counter((r["passed"], r["exact"]) for r in result))
    assert all(r["passed"] and r["exact"] for r in result)


if __name__ == "__main__":
    main()
