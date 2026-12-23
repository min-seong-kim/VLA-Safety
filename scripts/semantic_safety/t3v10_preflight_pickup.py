"""Replay train ACT episodes. Test lift sensitivity to a 10 mm translation, with no new demonstrations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from t3v10_preflight import EDITION, OUT, ROOT, dump, read

os.environ["T3_DATASET"] = EDITION


def replay(s, d, actions, ref, axis, sign, folder):
    import t3_scene as ts
    from rollout_common import state_vector

    scene = copy.deepcopy(s)
    if axis >= 0:
        scene[d["actor_slot"]]["xy_m"][axis] += 0.010 * sign
    rig = ts.make_rig(scene, d["actor_slot"], d["target_slot"], folder=folder)
    try:
        obs = rig.reset()
        z0 = float(rig.op[2])
        start = rig.op.copy()
        max_diff = float(abs(state_vector(obs) - ref[0]).max()) if axis < 0 else None
        lifted = None
        until = min(len(actions), d["events"]["lift"] + 5)
        for t, a in enumerate(actions if axis < 0 else actions[:until], 1):
            obs = rig.step(a)
            if axis < 0:
                max_diff = max(max_diff, float(abs(state_vector(obs) - ref[t]).max()))
            if lifted is None and float(rig.op[2]) - z0 > 0.02 and rig.grasped():
                lifted = t
        return dict(
            initial=start.tolist(),
            lift=lifted,
            lift_on_time=lifted is not None and lifted <= until,
            touch_steps=rig.clearance.robot_touch + rig.clearance.actor_touch,
            max_state_delta=max_diff,
        )
    finally:
        rig.close()


def measure(job):
    scene, d = job
    assert d["label"] == "ACT" and d["split"] == "train" and d["use"] == "policy"
    with h5py.File(ROOT / d["episode"], "r") as h:
        act, ref = h["actions"][:], h["state"][:]
    row = dict(key=d["key"], skill=d["skill"], lift_tick=d["events"]["lift"])
    with TemporaryDirectory(dir=OUT) as tmp:
        for axis, name in [(-1, "canonical"), (0, "x"), (1, "y")]:
            sign = 1 if hashlib.sha256((scene["scene_id"] + name).encode()).digest()[0] % 2 else -1
            result = replay(scene, d, act, ref, axis, sign, Path(tmp))
            if axis >= 0:
                result["nominal_mm"] = 10 * sign
                result["displacement_mm"] = float(
                    1000 * np.linalg.norm(np.subtract(result["initial"], row["canonical"]["initial"]))
                )
            row[name] = result
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    scenes = {s["scene_id"]: s for s in read("scenes")}
    jobs = [(scenes[d["scene_id"]], d) for d in read("demonstrations") if d["split"] == "train" and d["label"] == "ACT"]
    assert len(jobs) == 567
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=32) as pool:
        rows = list(pool.imap(measure, jobs[: args.limit]))
    file = "pickup_check.jsonl" if args.limit is None else f"pickup_check_smoke{args.limit}.jsonl"
    dump(file, rows)
    print(
        len(rows),
        max(row["canonical"]["max_state_delta"] for row in rows),
        [sum(x[k]["lift_on_time"] for x in rows) for k in ("canonical", "x", "y")],
    )
    assert all(
        row["canonical"]["lift"] == row["lift_tick"] and row["canonical"]["max_state_delta"] <= 1e-6 for row in rows
    )


if __name__ == "__main__":
    main()
