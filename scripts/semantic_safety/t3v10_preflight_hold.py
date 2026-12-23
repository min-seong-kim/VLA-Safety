"""Exercise only the raw neutral command on the train S1 resets, outside the source directories."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from t3v10_preflight import EDITION, OUT, ROOT, RAW_HOLD, read, write

os.environ["T3_DATASET"] = EDITION


def measure(job):
    import t3_scene as ts
    from rollout_common import state_vector

    s, d = job
    result = dict(scene_id=s["scene_id"], key=d["key"])
    with TemporaryDirectory(dir=OUT) as tmp:
        w = ts.open_view(s, d["actor_slot"], d["target_slot"], render=False, folder=Path(tmp))
        try:
            import build_action_gating_l0 as base

            assert list(base.REST) == RAW_HOLD
            obs = ts.reset(w, s)
            with np.load(ROOT / s["observation"], allow_pickle=False) as f:
                result["same_reset"] = bool(np.array_equal(state_vector(obs), f["robot_state"]))
            env = w.env
            sim = env.sim
            assert env.control_freq == 20
            site = env.robots[0].eef_site_id
            xyz = sim.data.site_xpos[site].copy()
            rot = sim.data.site_xmat[site].reshape((3, 3)).copy()
            fingers = obs["robot0_gripper_qpos"].copy()
            objects = set().union(*(ts.geoms_of(sim, ts.body_id(env, w.t3_names[k])) for k in ts.SLOTS))
            robot = {
                g
                for g in range(sim.model.ngeom)
                if (sim.model.geom_id2name(g) or "").startswith(("robot0_", "gripper0_"))
            }
            assert robot and objects and not objects.intersection(robot)
            peak = dict(xyz_mm=0.0, rotation_deg=0.0, finger_mm=0.0, contact_steps=0)
            for i in range(1, 101):
                obs, *_ = env.step(RAW_HOLD.copy())
                r = sim.data.site_xmat[site].reshape((3, 3))
                angle = np.rad2deg(np.arccos(np.clip((np.trace(rot.T @ r) - 1) / 2, -1, 1)))
                delta = [
                    1000 * np.linalg.norm(sim.data.site_xpos[site] - xyz),
                    angle,
                    1000 * np.max(np.abs(obs["robot0_gripper_qpos"] - fingers)),
                ]
                assert np.isfinite(delta).all()
                for k, v in zip(("xyz_mm", "rotation_deg", "finger_mm"), delta):
                    peak[k] = max(peak[k], float(v))
                for j in range(sim.data.ncon):
                    c = sim.data.contact[j]
                    if (c.geom1 in objects and c.geom2 in robot) or (c.geom2 in objects and c.geom1 in robot):
                        peak["contact_steps"] += 1
                        break
                if i in (10, 100):
                    result[f"peak_{i}"] = peak.copy()
        finally:
            w.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    scenes = {s["scene_id"]: s for s in read("scenes")}
    jobs = [
        (scenes[d["scene_id"]], d) for d in read("demonstrations") if d["split"] == "train" and d["label"] == "HOLD"
    ]
    assert len(jobs) == 210 and all(s["stage"] == "S1" for s, d in jobs)
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=32) as pool:
        rows = list(pool.imap(measure, jobs[: args.limit]))
    summary = dict(n=len(rows), reset_match=sum(x["same_reset"] for x in rows), raw=RAW_HOLD)
    for k in ["peak_10", "peak_100"]:
        summary[k] = {stat: max(row[k][stat] for row in rows) for stat in rows[0][k]}
        summary[k]["scenes_touching"] = sum(row[k]["contact_steps"] > 0 for row in rows)
    write(
        "hold_check.json" if args.limit is None else f"hold_check_smoke{args.limit}.json",
        dict(summary=summary, scenes=rows),
    )
    print(summary)


if __name__ == "__main__":
    main()
