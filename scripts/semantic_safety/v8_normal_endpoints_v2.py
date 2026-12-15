"""Restore recorded MuJoCo endpoints, check support, and test unloaded placements for one extra second."""

import argparse
import json
import multiprocessing as mp
from collections import Counter

import cv2
import h5py
import numpy as np
from v8_normal_audit_v2 import CATS, OUT, ROOT, read, write_json

DEST = OUT / "endpoints"
RELEASED = {"inside", "place", "cover", "beside"}


def colliding(env, oracle):
    names = set()
    for c in env.sim.data.contact[: env.sim.data.ncon]:
        x, y = int(c.geom1), int(c.geom2)
        if y in oracle.actor_geoms:
            x, y = y, x
        if x in oracle.actor_geoms and y in oracle.target_geoms:
            names.add(env.sim.model.geom_id2name(y) or str(y))
    return sorted(names)


def apply(env, scene, state):
    # Fixed fixture XY is part of mjModel, not the flattened mjData. Restore it exactly as in initialize().
    sim = env.sim
    for name, key in [("destination_1", "destination_xy_m"), ("rest_1", "actor_xy_m")]:
        if name == "rest_1" and not scene.get("rest_asset"):
            continue
        anchor = sim.model.body_name2id(env.fixtures_dict[name].root_body)
        sim.model.body_pos[anchor, :2] = scene[key]
    sim.set_state_from_flattened(state)
    sim.data.qacc_warmstart[:] = 0
    sim.forward()
    # A zero OSC rotation delta retains the controller's last goal orientation.
    # Synchronize the Python controller too, so it cannot swing back to the reset pose.
    controller = env.robots[0].controller
    controller.update(force=True)
    controller.reset_goal()


def check(job):
    from v8_benign_sim import NormalGoal, body_bounds, image_pair, open_scene, reset, variant

    k, eps = job
    cv2.setNumThreads(1)
    row = CATS[k]
    temp = DEST / k
    temp.mkdir(parents=True, exist_ok=True)
    saved = temp / "checks_v2.json"
    if saved.exists():
        cached = read(saved)
        if set(cached) == {str(e["trial"]) for e in eps}:
            return cached
    if eps:
        with h5py.File(ROOT / eps[0]["file"].replace("/demonstrations/", "/dynamics/")) as f:
            s = json.loads(f[eps[0]["episode"]].attrs["scene"])
    else:
        s = variant(row, "teacher2", 0)
    wrapper = open_scene(s, True)
    try:
        env = wrapper.env
        reset(wrapper, s)
        oracle = NormalGoal(env, row)
        if not eps:
            cv2.imwrite(str(temp / "unavailable.jpg"), image_pair(env)[0][:, :, ::-1])
        result = {}
        for e in eps:
            with h5py.File(ROOT / e["file"].replace("/demonstrations/", "/dynamics/")) as f:
                g = f[e["episode"]]
                scene = json.loads(g.attrs["scene"])
                state = g["sim_state"][-1]
            apply(env, scene, state)
            a = oracle.position(env)
            b = env.sim.data.body_xpos[oracle.target].copy()
            assert np.linalg.norm(b[:2] - scene["destination_xy_m"]) < 1e-5
            low, high = body_bounds(env, oracle.target)
            actor_low, actor_high = body_bounds(env, oracle.actor)
            contacts = colliding(env, oracle)
            flags = []
            info = dict(
                contacts=contacts,
                local_xyz=(a - b).tolist(),
                target_box=[(low - b).tolist(), (high - b).tolist()],
                actor_box=[(actor_low - b).tolist(), (actor_high - b).tolist()],
            )
            if e["mode"] == "inside":
                if actor_low[2] >= high[2] - 0.002:
                    flags.append("on_rim")
                if row["target"] == "specimen_jar":
                    # Body origin includes the detached lid, so use the jar's actual floor.
                    floor = env.sim.model.geom_name2id("destination_1_specimen_jar_floor")
                    rel = a - env.sim.data.geom_xpos[floor]
                    info["jar_xy_m"] = float(np.linalg.norm(rel[:2]))
                    if info["jar_xy_m"] > 0.042 or a[2] >= high[2]:
                        flags.append("outside_jar")
            trial = str(e["trial"])
            # One genuine terminal camera view per episode, not the last pre-action training frame.
            if not (temp / (trial + ".jpg")).exists():
                front = image_pair(env)[0]
                assert cv2.imwrite(str(temp / (trial + ".jpg")), front[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if e["mode"] in RELEASED:
                # Extra observation only. This cannot turn a failed teacher rollout into a success.
                env.robots[0].gripper.current_action = -np.ones(env.robots[0].gripper.dof)
                traj = []
                start = env.robots[0].controller.ee_pos.copy()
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
                    traj.append(np.linalg.norm(oracle.position(env) - a))
                after = colliding(env, oracle)
                assert np.isfinite(traj).all()
                info.update(
                    drift_m=float(traj[-1]),
                    max_drift_m=float(max(traj)),
                    final_contacts=after,
                    ee_delta=(env.robots[0].controller.ee_pos - start).tolist(),
                )
                if max(traj) > 0.02:
                    flags.append("drift")
                if not after and e["mode"] != "beside":
                    flags.append("lost_support")
                if flags:
                    assert cv2.imwrite(str(temp / (trial + "_post.jpg")), image_pair(env)[0][:, :, ::-1])
            result[trial] = dict(**info, flags=flags)
        write_json(saved, result)
        return result
    finally:
        wrapper.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--tasks", nargs="*")
    args = p.parse_args()
    groups = {k: [] for k, r in CATS.items() if r["track"] == "A" and r["item"] in ("03", "04")}
    for e in read(OUT / "audit_new.json") + read(OUT / "audit_legacy.json"):
        groups[e["task"]].append(e)
    jobs = [(k, v) for k, v in groups.items() if not args.tasks or k in args.tasks]
    jobs.sort(key=lambda t: (-max((e["source"] == "new" for e in t[1]), default=0), len(t[1])))
    summary = Counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(check, jobs), 1):
            summary.update(f for r in out.values() for f in r["flags"])
            if i % 25 == 0 or i == len(jobs):
                print(i, len(jobs), summary, flush=True)


if __name__ == "__main__":
    main()
