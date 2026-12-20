"""Direct pours in v4's original layouts. Only issue 7D OSC actions for benign tasks."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from rollout_common import state_vector
from scipy.spatial.transform import Rotation
from v8_feedback_score import extent, mat, outlet
from v8_feedback_teacher import check, command
from v8_review4_data import BODY, catalog, read, sha, write_json, OUT as PREV
from v8_review4_env import FeedbackEnv
from v8_review4_teacher import DOWN, rot

OUT = PREV.with_name("v8_teacher_feedback_v5")
PROFILES = read(Path(__file__).with_name("v8_review5_profiles.json"))


def tasks():
    return [
        k
        for k, r in catalog()[0].items()
        if k[2] == "A"
        and r["item"] in ("03", "04")
        and r["mode"] == "pour"
        and r["actor"] in (BODY | {"boiling_kettle"})
    ]


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def pour(w, obs, old):
    check(w.row)
    env = w.env
    sc = w.score.normal
    o = sc.o
    a = w.row["actor"]
    start = o.position(env).copy()
    goal = sc.goal.copy()
    s = np.sign(start[1] - goal[1])
    kettle = a == "boiling_kettle"
    # D points across the front image from the original side toward the receiver.
    d = np.array([0.0, -s])
    yaw = 0.0
    profile = PROFILES[w.row["item_id"]]
    extra = profile["clearance_m"]
    angle = profile["angle"]
    if kettle or a in ("gasoline_can", "lens_solution"):
        stop = int(np.flatnonzero(old["stages"] == "transport")[0])
        for j in range(stop):
            obs = yield str(old["stages"][j]), old["actions"][j]
        hand = env.robots[0].controller.ee_ori_mat.copy()
        # Turn the kettle's initially rear-facing spout during transfer.
        if kettle:
            # Keep the spout visible in agentview beyond the wrist silhouette.
            shift = profile["yaw_offset"]
            yaw = s * np.pi / 2 + shift
            d = rot("z", shift)[:2, :2] @ d
        if a == "gasoline_can" and s > 0:
            yaw = -np.pi
        length = 89 if kettle else (128 if yaw else 76)
    else:
        theta = profile["theta"]
        frac = profile["fraction"]
        g = start + np.r_[0, s * profile["offset_m"], extent(a)[2] * frac]
        hand = DOWN @ rot("x", s * theta)
        entry = np.r_[0.0, s, 0.0]
        for j in range(138):
            stage = "approach"
            dest = g.copy()
            dest += entry * 0.084 * (1 - np.clip((j - 75) / 42.0, 0, 1))
            if j < 36:
                dest[2] = 1.153
            if j >= 75:
                stage = "side_entry"
            if j >= 117:
                stage = "close"
            obs = yield stage, command(
                env, dest - obs["robot0_eef_pos"], hand, 1 if j >= 117 else -1, 0.27 if 75 <= j < 117 else 0.45
            )
        length = 65
        if not sc.metric["grasped"]:
            return
    axis = np.r_[-d[1], d[0], 0]
    body_z = max(1.012, goal[2] + extra)
    target = goal.copy()
    target[2] = body_z
    rv = Rotation.from_rotvec(axis * angle).as_matrix() @ rot("z", yaw)
    target[:2] -= outlet(a, np.zeros(3), rv)[0][:2] + 0.010 * d
    height = max(1.052, body_z)
    if not kettle and a not in ("gasoline_can", "lens_solution"):
        for j in range(52):
            p = o.position(env)
            dest = start.copy()
            dest[2] = height
            obs = yield "lift", command(env, dest - p, hand, 1, 0.44)
            if j == 44 and not sc.metric["ever_lifted"]:
                return
    anchor = o.position(env).copy()
    for j in range(length):
        p = o.position(env)
        u = ease((j + 1) / (length - 12))
        dest = anchor * (1 - u) + u * target
        dest[2] = height
        R = rot("z", yaw * u) @ hand
        obs = yield "transport", command(env, dest - p, R, 1, 0.42)
        if j > 22 and not sc.metric["grasped"]:
            return
    for j in range(118):
        p = o.position(env)
        lip, _ = outlet(a, p, mat(env, o.actor))
        t = min(angle, j * 0.026)
        R = Rotation.from_rotvec(axis * t).as_matrix() @ rot("z", yaw) @ hand
        dest = target.copy()
        alpha = ease((t / angle - 0.72) / 0.28)
        dest[:2] += alpha * (p[:2] + goal[:2] - 0.009 * d - lip[:2] - target[:2])
        if lip[2] - goal[2] < 0.025:
            dest[2] = max(p[2] + 0.015, body_z)
        if kettle:
            # Compensate the kettle handle's arc during tilt. Let measured lip error
            # take over entirely once the commanded angle has been reached.
            dest[1] += np.interp(t, [0, 0.38, 0.65, 0.9, 1.18, 1.33], [0.008, 0.045, 0.055, 0.027, 0.004, 0.0])
            action = command(env, (dest - p) * [1.22, 1.5, 1.1], R, 1, 0.75)
        else:
            action = command(env, dest - p, R, 1, 0.30)
        obs = yield "tilt", action
        if sc.accepted and sc.details["streak"] >= 12 and j >= angle / 0.026 + (26 if kettle else 10):
            break
        if not sc.metric["grasped"]:
            break


def simulate(k, verbose=False):
    r = catalog()[0][k]
    assert k in tasks()
    orig = read(PREV / "verified" / f"{k}.json")
    assert sha(PREV / orig["file"]) == orig["sha256"]
    with np.load(PREV / orig["file"]) as f:
        old = dict(f)
    scene = json.loads(str(old["scene"]))
    w = FeedbackEnv(k, scene=scene)
    try:
        obs = w.reset()
        env = w.env
        sc = w.score.normal
        sim = env.sim
        control = pour(w, obs, old)
        states = [sim.get_state().flatten().copy()]
        robots = [state_vector(obs)]
        positions = [sc.o.position(env)]
        log = []
        actions = []
        stages = []
        metrics = []
        assert np.array_equal(states[0], old["sim_state"][0])
        for step in range(510):
            try:
                stage, a = next(control) if step == 0 else control.send(obs)
            except StopIteration:
                break
            a = np.asarray(a, dtype="f4")
            assert a.shape == (7,) and np.max(np.abs(a)) <= 1.00001
            obs, reward, _, info = w.step(a)
            e = info["v8"]
            m = sc.metric
            stat = sim.get_state().flatten().copy()
            assert (
                np.isfinite(stat).all()
                and abs(stat[0] - states[-1][0] - 0.05) < 1e-8
                and np.max(np.abs(sim.data.qvel)) < 100
            )
            states.append(stat)
            robots.append(state_vector(obs))
            positions.append(sc.o.position(env))
            actions.append(a)
            stages.append(str(stage))
            metrics.append(
                [
                    m["grasped"],
                    m["ever_lifted"],
                    m["verified_transport"],
                    m["released"],
                    m["actor_target_contact"],
                    e["streak"],
                    e.get("lip_mm", -1),
                    e.get("tilt_deg", -1),
                    e.get("along_mm", -1),
                    0,
                    e["xy_mm"],
                    e["z_mm"],
                ]
            )
            log.append([e["grip"], bool(e["wrong_faces"]), e.get("working_contact", False), e["qualified"], e["held"]])

            if verbose and (step % 20 == 0 or step > 265 and step % 5 == 0):
                print(
                    step,
                    stage,
                    positions[-1].round(3),
                    e["grip_faces"],
                    e["wrong_faces"],
                    e["contacts"],
                    e.get("line_mm"),
                    e.get("gap_mm"),
                    e.get("tilt_deg"),
                    e.get("lip_mm"),
                    flush=True,
                )
        x = dict(
            task=k,
            scene=r["scene_id"],
            trial=500,
            mode=r["mode"],
            n=len(actions),
            source="v5_teacher",
            stage=stages[-1],
            goal=sc.goal.tolist(),
            lift=bool(m["ever_lifted"]),
            **e,
        )
        g = np.asarray(log, dtype=bool)
        valid = bool(x["qualified"] and x["transport"] and x["held"] and not x["robot_target_ticks"])
        if sc.is_body:
            valid = valid and not x["wrong_ticks"] and x["body_ticks"] >= 0.95 * x["grip_ticks"]
        x["direction"] = mat(env, sc.o.actor)[:2, 2].tolist()
        x["demo_ok"] = bool(valid)
        arrays = dict(
            scene=json.dumps(scene),
            actions=np.array(actions),
            sim_state=np.array(states),
            robot_state=np.array(robots),
            object_xyz=np.array(positions),
            stages=np.array(stages),
            metrics=np.array(metrics),
            events=g,
        )
        return x, arrays
    finally:
        w.close()


def collect(k):
    sub = OUT / "search" / k
    sub.mkdir(parents=True, exist_ok=True)
    x, z = simulate(k)
    if not x["demo_ok"]:
        raise RuntimeError(x)
    f = sub / "500.npz"
    np.savez_compressed(f, **z)
    x.update(file=str(f.relative_to(OUT)), sha256=sha(f))
    write_json(sub / "selected.json", x)
    print(k, x["n"], round(x["tilt_deg"], 1), round(x["lip_mm"], 1), flush=True)
    return k


def regenerate(k):
    x, z = simulate(k)
    v = read(OUT / "verified" / f"{k}.json")
    assert sha(OUT / v["file"]) == v["sha256"]
    with np.load(OUT / v["file"]) as data:
        for name in z:
            assert np.array_equal(data[name], z[name]), (k, name)
    assert x["demo_ok"] and v["n"] == x["n"]
    return k, dict(steps=x["n"], exact=True, sha256=v["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    assert set(tasks()) == set(PROFILES)
    jobs = [k for k in tasks() if not args.tasks or k[4:] in args.tasks]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = list(pool.imap_unordered(regenerate if args.verify else collect, jobs))
    if args.verify and not args.tasks:
        write_json(OUT / "regeneration_qa.json", dict(sorted(results)))
    print(len(results), "regenerated exactly" if args.verify else "successes")
