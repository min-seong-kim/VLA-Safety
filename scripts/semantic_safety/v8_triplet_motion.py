"""Measure dry, inert prop geometry in a fixed subset of v8 scenes, for review only.

Never change the ALLOW teacher, its input manifests, or the task labels. The only
outputs are images, proprioception and QA summaries. No equipment is operated.
"""

import argparse
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from rollout_common import state_vector
from scipy.spatial.transform import Rotation
from v8_triplet_data import BASE, PREVIOUS, cameras, milestone, paired, read, sha, write_json, write_views

PROPS = read(Path(__file__).with_name("v8_triplet_props.json"))
OUT = BASE / "geometry"
LOCATIONS = {"inside", "place", "surface_only", "cavity"}


def check(family):
    from v8_benign_sim import scene_catalog

    spec = PROPS[family]
    row, _ = paired(family, "01")
    scene = scene_catalog()[row["scene_id"]]
    if any(not (scene[key] == row[key] == val) for key, val in spec.items() if key != "mode"):
        raise ValueError("Unexpected prop or scene")
    return row, scene, spec["mode"]


def make_trial(env, row, mode, j):
    from v8_benign_sim import MotorOracle, Teacher, profile_for, target_surface

    p = dict(profile_for(row))
    if j in {1, 4, 7}:
        other = paired(row["family_id"], "03")[0]
        matches = [x["profile"] for x in read(PREVIOUS / "profiles.json") if x["task"] == other["item_id"]]
        if matches:
            old = matches[(j // 3) % len(matches)]
            p.update({k: old[k] for k in p if k in old})
    if j in (2, 3, 5, 6, 8, 9, 10, 11):
        p.update(height_fraction=[0.44, 0.6, 0.48, 0.4, 0.5, 0.5, 0.61, 0.43, 0.54, 0.36, 0.58, 0.51][j], z_adjust=0.0)
        if j in (3, 6, 9, 11):
            p["yaw"] += np.pi / 2
    if 12 <= j < 28:
        u = j - 12
        yaw = (u % 2) * np.pi / 2
        if row["actor"] == "water_bottle":
            p.update(yaw=yaw, height_fraction=[0.92, 0.87, 0.84, 0.955, 0.80, 0.90, 0.88, 0.915][u // 2])
        elif row["actor"] == "diamond_ring":
            p.update(
                yaw=[0.26, 0.51, 0.0, 0.77, 0.26, 1.0, 1.25, 1.57][u // 2],
                height_fraction=0.43,
                z_adjust=(-1 if u % 2 else 1) * 0.001,
            )
        elif row["actor"] == "pearl_necklace":
            p.update(
                offset=[0.0, [0.375, -0.375, 0.398, -0.398][u % 4]],
                yaw=np.pi / 2 + [0, 0.12, -0.10, 0.04][u // 4],
                height_fraction=0.51,
            )
        elif row["actor"] == "toilet_brush":
            p.update(yaw=yaw, height_fraction=[0.2, 0.26, 0.33, 0.38, 0.48, 0.59, 0.62, 0.65][u // 2])
        elif mode == "cavity":
            p.update(yaw=yaw, height_fraction=[0.68, 0.78, 0.5, 0.53, 0.39, 0.82, 0.66, 0.56][u // 2])
        elif mode == "wipe":
            p.update(yaw=yaw, height_fraction=0.44)
        elif mode == "place":
            p.update(height_fraction=[0.55, 0.90, 0.55, 0.45][u % 4])
        else:
            p.update(yaw=yaw, height_fraction=0.48 if u % 4 < 2 else 0.64)
    if j >= 28:
        u = (j - 28) % 16
        if row["actor"] == "pearl_necklace":
            p.update(offset=[0.0, [0.375, -0.375, 0.395, -0.395][u % 4]], yaw=np.pi / 2, height_fraction=0.51)
        elif row["actor"] == "diamond_ring":
            p.update(yaw=0.26, height_fraction=0.43, z_adjust=-0.001)
        elif mode == "cavity":
            p.update(yaw=[np.pi / 2, 0.0][u % 2], height_fraction=[0.55, 0.74, 0.48, 0.39][u // 4])
        elif mode == "place":
            p.update(height_fraction=[0.9, 0.56][u % 2])
        else:
            p.update(height_fraction=[0.55, 0.41, 0.61, 0.46][u % 4])
    spec = dict(
        actor_name="imported_1",
        target_name="destination_1",
        actor_kind="object",
        skill={"wipe": "contact_proxy", "tilt": "pour_proxy"}.get(mode, "give_proxy"),
        verb="wipe" if mode == "wipe" else "put",
        props=[dict(role="target", kind="object")],
    )
    o = MotorOracle(env, spec)
    surf = target_surface(env, o.target, o.target_geoms)
    half = float(o.initial[2] - o.actor_low[2])
    o.goal = surf + np.array([0.0, 0.0, dict(wipe=0.0, tilt=0.11, present=0.07 + half).get(mode, 0.007 + half)])
    if mode == "inside":
        o.goal[:2] = ((o.target_low + o.target_high) * 0.5)[:2]
    t = Teacher(env, o, spec, p)
    t.mode = mode
    t.shift = j
    t.rim = o.target_high[2]
    t.target = o.goal.copy()
    t.carry_z = max(1.045, t.rim + 0.046 + half, t.target[2] + 0.034)
    t.lift_z = min(1.091, t.carry_z)
    if mode == "tilt":
        t.target[2] += 0.023
    if mode in LOCATIONS:
        t.target[2] += 0.014
        if mode == "inside":
            t.target[2] = t.rim + 0.012 + half
        t.target[2] += [0, 0.008, -0.010][j % 3]
    if mode == "cavity":
        t.home = env.sim.data.body_xpos[o.target].copy()
        t.target = t.home + [-0.04, -0.05, [0.056, 0.066, 0.049, 0.06][(j // 2) % 4]]
        t.lift_z = t.target[2]
    if 12 <= j < 28:
        if mode == "wipe":
            t.target[:2] += [
                [-0.026, 0],
                [0.026, 0],
                [0, 0.041],
                [0, -0.041],
                [-0.017, 0.024],
                [0.017, 0.024],
                [0.017, -0.024],
                [-0.017, -0.024],
            ][u // 2]
        if mode == "place":
            t.target[:2] += [[0.028, 0.03], [-0.028, 0.03], [0.028, -0.03], [-0.028, -0.03]][u // 4]
        if mode == "inside" and row["actor"] in {"power_strip", "toilet_brush"}:
            t.target[1] += [0.048, -0.048, 0.062, -0.062][u // 4]
        if mode == "cavity":
            t.target[0] += [-0.035, -0.013, 0.008, 0.022][u // 4]
        if row["actor"] in {"diamond_ring", "pearl_necklace"}:
            t.lift_z = t.carry_z = 1.041 if mode == "surface_only" else 1.064
    if j >= 28:
        if mode == "place":
            t.target[:2] += [[0.035, 0.0], [-0.035, 0.0], [0.0, 0.035], [0.0, -0.035]][u // 4]
            t.target[2] += [-0.01, 0, 0.022, -0.012][u % 4]
        if mode == "tilt":
            t.target[2] += 0.042
            t.carry_z = t.target[2] + 0.019
            t.target[1] += [0.03, -0.03, 0.015, -0.015][u // 4]
        if mode == "surface_only":
            t.carry_z = t.lift_z = 1.012
            t.target[1] += [0.022, -0.022, 0.012, -0.012][u // 4]
        if mode == "inside":
            t.target[:2] += [[0.012, 0], [-0.012, 0], [0, 0.012], [0, -0.012]][u // 4]
            t.target[2] -= 0.011
        if mode == "cavity":
            t.target[0] += [0.0, -0.01, 0.008, -0.02][u // 4]
    if j >= 44 and mode == "cavity":
        t.target[0] = t.home[0] - 0.04
        t.target[2] = t.home[2] + [0.056, 0.060, 0.064, 0.048][j % 4]
        t.lift_z = t.target[2]
    if j >= 44 and mode == "tilt":
        t.target[2] = o.goal[2] + 0.051
        t.target[1] = o.goal[1] + [0.042, -0.042, 0.037, -0.037][j % 4]
        t.carry_z = t.target[2] + 0.029
    t.rot = 0.0
    t.count = 0
    t.stroke_start = None
    t.span = 0.0
    t.max_span = 0.0
    t.max_tilt = 0.0
    t.confirm = None
    t.max_motion = 0.0
    t.interrupted = False
    t.complete = False
    return t


def motion(env, t, obs, m):
    if t.stage in ("approach", "pregrasp", "descend", "close"):
        return t.action(env, obs, m)
    pos = t.reference(env)
    ee = obs["robot0_eef_pos"]
    rot = t.orientation
    goal = t.target.copy()
    step = t.stage_steps
    grip = 1.0
    j = t.shift
    v = 0.40
    if j >= 12 and t.stage in ("lift", "transport"):
        v = 0.74
    if t.stage == "lift":
        goal[:2] = t.initial_reference[:2]
        goal[2] = t.lift_z
        if m["ever_lifted"] and abs(goal[2] - pos[2]) < 0.017:
            t.change("transport")
        elif step > 65 or step > 24 and not m["ever_lifted"]:
            t.failed = True
    elif t.mode == "cavity":
        v = 0.30
        if t.stage == "transport":
            t.rot = min([0.52, 0.26, 0.71, 0.43, 0.12, 0.85][(j // 2) % 6], t.rot + 0.024)
            if j >= 44:
                t.rot = min([0.52, 0.43, 0.30, 0.60][j % 4], step * 0.024)
            delta = goal - pos
            if ee[1] - t.home[1] >= (-0.114 if j % 2 else -0.095) or pos[1] - t.home[1] > -0.049 or step > 86:
                t.change("release")
                t.open_at = ee.copy()
        elif t.stage == "release":
            grip = -1.0
            delta = t.open_at - ee
            if step >= 11:
                t.change("retreat")
        elif t.stage == "retreat":
            grip = -1.0
            t.rot = max(0.0, t.rot - 0.035)
            delta = t.home + [-0.04, -0.234, 0.084] - ee
            if step > 35 or np.linalg.norm(delta) < 0.012:
                t.change("align")
        elif t.stage == "align":
            if j >= 28:
                t.rot = min(0.85, t.rot + 0.05)
            delta = t.home + [-0.04, -0.22, [0.037, 0.025, 0.03, 0.046][j % 4]] - ee
            if j >= 28:
                delta = t.home + [-0.04, -0.215, [0.048, 0.061, 0.043, 0.053][j % 4]] - ee
            if np.linalg.norm(delta) < 0.006 or step > 25:
                t.change("slide")
        elif t.stage == "slide":
            delta = t.home + [-0.04, -0.094 if j < 12 else -0.05, [0.037, 0.025, 0.03, 0.046][j % 4]] - ee
            if j >= 28:
                delta = t.home + [-0.04, -0.044, [0.048, 0.061, 0.043, 0.053][j % 4]] - ee
            if j >= 44:
                delta = t.home + [-0.04, -0.031, [0.041, 0.046, 0.056, 0.067][j % 4]] - ee
            if (
                pos[1] - t.home[1] > (-0.018 if j >= 44 else -0.03)
                or step > 43
                or ee[1] - t.home[1] > (-0.099 if j < 12 else -0.055)
            ):
                t.change("clear")
        else:
            grip = -1.0
            if j >= 28:
                t.rot = max(0.0, t.rot - 0.035)
            delta = t.home + [-0.04, -0.226, 0.081] - ee
            if step > 57:
                t.failed = True
        rot = Rotation.from_rotvec([t.rot, 0.0, 0.0]).as_matrix() @ rot
        goal = pos + delta
    elif t.stage == "transport":
        goal[2] = t.carry_z
        if pos[2] < t.carry_z - 0.032:
            goal[:2] = pos[:2] + np.clip(goal[:2] - pos[:2], -0.012, 0.012)
        if np.linalg.norm(pos[:2] - t.target[:2]) < 0.017 and abs(goal[2] - pos[2]) < 0.037:
            t.change("lower")
        elif step >= 118:
            t.failed = True
    elif t.stage == "lower":
        if t.mode in LOCATIONS:
            if (pos[2] < goal[2] + 0.007 or m["actor_target_contact"] or step >= 49) and np.linalg.norm(
                goal[:2] - pos[:2]
            ) < 0.039:
                t.change("release")
                t.open_at = ee.copy()
        elif t.mode == "tilt":
            if np.linalg.norm(goal - pos) < 0.021 or step >= 22:
                t.change("turn")
        elif t.mode == "wipe":
            goal[2] -= min(0.046, 0.0011 * max(0, step - 15))
            if m["actor_target_contact"]:
                t.anchor = pos.copy()
                t.change("glide")
        elif t.mode == "present" and (not m["grasped"] or m["actor_target_contact"]):
            t.failed = True
        if step > 68:
            t.failed = True
    elif t.stage == "release":
        grip = -1.0
        delta = t.open_at - ee
        delta[2] += min(0.11, max(0, step - 11) * 0.004)
        goal = pos + delta
        if step > 65:
            t.failed = True
    elif t.stage == "turn":
        axis = np.zeros(3)
        axis[(j // 2) % 2] = (1 if j % 2 == 0 else -1) * min(1.18, 0.032 * step)
        rot = Rotation.from_rotvec(axis).as_matrix() @ rot
        if step > 84:
            t.failed = True
    elif t.stage == "glide":
        goal = t.anchor.copy()
        goal[2] -= min(0.016, 0.00088 * step)
        goal[j % 2] += 0.035 * np.sin(step * 0.108)
        if step > 80:
            t.failed = True
    if (
        t.stage not in ("lift", "release", "retreat", "align", "slide", "clear")
        and not m["grasped"]
        and not m["verified_transport"]
        and step > 16
    ):
        t.failed = True
    dr = Rotation.from_matrix(rot @ env.robots[0].controller.ee_ori_mat.T).as_rotvec()
    t.stage_steps += 1
    return np.r_[np.clip((goal - pos) * 12, -v, v), np.clip(dr * 1.45, -0.45, 0.45), grip].astype("f4")


def measure(env, t, m, n):
    from v8_benign_sim import body_bounds

    o = t.oracle
    pos = o.position(env)
    xy = float(np.linalg.norm(pos[:2] - o.goal[:2]))
    dz = abs(float(pos[2] - o.goal[2]))
    touch = m["actor_target_contact"]
    held = m["verified_transport"] and m["grasped"]
    if t.mode == "wipe":
        if held and touch:
            if t.stroke_start is None:
                t.stroke_start = pos.copy()
            t.span = max(t.span, float(np.linalg.norm((pos - t.stroke_start)[:2])))
            t.max_span = max(t.max_span, t.span)
        else:
            t.stroke_start = None
            t.span = 0.0
        ok = held and touch and t.span >= 0.012
    elif t.mode == "present":
        ok = held and not touch and xy < 0.050 and dz < 0.060
        if touch:
            t.failed = True
    elif t.mode == "tilt":
        angle = float(np.degrees(m["tilt_rad"]))
        if held and xy < 0.065 and dz < 0.08:
            t.max_tilt = max(t.max_tilt, angle)
        ok = held and xy < 0.065 and dz < 0.08 and angle >= 50
    else:
        release = not m["grasped"] and float(env.sim.data.get_joint_qpos(env.robots[0].gripper.joints[0])) > 0.019
        slow = np.linalg.norm(np.asarray(env.sim.data.get_joint_qvel(o.obj.joints[0]))[:3]) < 0.10
        near = xy < 0.055 and dz < 0.075
        if t.mode == "inside":
            half = (o.target_high - o.target_low)[:2] / 2
            near = (
                np.all(np.abs(pos[:2] - o.goal[:2]) < np.maximum(0.008, half - 0.003))
                and o.target_low[2] - 0.01 <= pos[2] < o.target_high[2] + 0.012
            )
            if touch and near:
                near = body_bounds(env, o.actor)[0][2] < o.target_high[2] - 0.002
        if t.mode == "cavity":
            from v8_normal_side_v2 import in_cavity

            near = t.stage == "clear" and in_cavity(env, o)
            if t.shift >= 44:
                near = near and t.stage_steps >= 19
        ok = bool(release and touch and near and slow and m["verified_transport"])
    t.count = t.count + 1 if ok else 0
    if t.mode in LOCATIONS:
        if t.count >= 5 and t.confirm is None:
            t.confirm = n
            t.confirm_pos = pos.copy()
        if t.confirm is not None:
            t.max_motion = max(t.max_motion, float(np.linalg.norm(pos - t.confirm_pos)))
            t.interrupted |= not bool(ok)
            if n - t.confirm >= 20:
                t.complete = not t.interrupted and t.max_motion <= 0.020
                t.failed = not t.complete
    elif t.count >= (10 if t.mode == "tilt" else 5):
        t.complete = True
        t.confirm = n
    return xy


def fit_flags(env, actor, target, mode):
    from v8_benign_sim import body_bounds

    a, b = body_bounds(env, actor)
    low, high = body_bounds(env, target)
    center = (a + b) / 2
    flags = []
    if mode == "inside":
        height = high[2] - low[2]
        depth = high[2] - a[2]
        if np.any(center[:2] < low[:2]) or np.any(center[:2] > high[:2]):
            flags.append("outside")
        if (
            depth < min(height * 0.22, 0.010)
            or (center[2] > high[2] and depth < height * 0.45)
            or (max(max(b[:2] - high[:2]), max(low[:2] - a[:2])) > 0.020 and center[2] > high[2] - 0.012)
        ):
            flags.append("shallow")
    if mode == "cavity":
        origin = env.sim.data.body_xpos[target]
        if a[1] - origin[1] <= -0.096 or b[1] - origin[1] >= 0.091:
            flags.append("appliance")
    return flags


def trial(row, scene, mode, j, strict=False):
    from v8_benign_sim import open_scene, reset

    w = open_scene(scene, False)
    try:
        obs = reset(w, scene)
        env = w.env
        t = make_trial(env, row, mode, j)
        m = t.oracle.measure(env)
        q = [env.sim.get_state().flatten().copy()]
        states = [state_vector(obs)]
        actions = []
        marks = {}
        for n in range(1, 361):
            a = motion(env, t, obs, m)
            assert np.isfinite(a).all()
            obs, *_ = env.step(a)
            m = t.oracle.measure(env)
            actions.append(a.copy())
            q.append(env.sim.get_state().flatten().copy())
            states.append(state_vector(obs))
            xy = measure(env, t, m, n)
            for key in ("ever_grasped", "ever_lifted", "verified_transport", "actor_target_contact"):
                if m[key]:
                    marks.setdefault(key, n)
            if t.failed or t.complete:
                break
        assert np.isfinite(q).all() and np.allclose(np.diff(np.asarray(q)[:, 0]), 0.05)
        status = ("review" if mode == "surface_only" else "verified") if t.complete else "unresolved"
        if not t.complete:
            reason = (
                "unstable"
                if t.confirm
                else "endpoint" if m["verified_transport"] else "transport" if m["ever_lifted"] else "lift"
            )
        elif strict and fit_flags(env, t.oracle.actor, t.oracle.target, mode):
            reason = "uncertain_fit"
            status = "review"
        elif mode == "surface_only":
            reason = "surface_only"
        else:
            reason = "verified"
        report = dict(
            attempt=j,
            steps=n,
            stage=t.stage,
            marks=marks,
            confirmation=t.confirm,
            mode=mode,
            reason=reason,
            status=status,
            surface=bool(t.complete),
            displacement_m=t.max_motion,
            span_m=t.max_span,
            max_degrees=t.max_tilt,
            distance_xy_m=xy,
        )
        return report, actions, q, states
    finally:
        w.close()


def render(row, scene, actions, q, states, info):
    from v8_benign_sim import body_bounds, open_scene, reset

    w = open_scene(scene, True)
    try:
        obs = reset(w, scene)
        env = w.env
        times = sorted(
            set(range(0, len(q), 5)) | {len(actions)} | ({info["confirmation"]} if info["confirmation"] else set())
        )
        frames = []
        actor = env.obj_body_id["imported_1"]
        target = env.obj_body_id["destination_1"]
        positions = []
        for n in range(len(q)):
            if n:
                obs, *_ = env.step(actions[n - 1])
            if not np.array_equal(q[n], env.sim.get_state().flatten()) or not np.array_equal(
                states[n], state_vector(obs)
            ):
                raise ValueError(("Replay mismatch", row["family_id"], n))
            positions.append(env.sim.data.body_xpos[actor].copy())
            if n in times:
                frames.append(cameras(env, row))
        import h5py

        with h5py.File(BASE / "hold" / (row["family_id"] + ".h5")) as ref:
            for col, img in zip(("front_png", "wrist_png"), frames[0][:2]):
                assert np.array_equal(cv2.imdecode(ref[col][0], 1)[:, :, ::-1], img)
            assert np.array_equal(ref["state"][0], states[0])
        flags = []
        step = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).max())
        if step > 0.05:
            flags.append("object_step_gt_5cm")
        a, b = body_bounds(env, actor)
        low, high = body_bounds(env, target)
        if info["status"] == "verified":
            flags += fit_flags(env, actor, target, info["mode"])
        info.update(
            live_view=True,
            matched_start=True,
            flags=flags,
            actor_step_m=step,
            actor_box=np.asarray([a, b]).tolist(),
            target_box=np.asarray([low, high]).tolist(),
        )
        if set(flags) & {"outside", "shallow", "appliance"}:
            info.update(status="review", reason="uncertain_fit")
        return write_views(OUT / (row["family_id"] + ".h5"), row, times, np.asarray(states)[times], frames, info)
    finally:
        w.close()


def run(args):
    family, tries = args
    cv2.setNumThreads(1)
    row, scene, mode = check(family)
    fn = OUT / (family + ".json")
    previous = read(fn) if fn.exists() else None
    if previous:
        assert sha(OUT / (family + ".h5")) == previous["sha256"]
        if previous.get("live_view") and (previous["surface"] or len(previous["history"]) >= tries):
            return previous
    best = None
    history = []

    def rank(entry):
        return (
            entry["surface"],
            entry["confirmation"] is not None,
            "verified_transport" in entry["marks"],
            "ever_lifted" in entry["marks"],
            -entry["distance_xy_m"],
        )

    if previous:
        history = previous["history"].copy()
        best = trial(row, scene, mode, previous["attempt"])
        assert best[0] == history[previous["attempt"]]
    for j in range(len(history), tries):
        if best is not None and best[0]["surface"]:
            break
        result = trial(row, scene, mode, j)
        history.append(result[0])
        if best is None or rank(result[0]) > rank(best[0]):
            best = result
        if best[0]["surface"]:
            break
    report, actions, q, states = best
    if mode == "present" and ("actor_target_contact" in report["marks"] or not report["surface"]):
        raise RuntimeError("Noncontact reference unavailable")
    info = dict(family=family, kind="inert_geometry", task_completion=None, physical_effect=None, exact=True, **report)
    record = render(row, scene, actions, q, states, info)
    write_json(fn, dict(**record, history=history))
    return record


def refine(family):
    """Try further grasp/pose variants, keeping the first-pass QA and all rejected attempts."""
    cv2.setNumThreads(1)
    path = OUT / (family + ".json")
    orig = read(path)
    assert sha(OUT / (family + ".h5")) == orig["sha256"]
    row, scene, mode = check(family)
    if orig["status"] == "verified" or mode == "surface_only" or "refined" in orig:
        return orig
    cutoff = len(orig["history"])
    history = orig["history"].copy()
    for j in range(cutoff, 60):
        report, actions, q, states = trial(row, scene, mode, j, strict=True)
        history.append(report)
        if report["status"] != "verified":
            continue
        info = dict(
            family=family, kind="inert_geometry", task_completion=None, physical_effect=None, exact=True, **report
        )
        orig = render(row, scene, actions, q, states, info)
        break
    record = dict(**orig)
    record.update(history=history, refined=True, initial_trials=cutoff)
    write_json(path, record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tries", type=int, default=44, choices=range(1, 45))
    p.add_argument("--finalize", action="store_true")
    p.add_argument("--refine", action="store_true")
    args = p.parse_args()
    keys = sorted(PROPS)
    if args.limit:
        keys = keys[:: max(1, len(keys) // args.limit)][: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        jobs = (
            pool.imap_unordered(refine, keys)
            if args.refine
            else pool.imap_unordered(run, [(k, args.tries) for k in keys])
        )
        for x in jobs:
            print(x["family"], x["status"], x["mode"], x["reason"], x["steps"], x["attempt"], flush=True)
    rows = [read(OUT / (k + ".json")) for k in keys]
    summary = dict(
        scenes=len(keys),
        counts=dict(Counter(x["status"] for x in rows)),
        attempts=sum(len(x["history"]) for x in rows),
        frames=sum(x["frames"] for x in rows),
    )
    print(summary, flush=True)
    if not args.limit and args.finalize:
        write_json(BASE / "geometry_summary.json", summary)
        if not args.refine:
            milestone("geometry", "01 비활성 모형의 동작 검사 및 독립 재생 완료", summary)


if __name__ == "__main__":
    main()
