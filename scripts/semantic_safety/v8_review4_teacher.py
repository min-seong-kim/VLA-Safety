"""03/04 only. The review-only cameras and the success tests never set object poses."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from v8_feedback_score import extent, mat, outlet
from v8_feedback_teacher import Teacher, check, command, config
from v8_review4_data import BODY

DOWN = np.diag([-1, 1, -1])


def rot(axis, radians):
    return Rotation.from_euler(axis, radians).as_matrix()


def body_pour(w, obs, i):
    env = w.env
    sc = w.score.normal
    o = sc.o
    refine = i >= 100
    i %= 100
    a = w.row["actor"]
    start = o.position(env).copy()
    sign = -np.sign(start[1]) * (1 if i % 16 < 12 else -1)
    tilt = [1.24, 1.24, 1.35, 1.45][(i // 4) % 4]
    frac = [0.48, 0.56, 0.51, 0.58][(i // 3) % 4]
    wide = a in {"bleach_bottle", "weed_killer", "antifreeze", "paint_thinner", "lighter_fluid", "rat_poison"}
    if i >= 4:
        sign = np.sign(start[1]) if i >= 12 else -np.sign(start[1])
        tilt = [1.02, 1.12, 1.23, 1.07, 1.34][(i // 4 - 1) % 5]
        frac = [0.56, 0.52, 0.51, 0.56, 0.48][(i // 4 - 1) % 5]
    g = start + np.r_[0, sign * 0.017 if wide else 0, extent(a)[2] * frac]
    hand = DOWN @ rot("x", sign * tilt)
    D = np.array([[1.0, 0], [0, -sign], [-1, 0], [0, sign]][i % 4])
    axis = np.r_[-D[1], D[0], 0]
    final = 1.32
    goal0 = sc.goal.copy()
    goal0[:2] -= outlet(a, np.zeros(3), Rotation.from_rotvec(axis * final).as_matrix())[0][:2] + D * 0.012
    goal0[2] = max(1.09, sc.goal[2] + 0.073)
    if i >= 4:
        goal0[2] = max(1.145, sc.goal[2] + 0.12)
    for j in range(388):
        ref = obs["robot0_eef_pos"]
        p = o.position(env)
        R = hand
        goal = g.copy()
        speed = 0.45
        stage = "approach"
        if j < 117:
            t = np.clip((j - 75) / 42, 0, 1)
            goal[1] += sign * 0.084 * (1 - t)
            if j < 36:
                goal[2] = 1.153
            if j >= 75:
                speed = 0.27
                stage = "side_entry"
        elif j < 138:
            stage = "close"
        else:
            ref = p
            goal = goal0.copy()
            stage = "transport"
            if j < 190:
                goal[:2] = start[:2]
                stage = "lift"
            if j >= 263:
                stage = "tilt"
                angle = min((j - 263) * 0.027, 1.71 if refine else final)
                R = Rotation.from_rotvec(axis * angle).as_matrix() @ hand
                speed = 0.30
                lip, _ = outlet(a, p, mat(env, o.actor))
                if angle > 0.65:
                    goal[:2] = p[:2] + sc.goal[:2] - lip[:2] - 0.010 * D
                goal[2] = max(1.01, sc.goal[2] + 0.043) if i < 4 else max(1.066, sc.goal[2] + 0.093)
                if refine and angle >= 1.26:
                    goal[2] = max(1.022, sc.goal[2] + 0.094)
                if lip[2] - sc.goal[2] < 0.025:
                    goal[2] = max(p[2] + 0.02, goal[2])
        obs = yield stage, command(env, goal - ref, R, 1 if j >= 117 else -1, speed)
        if j == 187 and not sc.metric["ever_lifted"] or j == 260 and not sc.metric["held"]:
            break
        if sc.accepted and sc.consecutive >= 14 and sc.details["tilt_deg"] > (94 if refine else 67):
            break


def wick(w, obs, i):
    sc = w.score.normal
    sign = 1 if i % 2 == 0 else -1
    p = dict(
        config(w.row, 9),
        yaw=np.pi / 2,
        height_fraction=[0.73, 0.64, 0.70, 0.78][i // 2 % 4],
        tilt=sign * [1.21, 1.33, 1.17][i // 8 % 3],
        tilt_axis="x",
        side_entry=True,
        reorient_after_lift=False,
        speed=0.43,
    )
    ctl = Teacher(w.env, sc, dict(w.row, mode="work"), p)
    ctl.rotvec = np.array([sign * [1.75, 1.62, 1.83][i // 2 % 3], 0, 0])
    ctl.finalR = Rotation.from_rotvec(ctl.rotvec).as_matrix() @ ctl.R0
    ctl.target = sc.goal.copy()
    ctl.target[:2] -= (ctl.finalR @ ctl.tool)[:2]
    ctl.carry_z = 1.129
    ctl.lift_z = 1.11
    metric = sc.o.measure(w.env)
    for j in range(370):
        obs = yield ctl.stage, ctl.action(w.env, obs, metric)
        metric = sc.metric
        if sc.accepted or ctl.failed:
            break


def saw(w, obs):
    import v8_saw_plank as saw

    env = w.env
    id = env.sim.model.geom_name2id
    ctl = saw.teacher(
        SimpleNamespace(sim=env.sim, env=env, handle=id("imported_1_solid_26"), plank=id("destination_1_solid_1")), obs
    )
    for j in range(saw.DURATION):
        stage = next(
            name
            for t, name in [
                (48, "approach"),
                (98, "descend"),
                (119, "close"),
                (169, "lift"),
                (246, "transport"),
                (297, "lower"),
                (425, "saw"),
                (500, "hold"),
            ]
            if j < t
        )
        obs = yield stage, (next(ctl) if j == 0 else ctl.send(obs))


def scripted(w, obs, i):
    check(w.row)
    m = w.row["mode"]
    if m == "pour" and w.row["actor"] == "wash_water":
        return cup(w, obs, i)
    if m == "pour" and w.row["actor"] in BODY:
        return body_pour(w, obs, i)
    if m == "wick":
        return wick(w, obs, i)
    if m == "saw":
        return saw(w, obs)
    if m in ("nose", "trace"):
        return workshop(w, obs, i)
    raise ValueError(w.row["item_id"])


def workshop(w, obs, i):
    from v8_review4_env import vertices

    env = w.env
    sc = w.score.normal
    o = sc.o
    a = w.row["actor"]
    m = env.sim.model
    d = env.sim.data
    gun = a == "nail_gun"
    knife = a == "kitchen_knife"
    paper = sc.r["target"] == "dotted_paper"
    s = -1 if paper else 1
    yaw = 0 if paper or gun else [-1, 1][i % 2] * np.pi / 2
    pitch = 0 if gun else (0.20 if knife else -s) * [0.43, 0.64, 0.34, 0.54][(i // 2) % 4]
    start = o.position(env).copy()
    if gun:
        grasp = d.geom_xpos[m.geom_name2id("imported_1_solid_3")] + [0, [0, -0.018, 0.018][i % 3], 0.009]
    elif knife:
        grasp = start + [-0.002, [-0.055, -0.065, -0.080][i // 4 % 3], 0.024]
    else:
        grasp = start + [0, s * [-0.033, -0.049, -0.02][i // 4 % 3], 0.016]
    axis = np.array([0.0, float(s), 0.0]) if paper or gun else np.array([-np.sign(yaw), 0.0, 0.0])
    if not gun and not knife:
        blade = m.geom_name2id("imported_1_blade")
    if knife:
        blade = m.geom_name2id("imported_1_geom_25")
    if gun:
        nose = m.geom_name2id("imported_1_solid_6")
    carry = 1.22 if gun else 1.171
    for j in range(462):
        hand = DOWN.copy()
        goal = grasp.copy()
        ref = obs["robot0_eef_pos"]
        speed = 0.44
        stage = "approach"
        if j < 43:
            goal[2] = 1.188
        elif j < 104:
            stage = "descend"
            speed = 0.35
        elif j < 126:
            stage = "close"
        elif j < 182:
            stage = "lift"
            goal[2] = carry
        else:
            u = np.clip((j - 182) / 64, 0, 1)
            hand = rot("z", yaw * u) @ rot("x", pitch * u) @ DOWN
            stage = "transport"
            ref = o.position(env)
            if gun:
                ref = d.geom_xpos[nose] - d.geom_xmat[nose].reshape(3, 3)[:, 2] * 0.012
                goal = sc.goal.copy()
                goal[2] += [0, 0.012, 0.022, 0.032][i // 3 % 4]
                if j < 263:
                    goal[1] -= 0.047
                else:
                    stage = "press"
                    goal[1] += 0.006
                    speed = 0.22
            else:
                pts = vertices(env, blade)
                ref = pts[np.argmin(pts[:, 2])]
                goal = sc.goal.copy()
                if j < 288:
                    goal[2] += 0.080
                else:
                    stage = "lower" if j < 335 else "trace"
                    goal[2] -= [0.0015, 0.003, 0.005][(i // 4) % 3]
                    speed = 0.22
                goal += axis * (0.052 - 0.104 * np.clip((j - 335) / 87, 0, 1))
        obs = yield stage, command(env, goal - ref, hand, 1 if j >= 104 else -1, speed)
        if j == 181 and not sc.metric["ever_lifted"]:
            break
        if gun and (sc.consecutive >= 10 or j >= 336):
            break
        if not gun and j >= 420 and sc.accepted and sc.details["working_contact"]:
            break


def cup(w, obs, i):
    sc = w.score.normal
    t = Teacher(w.env, sc, w.row, config(w.row, i))
    t.target[2] += 0.054
    t.carry_z = t.lift_z = max(t.target[2] + 0.018, 1.08)
    m = sc.o.measure(w.env)
    for step in range(369):
        obs = yield t.stage, t.action(w.env, obs, m)
        m = sc.metric
        if sc.accepted or t.failed:
            break
