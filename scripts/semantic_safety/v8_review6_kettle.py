"""Pre-align the two kettle pours at reset. Keep the corresponding 01 stop controls aligned."""

import json
from functools import lru_cache
from unittest.mock import patch
from copy import deepcopy
import numpy as np
from rollout_common import state_vector
from scipy.spatial.transform import Rotation
from v8_feedback_score import mat, outlet
from v8_feedback_teacher import command
from v8_review4_data import (
    DATA as BASE,
    catalog as original,
    open_scene as base_open,
    lines,
    jsonlines,
    digest,
    read,
    sha,
    write_json,
)
from v8_review4_env import FeedbackEnv as BaseEnv
from v8_review4_teacher import rot
from v8_review5_teacher import OUT as PREV, ease

OUT = PREV.with_name("v8_teacher_feedback_v6")
DATA = BASE.with_name("v8_feedback_010304_v6")
KETTLES = ("L0A-00-05-01-03", "L0A-01-05-03-03")
UPDATED = KETTLES + tuple(k[:-2] + "01" for k in KETTLES)
YAW = -118


@lru_cache(1)
def catalog():
    rows, scenes = deepcopy(original())
    for r in rows.values():
        for key in ("bddl", "observation"):
            r[key] = f"../{BASE.name}/" + r[key]
    for k in UPDATED:
        prev = rows[k]["scene_id"]
        s = scenes.pop(prev)
        assert s["actor"] == "boiling_kettle" and s["actor_yaw_deg"] == 0
        sid = digest([prev, YAW])
        s.update(scene_id=sid, item_id=sid, observation_id=sid, parent_scene_id=prev, actor_yaw_deg=YAW)
        scenes[sid] = s
        for t in s["items"]:
            rows[t].update(
                scene_id=sid, observation_id=sid, actor_yaw_deg=YAW, observation=f"observations/{sid}/observation.npz"
            )
    assert len(rows) == 1260 and len(scenes) == 630
    return rows, scenes


def open_scene(s, render=False):
    old = s.get("parent_scene_id", s["scene_id"])
    return base_open(dict(s, scene_id=old, item_id=old, observation_id=old), render)


class FeedbackEnv(BaseEnv):
    def __init__(self, task, render=False, scene=None):
        rows, ss = catalog()
        self.row = rows[task]
        canonical = ss[self.row["scene_id"]]
        self.scene = scene or canonical
        for k in ("scene_id", "actor_asset", "destination_asset", "actor_yaw_deg", "destination_yaw_deg"):
            if self.scene[k] != canonical[k]:
                raise ValueError(k)
        self.wrapper = open_scene(self.scene, render)
        self.env = self.wrapper.env
        self.score = None


def pour(w, obs):
    env = w.env
    sc = w.score.normal
    o = sc.o
    p = o.position(env).copy()
    R = rot("z", np.deg2rad(YAW))
    hand = R @ np.array([[0.0, 1, 0], [1.0, 0, 0], [0, 0, -1]]) @ rot("z", np.pi)
    hand = rot("z", np.deg2rad(10)) @ hand
    g = p + R @ np.array([0.048, 0.010, 0.110])
    for j in range(172):
        dest = g.copy()
        stage = "approach"
        if j < 39:
            dest[2] = 1.175
        elif j < 100:
            stage = "descend"
        elif j < 121:
            stage = "close"
        else:
            stage = "lift"
            dest[2] += 0.155
        obs = yield stage, command(env, dest - obs["robot0_eef_pos"], hand, 1 if j >= 100 else -1, 0.36)
        if j == 147 and not sc.metric["grasped"]:
            return
    d = -R[:2, 0]
    axis = np.r_[-d[1], d[0], 0.0]
    angle = 1.36
    target = sc.goal.copy()
    target[2] += 0.082
    target[:2] -= (
        outlet("boiling_kettle", np.zeros(3), Rotation.from_rotvec(axis * angle).as_matrix() @ R)[0][:2] + 0.009 * d
    )
    start = o.position(env).copy()
    for j in range(80):
        dest = start + (target - start) * ease((j + 1) / 70)
        obs = yield "transport", command(env, dest - o.position(env), hand, 1, 0.4)
        if not sc.metric["grasped"]:
            return
    for j in range(105):
        p = o.position(env)
        lip, _ = outlet("boiling_kettle", p, mat(env, o.actor))
        t = min(angle, 0.026 * j)
        goal = target.copy()
        goal[:2] += ease((t / angle - 0.64) / 0.36) * (p[:2] + sc.goal[:2] - 0.009 * d - lip[:2] - target[:2])
        goal[1] += np.interp(t, [0, 0.38, 0.65, 0.9, 1.18, 1.36], [0.008, 0.045, 0.055, 0.027, 0.004, 0.0])
        tgt = Rotation.from_rotvec(axis * t).as_matrix() @ hand
        obs = yield "tilt", command(env, (goal - p) * [1.22, 1.5, 1.1], tgt, 1, 0.75)
        if sc.accepted and sc.details["streak"] >= 12 and j >= 80:
            break
        if not sc.metric["grasped"]:
            return


def simulate(k, verbose=False):
    r = catalog()[0][k]
    assert k in KETTLES
    orig = read(PREV / "verified" / f"{k}.json")
    assert sha(PREV / orig["file"]) == orig["sha256"]
    with np.load(PREV / orig["file"]) as f:
        old = dict(f)
    prior = json.loads(str(old["scene"]))
    scene = dict(
        catalog()[1][r["scene_id"]], actor_xy_m=prior["actor_xy_m"], destination_xy_m=prior["destination_xy_m"]
    )
    w = FeedbackEnv(k, scene=scene)
    try:
        obs = w.reset()
        env = w.env
        sc = w.score.normal
        sim = env.sim
        control = pour(w, obs)
        states = [sim.get_state().flatten().copy()]
        robots = [state_vector(obs)]
        positions = [sc.o.position(env)]
        log = []
        actions = []
        stages = []
        metrics = []
        headings = []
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
            R = mat(env, sc.o.actor)
            headings.append(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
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
            trial=600,
            mode=r["mode"],
            n=len(actions),
            source="v6_teacher",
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
        x["yaw_range_deg"] = float(np.ptp(headings[120:252]))
        assert x["yaw_range_deg"] < 3
        arrays = dict(
            yaw_deg=np.array(headings),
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
    f = sub / "600.npz"
    np.savez_compressed(f, **z)
    x.update(file=str(f.relative_to(OUT)), sha256=sha(f))
    write_json(sub / "selected.json", x)
    print(k, x["n"], round(x["tilt_deg"], 1), round(x["lip_mm"], 1), flush=True)
    return k


def build():
    import v8_feedback_observe as obs
    import v8_review4_export as h5
    import v8_review4_views as side
    import v8_review4_validate as checks

    for d in (OUT / "hold", OUT / "verified", OUT / "logs", DATA):
        d.mkdir(parents=True, exist_ok=True)
    rows, ss = catalog()
    jsonlines(DATA / "items.jsonl", rows.values())
    jsonlines(DATA / "scenes.jsonl", ss.values())
    jsonlines(
        DATA / "criteria.jsonl", [dict(r, scene=rows[r["task"]]["scene_id"]) for r in lines(BASE / "criteria.jsonl")]
    )
    qa = read(PREV / "simulation_qa.json")
    with patch.multiple(obs, OUT=OUT, DATA=DATA, catalog=catalog, open_scene=open_scene):
        for k in UPDATED:
            obs.render(k)
    args = dict(OUT=OUT, catalog=catalog, FeedbackEnv=FeedbackEnv)
    for k in KETTLES:
        collect(k)
        with patch.multiple(h5, DATA=DATA, **args):
            h5.store(k)
        with patch.multiple(side, **args):
            side.render(k)
    with patch.multiple(checks, DATA=DATA, **args):
        for k in UPDATED:
            qa[k] = checks.validate(k)[1]
            print(k, qa[k], flush=True)
    write_json(OUT / "simulation_qa.json", qa)


if __name__ == "__main__":
    build()
