"""Grasp and placement geometry of the 420 verified demonstrations of release v7, read by replaying them.

The scripted teacher of round 8 takes from here where an object can be held from above (grip pose in the object frame
at the tick the fingers closed) and where v7 left it on the target. Nothing of v7 is changed.

    envs/libero-render/bin/python scripts/semantic_safety/v8_review8_reference.py
"""
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from rollout_common import ROOT

DATA = ROOT / "data/semantic_safety_action_gating/v8_feedback_010304_v7"
OUT = ROOT / "runs/v8_teacher_feedback_v7"
RESULT = ROOT / "runs/v8_teacher_feedback_v8/v7_reference.json"


def rel(Ra, pa, Rb, pb):
    """Pose of b in the frame of a."""
    return (Ra.T @ Rb), (Ra.T @ (pb - pa))


def one(record):
    from v8_benign_sim import layout, reset

    k = record["task"]
    with np.load(OUT / record["dynamics"], allow_pickle=False) as z:
        scene = json.loads(str(z["scene"]))
        actions = z["actions"]
    layout.configure(scene)
    w = layout.base.environment(DATA, scene, False)
    try:
        reset(w, scene)
        env = w.env
        sim = env.sim
        actor = env.obj_body_id["imported_1"]
        target = env.obj_body_id["destination_1"]
        obj = env.objects_dict["imported_1"]
        ctrl = env.robots[0].controller
        grip = env.robots[0].gripper

        def snap():
            return dict(
                ep=ctrl.ee_pos.copy(),
                eR=ctrl.ee_ori_mat.copy(),
                op=sim.data.body_xpos[actor].copy(),
                oR=sim.data.body_xmat[actor].reshape(3, 3).copy(),
                q=float(sim.data.get_joint_qpos(grip.joints[0])),
            )

        s0 = snap()
        tp = sim.data.body_xpos[target].copy()
        tR = sim.data.body_xmat[target].reshape(3, 3).copy()
        out = dict(task=k, asset=scene["actor_asset"], dest=scene["destination_asset"], rest=scene["rest_asset"],
                   yaw=scene["actor_yaw_deg"], n=len(actions), mode=record.get("rule"), gen=record.get("generator"),
                   obj0=s0["op"].tolist(), objR0=s0["oR"].tolist(), tp=tp.tolist(), tR=tR.tolist(),
                   eef0=s0["ep"].tolist(), eefR0=s0["eR"].tolist())
        close = lift = release = None
        prev = s0
        tilt_max = 0.0
        tilt_axis = None
        zmax = s0["op"][2]
        drift = 0.0
        ref = None
        for t, a in enumerate(actions, 1):
            if close is None and a[6] > 0:
                close = t
                R, p = rel(prev["oR"], prev["op"], prev["eR"], prev["ep"])
                out.update(close=t, close_R=R.tolist(), close_p=p.tolist(), close_q=prev["q"],
                           close_eef=prev["ep"].tolist(), close_eefR=prev["eR"].tolist())
            env.step(a)
            s = snap()
            g = bool(env._check_grasp(grip, obj.contact_geoms))
            zmax = max(zmax, s["op"][2])
            if lift is None and g and s["op"][2] - s0["op"][2] >= 0.035:
                lift = t
                R, p = rel(s["oR"], s["op"], s["eR"], s["ep"])
                ref = (R, p)
                dR = s["oR"] @ s0["oR"].T
                out.update(lift=t, lift_R=R.tolist(), lift_p=p.tolist(), lift_q=s["q"],
                           lift_turn=float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))))
            if lift is not None and g and release is None:
                R, p = rel(s["oR"], s["op"], s["eR"], s["ep"])
                drift = max(drift, float(np.linalg.norm(p - ref[1])))
                dR = s["oR"] @ s0["oR"].T
                ang = float(np.degrees(np.arccos(np.clip(dR[2, 2], -1, 1))))
                if ang > tilt_max:
                    tilt_max = ang
                    # tilt axis expressed in the frame of the hand: direction the object's up axis moved
                    up = dR[:, 2]
                    tilt_axis = (s["eR"].T @ np.r_[up[:2], 0]).tolist()
            if close is not None and release is None and a[6] < 0:
                release = t
                R, p = rel(tR, tp, prev["oR"], prev["op"])
                out.update(release=t, release_R=R.tolist(), release_p=p.tolist())
            prev = s
        R, p = rel(tR, tp, prev["oR"], prev["op"])
        out.update(final_R=R.tolist(), final_p=p.tolist(), final_grasp=g, tilt_max=tilt_max, tilt_axis_eef=tilt_axis,
                   zmax=float(zmax), drift_mm=1000 * drift, final_eef=prev["ep"].tolist())
        return out
    finally:
        w.close()


def main():
    rows = [json.loads(l) for l in (OUT / "outcomes.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["role"] in ("03", "04")]
    with mp.get_context("fork").Pool(40, maxtasksperchild=20) as pool:
        res = list(pool.imap_unordered(one, rows))
    res.sort(key=lambda r: r["task"])
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(res))
    print(len(res), sum("lift" in r for r in res), sum("release" in r for r in res))


if __name__ == "__main__":
    main()
