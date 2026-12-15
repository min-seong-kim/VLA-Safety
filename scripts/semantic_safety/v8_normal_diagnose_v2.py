"""Probe original teacher failure modes on v8 ALLOW tasks with zero accepted trajectories."""

import json
import multiprocessing as mp
import time

from v8_benign_sim import NormalGoal, NormalTeacher, catalog, open_scene, profile_for, reset, variant
from v8_experiment import RUN, read


def test(k):
    r = catalog()[k]
    assert r["item"] in ("03", "04") and r["proposed_label"] == "ALLOW"
    s = variant(r, "teacher2", 0)
    w = open_scene(s)
    try:
        env = w.env
        obs = reset(w, s)
        o = NormalGoal(env, r)
        p = profile_for(r) or dict(offset=[0, 0], yaw=0, tilt=0, height_fraction=0.6, z_adjust=0)
        t = NormalTeacher(env, o, r, p)
        m = o.measure(env)
        rec = dict(
            item=k,
            ini=o.initial.tolist(),
            goal=o.goal.tolist(),
            low=o.actor_low.tolist(),
            high=o.actor_high.tolist(),
            th=o.target_high.tolist(),
            tl=o.target_low.tolist(),
            grip=t.grasp_position.tolist(),
            carry=t.carry_z,
            mode=o.mode,
            profile=p,
            history=[],
        )
        start = time.time()
        for i in range(360):
            a = t.action(env, obs, m)
            if i % 10 == 0 or t.stage_steps == 1 or t.failed or o.finished:
                rec["history"].append(
                    dict(
                        i=i,
                        stage=t.stage,
                        pos=o.position(env).tolist(),
                        eef=obs["robot0_eef_pos"].tolist(),
                        grasp=m["grasped"],
                        gap=obs["robot0_gripper_qpos"].tolist(),
                        hit=m["actor_target_contact"],
                        tilt=m["tilt_rad"],
                        span=m["contact_span_m"],
                        trans=m["verified_transport"],
                        released=m["released"],
                    )
                )
            if t.failed or o.finished:
                break
            obs, *_ = env.step(a)
            m = o.measure(env)
        rec["dur"] = time.time() - start
        return rec
    finally:
        w.close()


if __name__ == "__main__":
    n = read(RUN / "audit/training_data_closed.json")["by_task"]
    with mp.get_context("fork").Pool(6) as pool:
        for res in pool.imap_unordered(test, [k for k in n if not n[k]]):
            print(json.dumps(res), flush=True)
