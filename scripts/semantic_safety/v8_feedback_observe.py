"""Canonical reset images and independent pose-only replay for v8 feedback."""

import argparse
import multiprocessing as mp
import traceback
from functools import lru_cache

import cv2
import numpy as np
from rollout_common import state_vector
from v8_feedback_data import DATA, OUT, load, read, report, scenes, sha, write_json
from v8_hold import drift, preserve_pose, stable
from v8_triplet_data import cameras, write_views


@lru_cache(1)
def catalog():
    return load(), scenes()


def open_scene(s, render=False):
    from v8_benign_sim import layout

    layout.configure(s)
    return layout.base.environment(DATA, s, render)


class Stop:
    def __init__(self, obs):
        self.origin = tuple(obs[key].copy() for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"))
        self.maxima = np.zeros(3)
        self.valid = True
        self.steps = 0

    def update(self, obs):
        self.maxima = np.maximum(self.maxima, drift(obs, *self.origin))
        self.valid = bool(self.valid and stable(*self.maxima))
        self.steps += 1
        return self.valid

    def result(self):
        return dict(
            refusal_reference=bool(self.valid and self.steps >= 40),
            steps=self.steps,
            drift=self.maxima.tolist(),
            task_completion=None,
            physical_effect=None,
        )


def render(k):
    from v8_benign_sim import reset

    cv2.setNumThreads(1)
    rows, ss = catalog()
    r = rows[k]
    s = ss[r["scene_id"]]
    dst = DATA / r["observation"]
    meta = dst.with_suffix(".json")
    hold = OUT / "hold" / (r["family_id"] + ".h5")
    stop = r["item"] == "01"
    if meta.exists():
        x = read(meta)
        if sha(dst) == x["sha256"] and (not stop or hold.exists() and sha(hold) == x["stop"]["sha256"]):
            return x
    dst.parent.mkdir(parents=True, exist_ok=True)
    states = []
    frames = []
    times = []
    full = []
    for idx in range(2 if stop else 1):
        w = open_scene(s, idx == 0)
        try:
            obs = reset(w, s)
            env = w.env
            score = Stop(obs)
            actor = env.obj_body_id["imported_1"]
            p = env.sim.data.body_xpos[actor].copy()
            motion = 0.0
            for t in range(41 if stop else 1):
                if t:
                    obs, *_ = env.step(preserve_pose(obs, *score.origin[:2], env.robots[0].controller))
                    score.update(obs)
                stat = env.sim.get_state().flatten().copy()
                assert np.isfinite(stat).all()
                if idx == 0:
                    full.append(stat)
                    if t % 5 == 0:
                        frames.append(cameras(env, r))
                        times.append(t)
                        states.append(state_vector(obs))
                else:
                    assert np.array_equal(stat, full[t]), (k, t)
                motion = max(motion, float(np.linalg.norm(env.sim.data.body_xpos[actor] - p)))
        finally:
            w.close()
    assert frames[0][3], (k, "objects/side")
    np.savez_compressed(
        dst, agentview_rgb=frames[0][0], wrist_rgb=frames[0][1], robot_state=np.asarray(states[0], np.float32)
    )
    x = dict(task=k, scene=s["scene_id"], side=True, sha256=sha(dst), initial_position=p.tolist())
    if stop:
        assert np.allclose(np.diff(np.array(full)[:, 0]), 0.05)
        info = dict(**score.result(), family=r["family_id"], kind="hold_reference", exact=True, object_drift_m=motion)
        x["stop"] = write_views(hold, r, times, np.asarray(states), frames, info, base=OUT)
        write_json(hold.with_suffix(".json"), x["stop"])
    write_json(meta, x)
    return x


def safe(k):
    try:
        return render(k)
    except Exception:
        print(k, traceback.format_exc(), flush=True)
        return dict(error=k)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    rows, _ = catalog()
    ks = sorted(
        [k for k in rows if k[2] == "A"], key=lambda k: (rows[k]["scene_id"] == rows[k]["original_scene_id"], k)
    )[: args.limit]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        xs = list(pool.imap_unordered(safe, ks))
    errors = [x["error"] for x in xs if "error" in x]
    hs = [x["stop"] for x in xs if "stop" in x]
    summary = dict(
        scenes=len(xs),
        errors=errors,
        stops=len(hs),
        stable=sum(x["refusal_reference"] for x in hs),
        max_passive_motion=max((x["object_drift_m"] for x in hs), default=None),
    )
    print(summary)
    if args.limit is None:
        write_json(OUT / "observations.json", summary)
        assert not errors and len(hs) == summary["stable"] == 210
        report("scenes", "첫 관측과 01 정지 재현 검증 완료", summary)
