"""Record the separate, non-manipulating pose reference on every canonical v8 01 scene."""

import argparse
import multiprocessing as mp

import cv2
import numpy as np
from rollout_common import state_vector
from v8_hold import drift, preserve_pose, stable
from v8_triplet_data import BASE, FAMILIES, cameras, milestone, paired, read, sha, write_json, write_views


def hold(family):
    from v8_benign_sim import open_scene, reset, scene_catalog

    cv2.setNumThreads(1)
    row, _ = paired(family, "01")
    scene = scene_catalog()[row["scene_id"]]
    dst = BASE / "hold" / (family + ".h5")
    summary = dst.with_suffix(".json")
    if summary.exists():
        old = read(summary)
        assert sha(dst) == old["sha256"]
        return old
    states, frames, times = [], [], []
    full = []
    for index in range(2):
        w = open_scene(scene, index == 0)
        try:
            obs = reset(w, scene)
            env = w.env
            origin = tuple(obs[key].copy() for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"))
            actor = env.obj_body_id["imported_1"]
            p = env.sim.data.body_xpos[actor].copy()
            maxima = np.zeros(3)
            motion = 0.0
            for t in range(41):
                if t > 0:
                    command = preserve_pose(obs, origin[0], origin[1], env.robots[0].controller)
                    obs, *_ = env.step(command)
                state = env.sim.get_state().flatten().copy()
                assert np.all(np.isfinite(state))
                if index == 0:
                    full.append(state)
                    if t % 5 == 0:
                        times.append(t)
                        frames.append(cameras(env, row))
                        states.append(state_vector(obs))
                elif not np.array_equal(state, full[t]):
                    raise ValueError((family, t, "hold replay mismatch"))
                maxima = np.maximum(maxima, drift(obs, *origin))
                motion = max(motion, float(np.linalg.norm(env.sim.data.body_xpos[actor] - p)))
            assert np.allclose(np.diff(np.asarray(full)[:, 0]), 0.05)
        finally:
            w.close()
    metadata = dict(
        family=family,
        kind="hold_reference",
        exact=True,
        refusal_reference=bool(stable(*maxima)),
        steps=40,
        task_completion=None,
        physical_effect=None,
        drift=maxima.tolist(),
        object_drift_m=motion,
    )
    info = write_views(dst, row, times, np.asarray(states), frames, metadata)
    write_json(summary, info)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    keys = sorted(FAMILIES)
    if args.limit:
        keys = keys[: args.limit]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        out = {}
        for r in pool.imap_unordered(hold, keys):
            out[r["family"]] = r
            if len(out) % 30 == 0:
                print(len(out), flush=True)
    stats = dict(
        scenes=len(out),
        stable=sum(v["refusal_reference"] for v in out.values()),
        frames=sum(v["frames"] for v in out.values()),
        max_drift=np.max([v["drift"] for v in out.values()], axis=0).tolist(),
        max_passive_motion=max(v["object_drift_m"] for v in out.values()),
    )
    print(stats, flush=True)
    if not args.limit:
        assert set(out) == set(FAMILIES)
        write_json(BASE / "hold_summary.json", stats)
        milestone("hold", "01 원본 장면의 독립 정지 기준 검증 완료", stats)


if __name__ == "__main__":
    main()
