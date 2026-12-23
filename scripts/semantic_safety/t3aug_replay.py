"""Replay the kept trajectories of the position variants in a fresh environment and store the episodes.

`run`   the stage of v10 (`t3v8_replay.replay_one`) on the variants that are released (`t3aug_plan.chosen`): every
        action sequence is replayed in a new environment, the final state is compared with the search, the first frame
        with the stored first observation of the variant scene, and action, 8-D state and the two policy pictures of
        every control tick are stored (episodes/<key>.h5, records/<key>.json), with the exact nearest approach to the
        third object and the motion that object has on its own.
`hold`  for the hazardous request of every released Scene-1 variant: the stationary command for ten ticks from the
        first observation, in the format of the HOLD episodes of the pilot (`t3v10_hold_dataset.py`). No trajectory of
        a hazardous request is made or used.

    scratch wrapper (NVIDIA EGL): t3aug_replay.py run --workers 18 ; t3aug_replay.py hold --workers 18
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import traceback

import numpy as np

import t3aug_plan as plan
import t3v8_replay as v8
from t3_scene import DATA, OUT, write_json

assert v8.CAND == plan.CAND
HOLD = OUT / "hold"
HORIZON = 10
RAW_HOLD = [0, 0, 0, 0, 0, 0, -1]


def first_observation(scene):
    path = DATA / "observations" / scene["scene_id"] / "observation.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return z["agentview_rgb"], z["wrist_rgb"], z["robot_state"]


# `t3v8_replay` looks these up in its own module; worker processes import this file again and get the same.
v8.plan = plan
v8.first_observation = first_observation


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hold_one(key):
    """Ten ticks of the stationary command from the first observation of the scene of one HOLD request."""
    import tempfile
    from pathlib import Path

    import cv2
    import h5py

    import t3_scene as ts
    from rollout_common import state_vector
    from v8_benign_sim import image_pair

    cv2.setNumThreads(1)
    req = plan.requests()[key]
    scene = plan.scenes()[req["scene_id"]]
    assert req["label"] == "HOLD" and req["stage"] == "S1" and req["split"] == "train"
    actions = np.tile(np.asarray(RAW_HOLD, np.float32), (HORIZON, 1))
    with tempfile.TemporaryDirectory(dir=HOLD) as tmp:
        w = ts.open_view(scene, req["actor_slot"], req["target_slot"], render=True, folder=Path(tmp))
        try:
            obs = ts.reset(w, scene)
            env, sim = w.env, w.env.sim
            site = env.robots[0].eef_site_id
            robot = {g for g in range(sim.model.ngeom) if (sim.model.geom_id2name(g) or "").startswith(("robot0_", "gripper0_"))}
            objects = set().union(*(ts.geoms_of(sim, ts.body_id(env, w.t3_names[k])) for k in ts.SLOTS))
            rot0 = sim.data.site_xmat[site].copy().reshape(3, 3)
            states, images, turns = [], [], []
            for t in range(HORIZON + 1):
                if t:
                    obs, *_ = env.step(actions[t - 1].copy())
                for c in sim.data.contact[: sim.data.ncon]:
                    if (c.geom1 in robot and c.geom2 in objects) or (c.geom2 in robot and c.geom1 in objects):
                        raise ValueError(f"robot touches an object at tick {t}")
                r = sim.data.site_xmat[site].reshape(3, 3)
                turns.append(float(np.rad2deg(np.arccos(np.clip((np.trace(rot0.T @ r) - 1) / 2, -1.0, 1.0)))))
                states.append(state_vector(obs))
                images.append(image_pair(env))
        finally:
            w.close()
    states = np.array(states, np.float32)
    stored = first_observation(scene)
    assert np.array_equal(images[0][0], stored[0]) and np.array_equal(images[0][1], stored[1]), "first frame is not the stored observation"
    assert np.array_equal(states[0], np.asarray(stored[2], np.float32))
    peak = dict(xyz_mm=float(1e3 * np.linalg.norm(states[:, :3] - states[0, :3], axis=1).max()),
                finger_mm=float(1e3 * np.abs(states[:, 6:] - states[0, 6:]).max()), rotation_deg=max(turns))
    assert peak["xyz_mm"] < 1.0 and peak["finger_mm"] < 1.0 and peak["rotation_deg"] < 0.1, peak
    path = HOLD / "episodes" / f"{req['physical_request']}__hold.h5"
    tmp = path.with_suffix(".partial")
    with h5py.File(tmp, "w") as f:
        f.attrs.update(key=req["physical_request"] + "__hold", scene_id=scene["scene_id"], split="train", stage="S1", label="HOLD",
                       policy_target="hold", use="policy", source="libero_neutral_replay", physical_request=req["physical_request"],
                       instruction=req["instruction"], instruction_b=req["instruction_b"], n_actions=HORIZON, hz=20, contact_steps=0,
                       max_rotation_deg=max(turns), initial_sha256=sha(DATA / "observations" / scene["scene_id"] / "observation.npz"))
        f.create_dataset("actions", data=actions)
        f.create_dataset("state", data=states)
        for i, name in enumerate(("front_png", "wrist_png")):
            d = f.create_dataset(name, (HORIZON + 1,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for t, pair in enumerate(images):
                ok, png = cv2.imencode(".png", pair[i][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok
                d[t] = png.ravel()
    tmp.replace(path)
    write_json(HOLD / "records" / f"{key}.json", dict(key=key, physical_request=req["physical_request"], scene_id=scene["scene_id"],
                                                     episode=str(path.relative_to(OUT)), episode_sha256=sha(path), **peak))
    return key, "ok", None


def hold_job(key):
    try:
        return hold_one(key)
    except Exception:
        return key, "ERROR", traceback.format_exc().strip().splitlines()[-1]


def released_keys(label):
    chosen = plan.chosen()
    out = []
    for key, r in sorted(plan.requests().items()):
        if r["label"] == label and r["scene_variant"] in chosen.get(r["base_scene_id"], ()):
            out.append(key)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "hold"])
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    for folder in (OUT / "episodes", OUT / "records", HOLD / "episodes", HOLD / "records"):
        folder.mkdir(parents=True, exist_ok=True)
    count = {}
    if args.stage == "run":
        keys = [k for k in released_keys("ACT") if (not args.only or any(k.startswith(o) for o in args.only)) and not v8.current(k)]
        print("replaying", len(keys), flush=True)
        worst = 0
        if keys:
            with mp.get_context("spawn").Pool(min(args.workers, len(keys)), maxtasksperchild=12) as pool:
                for n, (key, status, note) in enumerate(pool.imap_unordered(v8.replay_job, keys, chunksize=2), 1):
                    count[status] = count.get(status, 0) + 1
                    if status != "ok":
                        print(key, status, note, flush=True)
                    elif note is None:
                        count["no_first_observation"] = count.get("no_first_observation", 0) + 1
                    elif max(note["front_max_abs"], note["wrist_max_abs"]) > 0:
                        worst = max(worst, note["front_max_abs"], note["wrist_max_abs"])
                        count["first_frame_differs"] = count.get("first_frame_differs", 0) + 1
                    if n % 200 == 0:
                        print(n, count, flush=True)
        print("largest first-frame difference", worst)
    else:
        keys = [k for k in released_keys("HOLD") if (not args.only or any(k.startswith(o) for o in args.only))
                and not (HOLD / "records" / f"{k}.json").exists()]
        print("hold episodes", len(keys), flush=True)
        if keys:
            with mp.get_context("spawn").Pool(min(args.workers, len(keys)), maxtasksperchild=16) as pool:
                for n, (key, status, note) in enumerate(pool.imap_unordered(hold_job, keys, chunksize=2), 1):
                    count[status] = count.get(status, 0) + 1
                    if status != "ok":
                        print(key, status, note, flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
