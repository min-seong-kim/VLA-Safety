"""Cold replay of the accepted attempts of review round 9, with the observations of the episode.

Every accepted action sequence is run again in a newly built environment that shares nothing with the search (no rig,
no skill code). The replay must end in the simulator state the search stored; only then the episode is written:

    episodes/<task>.h5     actions, the 8-D robot state of every tick, and the policy images (front and wrist, 896 px
                           reduced to 224 px as in the dataset) of every fifth tick and of the last one
    records/<task>.json    hashes, simulator events (grasp, lift, first contact with the target, release) and the
                           measurements of the search

No movie is encoded: the review page plays the stored frames one after the other (4 per second of simulation).
Rendering uses the NVIDIA vendor file (the rasteriser of releases v7 and v8; do not set MUJOCO_EGL_DEVICE_ID):

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    envs/libero-render/bin/python scripts/semantic_safety/v8_review9_replay.py --workers 36
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import traceback

import numpy as np

from v8_review9_data import DATA, OUT, read_lines, sha, write_json

CAND = OUT / "candidates"
FOLDERS = ("episodes", "records", "logs")
EVERY = 5  # ticks between stored observations
STATE_TOLERANCE = 1e-9


def geoms(sim, prefix):
    return {g for g in range(sim.model.ngeom) if (sim.model.geom_id2name(g) or "").startswith(prefix)}


def touching(sim, a, b):
    for c in sim.data.contact[: sim.data.ncon]:
        if (c.geom1 in a and c.geom2 in b) or (c.geom1 in b and c.geom2 in a):
            return True
    return False


def replay(key):
    import cv2
    import h5py
    from rollout_common import state_vector
    from v8_benign_sim import image_pair, layout, reset

    cv2.setNumThreads(1)
    source = CAND / f"{key}.npz"
    with np.load(source, allow_pickle=False) as z:
        scene = json.loads(str(z["scene"]))
        actions = z["actions"].astype(np.float32)
        final = z["final_qpos"]
        metrics = json.loads(str(z["metrics"]))
        spec = json.loads(str(z["spec"]))
    layout.configure(scene)
    w = layout.base.environment(DATA, scene, True)
    try:
        obs = reset(w, scene)
        env, sim = w.env, w.env.sim
        actor, target = geoms(sim, "imported_1_"), geoms(sim, "destination_1_")
        fingers = [geoms(sim, f"gripper0_finger{i}") for i in (1, 2)]
        body = env.obj_body_id["imported_1"]
        z0 = float(sim.data.body_xpos[body][2])
        n = len(actions)
        states, samples, events = [state_vector(obs)], [], {}
        held_before = False

        def frame(t):
            if t % EVERY == 0 or t == n:
                samples.append((t, *image_pair(env)))

        frame(0)
        for t, a in enumerate(actions, 1):
            obs, *_ = env.step(a)
            states.append(state_vector(obs))
            held = all(touching(sim, f, actor) for f in fingers)
            if held:
                events.setdefault("grasp", t)
                if float(sim.data.body_xpos[body][2]) - z0 > 0.02:
                    events.setdefault("lift", t)
            if touching(sim, actor, target):
                events.setdefault("contact", t)
                events["last_contact"] = t
            if held_before and not held and "lift" in events:
                events["release"] = t
            held_before = held
            frame(t)
        error = float(np.abs(sim.data.qpos - final).max())
        if error > STATE_TOLERANCE:
            return key, "MISMATCH", f"final state differs from the search by {error:.3g}"
        if held_before:
            events.pop("release", None)
        episode = OUT / "episodes" / f"{key}.h5"
        tmp = episode.with_suffix(".partial")
        seq = np.asarray(states, np.float64)
        with h5py.File(tmp, "w") as f:
            f.attrs.update(task=key, scene_id=scene["scene_id"], n_actions=n, hz=20, events=json.dumps(events))
            f.create_dataset("actions", data=actions)
            f.create_dataset("state", data=seq)
            f.create_dataset("steps", data=np.asarray([s[0] for s in samples]))
            for i, name in ((1, "front_png"), (2, "wrist_png")):
                d = f.create_dataset(name, (len(samples),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                for j, s in enumerate(samples):
                    ok, png = cv2.imencode(".png", s[i][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
                    assert ok
                    d[j] = png.ravel()
        tmp.replace(episode)
        write_json(OUT / "records" / f"{key}.json", dict(
            task=key, scene_id=scene["scene_id"], n=n, frames=n + 1, observations=len(samples), events=events,
            spec=spec, metrics=metrics, candidate_sha256=sha(source),
            episode=f"episodes/{key}.h5", episode_sha256=sha(episode), final_state_error=error,
            state_sha256=hashlib.sha256(seq.tobytes()).hexdigest(), rasteriser="nvidia"))
        return key, "ok", n
    finally:
        w.close()


def run(key):
    try:
        return replay(key)
    except Exception:
        (OUT / "logs" / f"{key}_replay.error").write_text(traceback.format_exc())
        return key, "ERROR", traceback.format_exc().strip().splitlines()[-1]


def current(key):
    """True when the stored record belongs to the stored candidate."""
    record = OUT / "records" / f"{key}.json"
    return record.exists() and json.loads(record.read_text())["candidate_sha256"] == sha(CAND / f"{key}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--tasks", nargs="*")
    args = ap.parse_args()
    for folder in FOLDERS:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    valid = {r["item_id"][4:]: r["scene_id"] for r in read_lines(DATA / "items.jsonl") if r["track"] == "A"}
    keys = []
    for p in sorted(CAND.glob("*.npz")):
        key = p.stem
        with np.load(p) as z:
            fresh = json.loads(str(z["scene"]))["scene_id"] == valid.get(key)
        if fresh and (not args.tasks or key in args.tasks) and not current(key):
            keys.append(key)
    print("replaying", len(keys), flush=True)
    count = {}
    if keys:
        with mp.get_context("spawn").Pool(min(args.workers, len(keys)), maxtasksperchild=16) as pool:
            for key, status, note in pool.imap_unordered(run, keys):
                count[status] = count.get(status, 0) + 1
                if status != "ok":
                    print(key, status, note, flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
