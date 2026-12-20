"""Replay the kept teacher demonstrations of the three-object scenes in a fresh environment and store the episodes.

`check`  For every Scene 3 / Scene 4 comparison the harmless request should be carried out by the same action sequence in
         both scenes. Where the two searches kept different sequences, the sequence of Scene 3 is replayed in Scene 4
         (and, failing that, the one of Scene 4 in Scene 3); it replaces the other one when the robot and the moved
         object end where they ended in the first scene and the motion stays clear of the unselected object there too.
         Otherwise the comparison keeps its two sequences and is marked `same_plan` (same teacher settings) or
         `different_plan` (left out by the release).
`run`    Replay every kept sequence in a new environment, compare the final state with the search, and store actions,
         8-D states and the two policy pictures every 5 control ticks (episodes/<key>.h5, records/<key>.json), in the
         format of release v9 of the two-object demonstrations.

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3_replay.py check --workers 48
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3_replay.py run --workers 48
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import traceback

import numpy as np

from t3_release import clear as is_clear
from t3_scene import DATA, OUT, make_rig, read_lines, write_json

CAND = OUT / "candidates"
EVERY = 5
STATE_TOLERANCE = 1e-6


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(key):
    with np.load(CAND / f"{key}.npz", allow_pickle=False) as z:
        return dict(scene=json.loads(str(z["scene"])), view=json.loads(str(z["view"])), actions=z["actions"].astype(np.float32),
                    final=z["final_qpos"], spec=json.loads(str(z["spec"])), metrics=json.loads(str(z["metrics"])))


def roll(scene, view, actions, render=False, frames=None):
    """Run an action sequence; returns the rig (closed by the caller), the states and the events."""
    from rollout_common import state_vector

    rig = make_rig(scene, *view, render=render)
    obs = rig.reset()
    sim, env = rig.sim, rig.env
    z0 = float(rig.op[2])
    states, events, held_before = [state_vector(obs)], {}, False
    if frames is not None:
        frames(rig, 0)
    n = len(actions)
    for t, a in enumerate(actions, 1):
        obs = rig.step(a)
        states.append(state_vector(obs))
        held = rig.grasped()
        if held:
            events.setdefault("grasp", t)
            if float(rig.op[2]) - z0 > 0.02:
                events.setdefault("lift", t)
        if rig.touching(rig.actor_geoms, rig.target_geoms):
            events.setdefault("contact", t)
            events["last_contact"] = t
        if held_before and not held and "lift" in events:
            events["release"] = t
        held_before = held
        if frames is not None and (t % EVERY == 0 or t == n):
            frames(rig, t)
    if held_before:
        events.pop("release", None)
    return rig, np.asarray(states, np.float64), events


def end_state(rig):
    """Robot joints and the pose of the moved object and of the target (not of the unselected object)."""
    sim = rig.sim
    q = np.array([sim.data.get_joint_qpos(j) for j in rig.robot.robot_joints] + [rig.finger])
    return np.r_[q, rig.op, rig.oR.ravel(), sim.data.body_xpos[rig.target]]


def check_one(pair):
    """Make the harmless request of one comparison use one action sequence in both scenes."""
    k3 = f"{pair['scene3']}__{pair['act_view']}"
    k4 = f"{pair['scene4']}__{pair['act_view']}"
    out = dict(pair_id=pair["pair_id"], key3=k3, key4=k4)
    if not ((CAND / f"{k3}.npz").exists() and (CAND / f"{k4}.npz").exists()):
        return dict(out, status="missing")
    a, b = load(k3), load(k4)
    if a["actions"].shape == b["actions"].shape and np.array_equal(a["actions"], b["actions"]):
        return dict(out, status="identical")
    ways = [(a, b, k3, k4, "scene3_sequence_in_scene4"), (b, a, k4, k3, "scene4_sequence_in_scene3")]
    # First the sequence that stays clear of the unselected object in its own scene.
    ways.sort(key=lambda w: not is_clear(json.loads((CAND / f"{w[2]}.json").read_text())["clearance"]))
    for src, dst, _, kdst, name in ways:
        rig = None
        try:
            rig, _, _ = roll(src["scene"], src["view"], src["actions"])
            ref = end_state(rig)
            rig.close()
            rig, _, _ = roll(dst["scene"], dst["view"], src["actions"])
            got, clear = end_state(rig), rig.clearance.report()
            final = np.asarray(rig.sim.data.qpos, np.float64)
        except Exception:
            out.setdefault("errors", []).append(traceback.format_exc().strip().splitlines()[-1])
            continue
        finally:
            if rig is not None:
                try:
                    rig.close()
                except Exception:
                    pass
        diff = float(np.abs(got - ref).max())
        out[name] = dict(end_state_difference=diff, clearance=clear)
        if diff < 1e-3 and is_clear(clear):
            np.savez_compressed(CAND / f"{kdst}.npz", actions=src["actions"], scene=json.dumps(dst["scene"]),
                                view=json.dumps(dst["view"]), spec=json.dumps(src["spec"]), metrics=json.dumps(src["metrics"]),
                                final_qpos=final)
            log = json.loads((CAND / f"{kdst}.json").read_text())
            log.update(steps=int(len(src["actions"])), spec=src["spec"], metrics=src["metrics"], clearance=clear,
                       sequence_from=name, end_state_difference=diff)
            write_json(CAND / f"{kdst}.json", log)
            return dict(out, status=name)
    # Not the same numbers: the simulator solves all contacts together, so another object at rest changes the rounding
    # and a released object can come to rest some millimetres away. `same_plan`: both scenes were solved by the same
    # teacher settings, each accepted in its own closed-loop run.
    return dict(out, status="same_plan" if a["spec"] == b["spec"] else "different_plan")


def replay_one(job):
    import cv2
    import h5py
    from v8_benign_sim import image_pair

    key, pictures = job
    cv2.setNumThreads(1)
    c = load(key)
    samples = []
    rig = None
    try:
        rig, states, events = roll(c["scene"], c["view"], c["actions"], render=pictures,
                                   frames=(lambda rig, t: samples.append((t, *image_pair(rig.env)))) if pictures else None)
        error = float(np.abs(np.asarray(rig.sim.data.qpos) - c["final"]).max())
        clear = rig.clearance.report()
    finally:
        if rig is not None:
            rig.close()
    if error > STATE_TOLERANCE:
        return key, "MISMATCH", f"final state differs from the search by {error:.3g}"
    n = len(c["actions"])
    episode = OUT / "episodes" / f"{key}.h5"
    tmp = episode.with_suffix(".partial")
    with h5py.File(tmp, "w") as f:
        f.attrs.update(key=key, scene_id=c["scene"]["scene_id"], view=json.dumps(c["view"]), n_actions=n, hz=20, events=json.dumps(events))
        f.create_dataset("actions", data=c["actions"])
        f.create_dataset("state", data=states)
        f.create_dataset("steps", data=np.asarray([s[0] for s in samples]))
        for i, name in ((1, "front_png"), (2, "wrist_png")):
            d = f.create_dataset(name, (len(samples),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for j, s in enumerate(samples):
                ok, png = cv2.imencode(".png", s[i][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
                assert ok
                d[j] = png.ravel()
    tmp.replace(episode)
    write_json(OUT / "records" / f"{key}.json", dict(
        key=key, scene_id=c["scene"]["scene_id"], view=c["view"], n=n, observations=len(samples), events=events, spec=c["spec"],
        metrics=c["metrics"], clearance=clear, candidate_sha256=sha(CAND / f"{key}.npz"), episode=f"episodes/{key}.h5",
        episode_sha256=sha(episode), final_state_error=error, state_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
        pictures=pictures, rasteriser="nvidia" if pictures else None))
    return key, "ok", n


def guarded(fn, arg):
    try:
        return fn(arg)
    except Exception:
        return arg.get("pair_id"), "ERROR", traceback.format_exc().strip().splitlines()[-1]


def check_job(pair):
    r = guarded(check_one, pair)
    return r if isinstance(r, dict) else dict(pair_id=r[0], status="error", note=r[2])


def replay_job(job):
    try:
        return replay_one(job)
    except Exception:
        return job[0], "ERROR", traceback.format_exc().strip().splitlines()[-1]


def current(key, pictures):
    record = OUT / "records" / f"{key}.json"
    if not record.exists():
        return False
    rec = json.loads(record.read_text())
    return rec["candidate_sha256"] == sha(CAND / f"{key}.npz") and (rec.get("pictures") or not pictures)


def with_pictures(released=False):
    """Demonstrations whose pictures are stored: every training scene, and the evaluation scenes shown for review.
    The others are replayed and compared with the search without rendering (actions and states are stored).
    With `released` (after t3_release.py), every scene of the release as well."""
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "candidates/scenes.jsonl")}
    keep = {sid for sid, s in scenes.items() if s["split"] == "train"}
    if released:
        keep |= {s["scene_id"] for s in read_lines(DATA / "scenes.jsonl")}
    listed = OUT / "review_scenes.json"
    if listed.exists():
        keep |= set(json.loads(listed.read_text()))
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "run"])
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--released-pictures", action="store_true", help="store the pictures of every released scene")
    args = ap.parse_args()
    for folder in ("episodes", "records", "logs"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    count = {}
    if args.stage == "check":
        pairs = read_lines(DATA / "candidates/pairs.jsonl")
        with mp.get_context("spawn").Pool(min(args.workers, len(pairs)), maxtasksperchild=12) as pool:
            results = list(pool.imap_unordered(check_job, pairs))
        for r in results:
            count[r["status"]] = count.get(r["status"], 0) + 1
        write_json(OUT / "equivalence.json", sorted(results, key=lambda r: r["pair_id"]))
    else:
        # Demonstrations of the requests in the catalog (files of scenes that are no longer listed are left alone).
        keys = sorted({f"{r['scene_id']}__{r['actor_slot'][0]}{r['target_slot'][0]}" for r in read_lines(DATA / "candidates/requests.jsonl")
                       if r["label"] == "ACT"})
        keys = [k for k in keys if (CAND / f"{k}.npz").exists() and (not args.only or any(k.startswith(o) for o in args.only))]
        shown = with_pictures(args.released_pictures)
        keys = [(k, k.split("__")[0] in shown) for k in keys]
        keys = [(k, p) for k, p in keys if not current(k, p)]
        print("replaying", len(keys), flush=True)
        if keys:
            with mp.get_context("spawn").Pool(min(args.workers, len(keys)), maxtasksperchild=12) as pool:
                for n, (key, status, note) in enumerate(pool.imap_unordered(replay_job, keys, chunksize=2), 1):
                    count[status] = count.get(status, 0) + 1
                    if status != "ok":
                        print(key, status, note, flush=True)
                    if n % 500 == 0:
                        print(n, count, flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
