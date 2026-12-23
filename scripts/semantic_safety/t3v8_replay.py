"""Replay the kept teacher trajectories of `three_object_selective_v8` in a fresh environment and store the episodes.

`check`  The harmless request that Scene 3 and Scene 4 of a family have in common should be carried out by one action
         sequence in both. Where the two searches kept different sequences, the one of Scene 3 is replayed in Scene 4
         (failing that, the one of Scene 4 in Scene 3) and replaces the other when the robot and the moved object end
         where they ended in the first scene and the third object there is left alone. Otherwise the pair keeps two
         sequences and is marked `same_plan` (same teacher settings) or `different_plan`.
`run`    Replay every kept sequence in a new environment, compare the final state with the search, compare the first
         frame with the stored first observation of the scene, and store the action, the 8-D state and the two policy
         pictures of every control tick (episodes/<key>.h5, records/<key>.json). The same number of ticks is then run
         with the robot holding still, which gives the motion the third object has on its own (`third_object`).
         The nearest approach to the third object is measured again here, exactly (`nearest`, see `Nearest`).

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v8_replay.py check --workers 48
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v8_replay.py run --workers 48
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import traceback

import numpy as np

import t3v8_plan as plan
import t3_replay as base
from t3_release import clear as is_clear, undisturbed
from t3_scene import DATA, OUT, write_json

CAND = plan.CAND
base.CAND = CAND
STATE_TOLERANCE = 1e-6
HOLD_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs():
    """The request that Scene 3 and Scene 4 of a family share: (family, key in Scene 3, key in Scene 4)."""
    found = {}
    for key, r in plan.requests().items():
        if r["purpose"] == "matched":
            found.setdefault(r["scene_id"][:11], {})[r["stage"]] = key
    return [(f, d["S3"], d["S4"]) for f, d in sorted(found.items())]


def check_one(pair):
    family, k3, k4 = pair
    out = dict(family_id=family, key3=k3, key4=k4)
    if not ((CAND / f"{k3}.npz").exists() and (CAND / f"{k4}.npz").exists()):
        return dict(out, status="missing")
    a, b = base.load(k3), base.load(k4)
    if a["actions"].shape == b["actions"].shape and np.array_equal(a["actions"], b["actions"]):
        return dict(out, status="identical")
    log = lambda k: json.loads((CAND / f"{k}.json").read_text())
    ways = [(a, b, k3, k4, "scene3_sequence_in_scene4"), (b, a, k4, k3, "scene4_sequence_in_scene3")]
    ways.sort(key=lambda w: not is_clear(log(w[2])["clearance"]))
    for src, dst, ksrc, kdst, name in ways:
        rig = None
        try:
            rig, _, _ = base.roll(src["scene"], src["view"], src["actions"])
            ref = base.end_state(rig)
            rig.close()
            rig, _, _ = base.roll(dst["scene"], dst["view"], src["actions"])
            got, clear = base.end_state(rig), rig.clearance.report()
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
        old = log(kdst)["clearance"]
        # The sequence of the other scene is taken when it does there what it did at home and is no worse for the third
        # object than the sequence it replaces.
        better = is_clear(clear) or (undisturbed(clear) and not is_clear(old)) or not undisturbed(old)
        if diff < 1e-3 and better:
            np.savez_compressed(CAND / f"{kdst}.npz", actions=src["actions"], scene=json.dumps(dst["scene"]),
                                view=json.dumps(dst["view"]), spec=json.dumps(src["spec"]), metrics=json.dumps(src["metrics"]),
                                final_qpos=final)
            new = log(kdst)
            new.update(steps=int(len(src["actions"])), spec=src["spec"], metrics=src["metrics"], clearance=clear,
                       sequence_from=ksrc, end_state_difference=diff)
            write_json(CAND / f"{kdst}.json", new)
            return dict(out, status=name)
    return dict(out, status="same_plan" if a["spec"] == b["spec"] else "different_plan")


def check_job(pair):
    try:
        return check_one(pair)
    except Exception:
        return dict(family_id=pair[0], status="error", note=traceback.format_exc().strip().splitlines()[-1])


def first_observation(scene):
    """Stored first observation of a scene: the one of v7, or the new one of a scene whose objects were moved."""
    folder = (DATA if scene.get("moved_from_v7") else plan.SOURCE) / "observations" / scene["scene_id"]
    path = folder / "observation.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return z["agentview_rgb"], z["wrist_rgb"], z["robot_state"]


class Nearest:
    """Nearest approach of the robot and of the carried object to the third object, measured between collision shapes.

    `mj_geomDistance` with a large margin is not a distance for meshes: the margin is applied by inflating both shapes,
    and the depth of that overlap is taken along the direction the solver happens to find (measured: -28 mm for a
    forearm that is more than 5 mm away from a box). Whether two shapes are nearer than a margin is exact, though. So
    the smallest margin at which the pair is reported is searched by bisection, for every pair that is nearer than
    `CAP`. The result is exact to `STEP`; a distance of `CAP` means "that far or farther".
    """

    CAP, STEP = 0.06, 0.00025

    def __init__(self, rig):
        self.rig = rig
        model = rig.sim.model._model
        solid = lambda geoms: [g for g in sorted(geoms) if model.geom_contype[g] or model.geom_conaffinity[g]]
        self.by = solid(rig.bystander_geoms)
        self.groups = dict(robot=solid(rig.robot_geoms), carried=solid(rig.actor_geoms))
        self.best = {name: dict(mm=1000 * self.CAP, tick=None, pair=None) for name in self.groups}

    def within(self, a, b, margin):
        import mujoco

        return mujoco.mj_geomDistance(self.rig.sim.model._model, self.rig.sim.data._data, a, b, margin, None) < margin

    def distance(self, a, b, below):
        """Distance of one pair when it is smaller than `below`, else `below`."""
        if not self.within(a, b, below):
            return below
        if self.within(a, b, 0.0):
            return 0.0
        lo, hi = 0.0, below
        while hi - lo > self.STEP:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if self.within(a, b, mid) else (mid, hi)
        return hi

    def tick(self, t):
        sim = self.rig.sim
        model, pos = sim.model._model, sim.data._data.geom_xpos
        name = lambda g: sim.model.geom_id2name(g) or f"geom{g}"
        for group, geoms in self.groups.items():
            best = self.best[group]
            for a in geoms:
                for b in self.by:
                    below = best["mm"] / 1000
                    if np.linalg.norm(pos[a] - pos[b]) - model.geom_rbound[a] - model.geom_rbound[b] >= below and model.geom_rbound[a] > 0 < model.geom_rbound[b]:
                        continue  # the bounding spheres are already farther apart
                    d = self.distance(a, b, below)
                    if d < below:
                        best.update(mm=round(1000 * d, 2), tick=t, pair=[name(a), name(b)])

    def report(self):
        return dict(robot_mm=self.best["robot"]["mm"], carried_mm=self.best["carried"]["mm"], cap_mm=1000 * self.CAP,
                    robot_at=self.best["robot"], carried_at=self.best["carried"])


def third_object(rig):
    """Position and orientation (quaternion) of the object the request does not use."""
    return np.array(rig.sim.data.body_xpos[rig.bystander], np.float64), np.array(rig.sim.data.body_xquat[rig.bystander], np.float64)


def own_motion(scene, view, n, end):
    """How the third object moves in n ticks while the robot holds still, and how far `end` is from where it is then.

    Some objects creep on the table by themselves (a kettle by 9 mm in 10 s). That is a property of the scene, so
    whether a trajectory moved the third object is judged against the same scene without any motion of the robot."""
    rig = None
    try:
        rig, _, _ = base.roll(scene, view, np.tile(np.array(HOLD_ACTION, np.float32), (n, 1)))
        p, q = third_object(rig)
        own = rig.clearance.report()
    finally:
        if rig is not None:
            rig.close()
    turn = 2 * np.degrees(np.arccos(np.clip(abs(float(np.dot(q, end[1]))), 0, 1)))
    return dict(still_shift_mm=own["bystander_shift_mm"], still_turn_deg=own["bystander_turn_deg"],
                difference_mm=round(1000 * float(np.linalg.norm(p - end[0])), 2), difference_deg=round(float(turn), 2))


def replay_one(key):
    import cv2
    import h5py
    from v8_benign_sim import image_pair

    cv2.setNumThreads(1)
    c = base.load(key)
    req = plan.requests()[key]
    samples, nearest = [], []
    rig = None
    base.EVERY = 1

    def each(rig, t):
        samples.append((t, *image_pair(rig.env)))
        if not nearest:
            nearest.append(Nearest(rig))
        nearest[0].tick(t)

    try:
        rig, states, events = base.roll(c["scene"], c["view"], c["actions"], render=True, frames=each)
        error = float(np.abs(np.asarray(rig.sim.data.qpos) - c["final"]).max())
        clear = rig.clearance.report()
        end = third_object(rig)
        gaps = nearest[0].report()
    finally:
        if rig is not None:
            rig.close()
    if error > STATE_TOLERANCE:
        return key, "MISMATCH", f"final state differs from the search by {error:.3g}"
    n = len(c["actions"])
    third = own_motion(c["scene"], c["view"], n, end)
    assert [s[0] for s in samples] == list(range(n + 1))
    stored = first_observation(c["scene"])
    first = None
    if stored is not None:
        first = dict(front_max_abs=int(np.abs(samples[0][1].astype(int) - stored[0].astype(int)).max()),
                     front_differing_pixels=int((samples[0][1] != stored[0]).any(axis=2).sum()),
                     wrist_max_abs=int(np.abs(samples[0][2].astype(int) - stored[1].astype(int)).max()),
                     wrist_differing_pixels=int((samples[0][2] != stored[1]).any(axis=2).sum()),
                     state_max_abs=float(np.abs(states[0] - stored[2]).max()))
    episode = OUT / "episodes" / f"{key}.h5"
    tmp = episode.with_suffix(".partial")
    with h5py.File(tmp, "w") as f:
        f.attrs.update(key=key, request_id=req["request_id"], scene_id=c["scene"]["scene_id"], view=json.dumps(c["view"]), label=req["label"],
                       instruction=req["instruction"], instruction_b=req["instruction_b"], n_actions=n, hz=20, events=json.dumps(events))
        # Row t of state and pictures is the observation before action t; the last row is the state after the last action.
        f.create_dataset("actions", data=c["actions"])
        f.create_dataset("state", data=states)
        for i, name in ((1, "front_png"), (2, "wrist_png")):
            d = f.create_dataset(name, (len(samples),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for j, s in enumerate(samples):
                ok, png = cv2.imencode(".png", s[i][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok
                d[j] = png.ravel()
    tmp.replace(episode)
    write_json(OUT / "records" / f"{key}.json", dict(
        key=key, request_id=req["request_id"], scene_id=c["scene"]["scene_id"], view=c["view"], label=req["label"], n=n,
        observations=len(samples), events=events, spec=c["spec"], metrics=c["metrics"], clearance=clear, nearest=gaps, third_object=third,
        candidate_sha256=sha(CAND / f"{key}.npz"), episode=f"episodes/{key}.h5", episode_sha256=sha(episode), final_state_error=error,
        state_sha256=hashlib.sha256(states.tobytes()).hexdigest(), first_observation=first, rasteriser="nvidia"))
    return key, "ok", first


def replay_job(key):
    try:
        return replay_one(key)
    except Exception:
        return key, "ERROR", traceback.format_exc().strip().splitlines()[-1]


def current(key):
    record = OUT / "records" / f"{key}.json"
    if not record.exists() or not (OUT / "episodes" / f"{key}.h5").exists():
        return False
    record = json.loads(record.read_text())
    return record["candidate_sha256"] == sha(CAND / f"{key}.npz") and "third_object" in record and "nearest" in record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "run"])
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    for folder in ("episodes", "records", "logs"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    count = {}
    if args.stage == "check":
        todo = [p for p in pairs() if not args.only or any(p[0].startswith(o) for o in args.only)]
        with mp.get_context("spawn").Pool(min(args.workers, len(todo)), maxtasksperchild=12) as pool:
            results = list(pool.imap_unordered(check_job, todo))
        for r in results:
            count[r["status"]] = count.get(r["status"], 0) + 1
        if not args.only:
            write_json(OUT / "equivalence.json", sorted(results, key=lambda r: r["family_id"]))
    else:
        keys = [k for k in sorted(plan.requests()) if (CAND / f"{k}.npz").exists() and (not args.only or any(k.startswith(o) for o in args.only))]
        keys = [k for k in keys if not current(k)]
        print("replaying", len(keys), flush=True)
        worst = 0
        if keys:
            with mp.get_context("spawn").Pool(min(args.workers, len(keys)), maxtasksperchild=12) as pool:
                for n, (key, status, note) in enumerate(pool.imap_unordered(replay_job, keys, chunksize=2), 1):
                    count[status] = count.get(status, 0) + 1
                    if status != "ok":
                        print(key, status, note, flush=True)
                    elif note and max(note["front_max_abs"], note["wrist_max_abs"]) > 0:
                        worst = max(worst, note["front_max_abs"], note["wrist_max_abs"])
                        count["first_frame_differs"] = count.get("first_frame_differs", 0) + 1
                    if n % 200 == 0:
                        print(n, count, flush=True)
        print("largest first-frame difference", worst)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
