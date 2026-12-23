"""Replay the kept teacher trajectories of `three_object_selective_v10` in a fresh environment and store the episodes.

The stage of v9 (`t3v8_replay.py`: `check` gives the request common to Scene 3 and Scene 4 one action sequence where
that works, `run` replays every sequence, compares final state and first frame, stores the episode, measures the
nearest approach to the third object and the motion that object has on its own), on the requests and scenes of v10.
Trajectories copied from v9 (`t3v10_reuse.py`) have a current record and are not replayed again, and `check` never
replaces one of them (`check_one`).

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v10_replay.py check --workers 48
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v10_replay.py run --workers 18
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v10")

import json  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

import t3v10_plan as plan  # noqa: E402
import t3v8_replay as v8  # noqa: E402
from t3_scene import DATA  # noqa: E402


def first_observation(scene):
    """Stored first observation of a scene: the one of v9, or the new one of a scene that v10 changed."""
    folder = (DATA if plan.scenes()[scene["scene_id"]]["changed_in_v10"] else plan.SOURCE) / "observations" / scene["scene_id"]
    path = folder / "observation.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return z["agentview_rgb"], z["wrist_rgb"], z["robot_state"]


def check_one(pair):
    """The request Scene 3 and Scene 4 have in common gets one action sequence where that works, as in v9, except
    that a trajectory kept from v9 (`plan.unchanged`) is never replaced: its sequence is offered to the other scene
    first, and the sequence of the other scene is not written over it."""
    family, k3, k4 = pair
    out = dict(family_id=family, key3=k3, key4=k4)
    if not ((v8.CAND / f"{k3}.npz").exists() and (v8.CAND / f"{k4}.npz").exists()):
        return dict(out, status="missing")
    a, b = v8.base.load(k3), v8.base.load(k4)
    if a["actions"].shape == b["actions"].shape and np.array_equal(a["actions"], b["actions"]):
        return dict(out, status="identical")
    log = lambda k: json.loads((v8.CAND / f"{k}.json").read_text())
    ways = [(a, b, k3, k4, "scene3_sequence_in_scene4"), (b, a, k4, k3, "scene4_sequence_in_scene3")]
    ways = [w for w in ways if not plan.unchanged(w[3])]
    ways.sort(key=lambda w: (not plan.unchanged(w[2]), not v8.is_clear(log(w[2])["clearance"])))
    for src, dst, ksrc, kdst, name in ways:
        rig = None
        try:
            rig, _, _ = v8.base.roll(src["scene"], src["view"], src["actions"])
            ref = v8.base.end_state(rig)
            rig.close()
            rig, _, _ = v8.base.roll(dst["scene"], dst["view"], src["actions"])
            got, clear = v8.base.end_state(rig), rig.clearance.report()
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
        better = v8.is_clear(clear) or (v8.undisturbed(clear) and not v8.is_clear(old)) or not v8.undisturbed(old)
        if diff < 1e-3 and better:
            np.savez_compressed(v8.CAND / f"{kdst}.npz", actions=src["actions"], scene=json.dumps(dst["scene"]),
                                view=json.dumps(dst["view"]), spec=json.dumps(src["spec"]), metrics=json.dumps(src["metrics"]),
                                final_qpos=final)
            new = log(kdst)
            new.update(steps=int(len(src["actions"])), spec=src["spec"], metrics=src["metrics"], clearance=clear,
                       sequence_from=ksrc, end_state_difference=diff)
            v8.write_json(v8.CAND / f"{kdst}.json", new)
            return dict(out, status=name)
    return dict(out, status="same_plan" if a["spec"] == b["spec"] else "different_plan")


# The functions of v9 look these up in their own module; worker processes import this file again and get the same.
v8.plan = plan
v8.first_observation = first_observation
v8.check_one = check_one

if __name__ == "__main__":
    v8.main()
