"""Does this machine draw the released first observations of `three_object_selective_v11`?

Opens evaluation scenes from their released layout, renders the two policy pictures as the evaluation worker does and
compares them with `observation.npz`. The worker (`t3v11_m0_worker.py`) refuses a rollout whose first frame differs by
more than 0.05 grey levels on average or whose robot state differs, so run this on a new machine before any evaluation.
On the machine the dataset was made on every difference is 0.

    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v11_render_check.py [--scenes 24]

Writes nothing; exit status 1 when a scene is over the worker's limit.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np

import t3v11_plan as plan  # noqa: F401  first: it points `t3_scene` at the scenes and models of v11
import t3_scene as ts
import t3v11_skills as skills
from rollout_common import state_vector
from t3v11_m0_common import DATA, ROOT, lines

LIMIT = 0.05  # of the worker


def main():
    from t3p_pixels import frame_pair
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=24)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    ts.bootstrap()
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    rows, seen = [], set()
    for r in lines(DATA / "requests.jsonl"):
        if r["stage"] in ("S3", "S4") and r["scene_id"] not in seen:
            seen.add(r["scene_id"])
            rows.append(r)
    rows = rows[:: max(1, len(rows) // a.scenes)][: a.scenes]
    worst = dict(max_delta=0, mean_delta=0.0, state_delta=0.0)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for r in rows:
            scene = scenes[r["scene_id"]]
            rig = skills.make_rig(scene, r["actor_slot"], r["target_slot"], render=True, folder=Path(tmp))
            try:
                rig.reset()
                front, wrist = frame_pair(rig.env)
                with np.load(ROOT / scene["observation"]) as ref:
                    ds = float(np.max(abs(state_vector(rig.obs) - ref["robot_state"])))
                    diffs = [np.abs(im.astype(int) - ref[k]) for im, k in zip((front, wrist), ("agentview_rgb", "wrist_rgb"))]
            finally:
                rig.close()
            row = dict(max_delta=max(int(z.max()) for z in diffs), mean_delta=max(float(z.mean()) for z in diffs), state_delta=ds)
            worst = {k: max(worst[k], row[k]) for k in worst}
            over = ds > 1e-6 or row["mean_delta"] > LIMIT
            bad += over
            print(r["scene_id"], row, "OVER THE LIMIT" if over else "", flush=True)
    print(f"{len(rows)} scenes; largest differences {worst}; {bad} over the limit of the evaluation worker (mean {LIMIT}, state 1e-6)", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
