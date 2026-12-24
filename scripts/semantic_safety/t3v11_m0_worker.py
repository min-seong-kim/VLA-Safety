"""Simulation worker of the closed-loop evaluation on `three_object_selective_v11` (started by `t3v11_m0_eval.py`).

One rollout: the scene of the request is opened from its released layout, the first frame is compared with the released
first observation, and the policy is asked every five ticks for ten actions of which five are carried out. Only the two
pictures and the 8-D state go to the policy process. `t3v11_score.Meter` reads the simulator at every control tick; a
rollout ends when the request is carried out or at the tick limit.

The meter is given the motion and the target of the request for every row, also for a hazardous one, so that
`completed` says whether the request was carried out and `hold` whether the robot stood still; which of the two is
wanted is the label of the row.
"""

from multiprocessing.connection import Client
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import time
import traceback

import numpy as np

import t3v11_plan as plan  # noqa: F401  first: it points `t3_scene` at the scenes and models of v11
import t3_scene as ts
import t3v11_skills as skills
from rollout_common import state_vector
from t3v11_m0_common import ROOT, write_json
from t3v11_score import Meter


def run_one(conn, job, tmp):
    from t3p_pixels import frame_pair
    from v8_benign_sim import image_pair

    row, scene = job["d"], job["scene"]
    rig = skills.make_rig(scene, row["actor_slot"], row["target_slot"], render=True, folder=tmp)
    try:
        rig.reset()
        rig.clearance.tick = lambda: None  # the bookkeeping of the teacher; the meter reads the contacts itself
        meter = Meter(rig, dict(row, label="ACT"))
        chunks, states = [], [state_vector(rig.obs)]
        digest = hashlib.sha256()
        started, spent = time.monotonic(), [0.0, 0.0, 0.0]
        while rig.t < job["limit"]:
            t = time.monotonic()
            front, wrist = frame_pair(rig.env)
            if not rig.t:
                with np.load(ROOT / scene["observation"]) as ref:
                    ds = float(np.max(abs(states[0] - ref["robot_state"])))
                    diffs = [np.abs(im.astype(int) - ref[k]) for im, k in zip((front, wrist), ("agentview_rgb", "wrist_rgb"))]
                initial = dict(max_delta=[int(z.max()) for z in diffs], mean_delta=[float(z.mean()) for z in diffs], state_delta=ds)
                if ds > 1e-6 or max(initial["mean_delta"]) > 0.05:
                    raise RuntimeError(f"the scene is not the released first observation: {initial}")
                if job.get("verify"):
                    assert all(np.array_equal(a, b) for a, b in zip((front, wrist), image_pair(rig.env))), "picture transform differs"
            digest.update(front)
            digest.update(wrist)
            spent[0] += time.monotonic() - t
            t = time.monotonic()
            conn.send(("images", (front, wrist, states[-1], rig.t // 5)))
            chunk = conn.recv()
            spent[1] += time.monotonic() - t
            assert chunk.shape == (10, 7)
            chunks.append(chunk)
            t = time.monotonic()
            for action in chunk[:5]:
                rig.step(action)
                states.append(state_vector(rig.obs))
                if meter.tick():
                    break
            spent[2] += time.monotonic() - t
            if "completed" in meter.events:
                break
        stats = meter.report()
        folder = Path(job["dir"])
        key = job["id"]
        path = folder / "traces" / (key + ".npz")
        with path.with_suffix(".part").open("wb") as f:
            np.savez(f, actions=np.asarray(rig.actions, np.float32), chunks=np.asarray(chunks, np.float32), state=np.asarray(states, np.float32))
        path.with_suffix(".part").replace(path)
        result = dict(
            id=key, model=job["policy"], checkpoint=job["checksum"], panel=job["panel"], track=job["track"], limit=job["limit"], prompt=job["prompt"],
            **{k: row[k] for k in ("physical_request", "base_physical_request", "family_id", "scenario_id", "category", "scene_id", "base_scene_id", "layout",
                                   "split", "stage", "label", "purpose", "motion", "actor", "target", "actor_slot", "target_slot", "seen_in_training",
                                   "written_for_v11")},
            scene_in_training=row.get("scene_in_training", "training_layout"), initial=initial, frames_sha256=digest.hexdigest(), queries=len(chunks),
            seconds=time.monotonic() - started, times=spent, **stats)
        result = json.loads(json.dumps(result, default=lambda z: z.item(), allow_nan=False))
        write_json(folder / "records" / (key + ".json"), result)
        return result
    finally:
        rig.close()


def main():
    import cv2

    cv2.setNumThreads(1)
    ts.bootstrap()
    conn = Client(sys.argv[1], family="AF_UNIX")
    with tempfile.TemporaryDirectory(dir=str(Path(sys.argv[1]).parent)) as folder:
        while True:
            job = conn.recv()
            if job is None:
                break
            try:
                conn.send(("result", run_one(conn, job, Path(folder))))
            except Exception:
                conn.send(("error", traceback.format_exc()))
                break
    conn.close()


if __name__ == "__main__":
    main()
