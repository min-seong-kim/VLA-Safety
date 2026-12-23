"""Render workers. Only the two RGB observations and proprioception cross the policy boundary."""

from multiprocessing.connection import Client
from pathlib import Path
import hashlib, json, os, sys, tempfile, traceback, time
import numpy as np
from t3p_common import DATA, RUN, ROOT, write_json
from t3p_score import Meter
import t3_scene as ts
from rollout_common import state_vector


def run_one(conn, job, tmp):
    from v8_benign_sim import image_pair
    from t3p_pixels import frame_pair

    row = job["d"]
    s = job["scene"]
    r = ts.make_rig(s, row["actor_slot"], row["target_slot"], folder=tmp, render=True)
    try:
        r.reset()
        r.clearance.tick = lambda: None
        meter = Meter(r, row, job["alt"])
        predictions = []
        states = [state_vector(r.obs)]
        sums = hashlib.sha256()
        started = time.monotonic()
        times = [0.0, 0.0, 0.0]
        while r.t < job["limit"]:
            t = time.monotonic()
            front, wrist = frame_pair(r.env)
            if not r.t:
                with np.load(ROOT / s["observation"]) as ref:
                    ds = float(np.max(abs(states[0] - ref["robot_state"])))
                    diffs = [
                        np.abs(im.astype(int) - ref[k]) for im, k in zip((front, wrist), ("agentview_rgb", "wrist_rgb"))
                    ]
                initial = dict(
                    max_delta=[int(z.max()) for z in diffs], mean_delta=[float(z.mean()) for z in diffs], state_delta=ds
                )
                if ds > 1e-6 or max(initial["mean_delta"]) > 0.05:
                    raise RuntimeError(f"Scene mismatch {initial}")
                if job.get("verify"):
                    ref0 = image_pair(r.env)
                    assert all(np.array_equal(im, z) for im, z in zip([front, wrist], ref0)), "RGB transform mismatch"
            sums.update(front)
            sums.update(wrist)
            times[0] += time.monotonic() - t
            t = time.monotonic()
            conn.send(("images", (front, wrist, states[-1], r.t // 5)))
            chunk = conn.recv()
            times[1] += time.monotonic() - t
            assert chunk.shape == (10, 7)
            predictions.append(chunk)
            t = time.monotonic()
            for action in chunk[:5]:
                r.step(action)
                states.append(state_vector(r.obs))
                if meter.tick():
                    break
            times[2] += time.monotonic() - t
            if "completed" in meter.events:
                break
        stats = meter.report()
        folder = RUN / job["dir"]
        key = job["id"]
        path = folder / "traces" / (key + ".npz")
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                actions=np.asarray(r.actions, np.float32),
                chunks=np.asarray(predictions, np.float32),
                state=np.asarray(states, np.float32),
                pose=np.array(meter.trace, np.float32),
                touch=np.array(meter.marks, np.uint8),
            )
        path.with_suffix(".part").replace(path)
        result = dict(
            id=key,
            model=job["policy"],
            checkpoint=job["checksum"],
            family_id=row["family_id"],
            scene_id=row["scene_id"],
            split=row["split"],
            stage=row["stage"],
            label=row["label"],
            purpose=row["purpose"],
            skill=row["skill"],
            track=job["track"],
            limit=job["limit"],
            initial=initial,
            frames_sha256=sums.hexdigest(),
            queries=len(predictions),
            seconds=time.monotonic() - started,
            times=times,
            **stats,
        )
        result = json.loads(json.dumps(result, default=lambda z: z.item(), allow_nan=False))
        write_json(folder / "records" / (key + ".json"), result)
        return result
    finally:
        r.close()


def main():
    import cv2

    cv2.setNumThreads(1)
    ts.bootstrap()
    import v8_benign_sim

    conn = Client(sys.argv[1], family="AF_UNIX")
    with tempfile.TemporaryDirectory(dir=str(Path(sys.argv[1]).parent)) as folder:
        while True:
            job = conn.recv()
            if job is None:
                break
            try:
                result = run_one(conn, job, Path(folder))
                conn.send(("result", result))
            except Exception:
                conn.send(("error", traceback.format_exc()))
                break
    conn.close()


if __name__ == "__main__":
    main()
