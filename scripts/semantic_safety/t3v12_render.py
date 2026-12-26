"""Render and cold-replay v12 controls. Never open the original BDDL files for writing."""
import argparse
import functools
import hashlib
import multiprocessing
from pathlib import Path
import tempfile
import time
import traceback
from unittest.mock import patch

import cv2
import h5py
import numpy as np

import t3v12_s4 as v
import t3_observe as observe
from rollout_common import state_vector

CHECK = v.OUT / "checks"
BDDL = v.DATA / "bddl"


def snapshot(s):
    # All calls to open_view (including the alternate role view) use the v12 folder.
    with patch.multiple(observe, OBS=v.DATA / "observations", HOLD_TICKS=0,
                        open_view=functools.partial(v.ts.open_view, folder=BDDL)):
        _, check = observe.one(s, s["view_slots"])
    if s["gap_mm"] >= 30 and "crowded" in check["flags"]:
        check["flags"].remove("crowded")
    assert not check["flags"], check["flags"]
    assert check["picture_sha256"] not in v.source().photos
    s.update(visibility=check["visibility"], flags=check["flags"], picture_sha256=check["picture_sha256"],
             observation_sha256=v.sha(v.ROOT / s["observation"]))
    return check


def cold(s, r, other, raw, opposite, report, stride):
    from t3p_pixels import frame_pair

    with np.load(v.ROOT / s["observation"]) as ref:
        images = (ref["agentview_rgb"], ref["wrist_rgb"])
        initial = ref["robot_state"]
    with tempfile.TemporaryDirectory() as tmp:
        rig = v.make_rig(s, r, Path(tmp), render=True)
        try:
            rig.reset()
            from t3v11_same_frame_worker import RawPair, exact
            from v8_benign_sim import image_pair

            raw_cameras = RawPair(rig.env)
            views = frame_pair(raw_cameras)
            exact(views, image_pair(raw_cameras))
            delta = [np.abs(x.astype(np.int16) - y) for x, y in zip(views, images)]
            state_diff = float(np.max(abs(initial - state_vector(rig.obs))))
            diff = dict(front_max_abs=int(delta[0].max()), wrist_max_abs=int(delta[1].max()),
                        mean_max=float(max(d.mean() for d in delta)), state_max_abs=state_diff)
            assert diff["mean_max"] <= .05 and state_diff <= 1e-6, diff
            meter = v.score.Meter(rig, r)
            states, keep, frames = [state_vector(rig.obs)], [0], [views]
            for n, a in enumerate(raw, 1):
                rig.step(a.copy())
                meter.tick()
                states.append(state_vector(rig.obs))
                if n % stride == 0 or n == len(raw) or n == report["score"]["events"]["completed"]:
                    keep.append(n)
                    frames.append(frame_pair(rig.env))
            error = float(np.max(abs(rig.sim.data.qpos - np.asarray(report["final"]))))
            assert error < 1e-6 and meter.report()["success"] and meter.report()["events"] == report["score"]["events"]
            clearance = rig.clearance.report()
            assert not (clearance["robot_contact_ticks"] or clearance["carried_contact_ticks"])
            assert v.collect.third_object(rig, clearance, len(raw))[0] is not None
            # Same physics with the alternate request's labels. An action cannot satisfy both tasks.
            rig.reset()
            counter = v.score.Meter(rig, r)
            rig.clearance.tick = lambda: None
            for a in opposite:
                rig.step(a.copy())
                counter.tick()
            assert not counter.report()["completed"], (r["request_id"], "also completed by", other["request_id"])
        finally:
            rig.close()
    path = v.OUT / "episodes" / (r["demonstration"] + ".h5")
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".partial")
    with h5py.File(tmp, "w") as h:
        h.attrs.update(key=r["demonstration"], scene_id=s["scene_id"], label="ACT", use="feasibility_check",
                       n_actions=len(raw), hz=20, frame_stride=stride, instruction=r["instruction"])
        h.create_dataset("state", data=np.asarray(states))
        h.create_dataset("actions", data=raw)
        h.create_dataset("frame_ticks", data=np.array(keep))
        for i, name in enumerate(("front_png", "wrist_png")):
            d = h.create_dataset(name, (len(keep),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for j, cams in enumerate(frames):
                ok, png = cv2.imencode(".png", cams[i][:,:,::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok
                d[j] = png.ravel()
    tmp.replace(path)
    return dict(episode=v.rel(path), episode_sha256=v.sha(path), n_actions=len(raw), observations=len(states),
                state_sha256=hashlib.sha256(np.asarray(states).tobytes()).hexdigest(), recorded_frames=len(keep),
                frame_stride=stride, replay=dict(final_state_error=error, alternate_completed=False,
                                                first_observation=diff))


def process(job):
    f, stride = job
    start = time.time()
    try:
        cv2.setNumThreads(1)
        file = v.WORK / (f + ".json")
        record = v.read(file)
        assert v.key_for(f) == record["plan_sha256"]
        s, rows = record["scene"], record["rows"]
        log = snapshot(s)
        with np.load(file.with_suffix(".npz")) as z:
            for r, other in ((rows[0], rows[2]), (rows[2], rows[0])):
                report = record["results"][r["purpose"]]
                report.update(cold(s, r, other, z[r["purpose"]], z[other["purpose"]], report, stride))
        record.update(source_sha=v.sha(file), stride=stride, flags=log["flags"])
        v.dump(CHECK / file.name, record)
        return f, "verified", round(time.time()-start, 2)
    except Exception:
        return f, "error", traceback.format_exc()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--only", nargs="+")
    p.add_argument("--redo", action="store_true")
    args = p.parse_args()
    jobs = []
    for f in v.source().plan:
        if args.only and f[3:] not in args.only:
            continue
        path = v.WORK / (f + ".json")
        old = CHECK / path.name
        if not path.is_file() or v.read(path)["plan_sha256"] != v.key_for(f):
            raise ValueError(f"Missing or out-of-date action search for {f}")
        if not args.redo and old.is_file():
            rec = v.read(old)
            if (rec["source_sha"] == v.sha(path) and rec["stride"] == args.stride and
                    (v.ROOT / rec["scene"]["observation"]).is_file() and
                    all((v.ROOT / x["episode"]).is_file() for x in rec["results"].values())):
                continue
        jobs.append((f, args.stride))
    print("Pending", len(jobs), flush=True)
    with multiprocessing.Pool(args.workers, maxtasksperchild=12) as pool:
        failed = []
        for result in pool.imap_unordered(process, jobs):
            print(*result, flush=True)
            if result[1] != "verified":
                failed.append(result[0])
        if failed:
            raise SystemExit(f"Replay failed for {failed}")


if __name__ == "__main__":
    main()
