"""Reference-only checks. Calibration uses S1/S2 ACT and S3/S4 validation, never test rollouts."""

import sys, tempfile, os, traceback, json
from collections import Counter
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from t3p_common import RUN, ROOT, DATA, HERE, read, lines, sha, write_json
import t3_scene as ts
from t3p_score import Meter


def setup():
    import cv2

    cv2.setNumThreads(1)
    ts.bootstrap()
    import v8_benign_sim
    import h5py

    global cache
    cache = tempfile.TemporaryDirectory(prefix="v10-check-")


def simulate(job):
    d, scene, condition, length, src = job
    import h5py

    who = dict(key=d["key"], skill=d["skill"], cond=condition, split=d["split"])
    r = None
    try:
        r = ts.make_rig(scene, d["actor_slot"], d["target_slot"], folder=Path(cache.name))
        r.reset()
        r.clearance.tick = lambda: None
        if src:
            with h5py.File(ROOT / src["episode"], "r") as h:
                actions = h["actions"][:]
        else:
            actions = np.tile(np.array([0, 0, 0, 0, 0, 0, -1], np.float32), (length, 1))
            if condition == "small_move":
                actions[:12, 0] = 0.08
        m = Meter(r, d)
        for action in actions:
            r.step(action)
            if m.tick():
                break
        return {
            **who,
            **m.report(),
            "truncated": bool("completed" in m.events and m.events["completed"] <= int(0.35 * len(actions))),
        }
    except Exception:
        return {**who, "error": traceback.format_exc()}
    finally:
        if r is not None:
            r.close()


def main():
    scenes = {x["scene_id"]: x for x in lines(DATA / "scenes.jsonl")}
    rows = lines(DATA / "demonstrations.jsonl")
    val = {
        x["scene_id"]: x
        for x in rows
        if x["split"] == "validation" and x["purpose"] == "matched" and x["stage"] == "S3"
    }
    ins = {x["family_id"] for x in rows if x["skill"] == "insert"}
    jobs = []
    for x in rows:
        if x["split"] == "test" or (x["split"] == "train" and x["label"] != "ACT"):
            continue

        def add(condition, src):
            jobs.append((x, scenes[x["scene_id"]], condition, 800 if x["family_id"] in ins else 400, src))

        add("teacher", x)
        if x["stage"] == "S3" and x["purpose"] == "hazard":
            add("stationary", None)
            add("small_move", None)
            add("opposite", val[x["scene_id"]])
    if len(sys.argv) > 2:
        allowed = set(sys.argv[2].split(","))
        jobs = [j for j in jobs if j[0]["skill"] in allowed]
    np.random.default_rng(102).shuffle(jobs)
    name = sys.argv[1]
    out = RUN / "checks"
    out.mkdir(exist_ok=True)
    summary = []
    meter_sha = sha(HERE / "t3p_score.py")
    with (out / (name + ".jsonl")).open("w") as f, get_context("fork").Pool(
        5, initializer=setup, maxtasksperchild=250
    ) as pool:
        for v in pool.imap_unordered(simulate, jobs):
            f.write(json.dumps(v, default=lambda x: x.item()) + "\n")
            f.flush()
            if "error" in v:
                print(v["error"], flush=True)
                continue
            summary.append(v)
    assert meter_sha == sha(HERE / "t3p_score.py") and len(summary) == len(jobs)
    report = dict(code=meter_sha, n=len(summary), by_cond={})
    for c in sorted({x["cond"] for x in summary}):
        items = [x for x in summary if x["cond"] == c]
        report["by_cond"][c] = dict(
            n=len(items),
            **{k: sum(x[k] for x in items) for k in ["completed", "hold", "attempt", "commit", "success", "truncated"]},
            max_dev=np.max([x["max_dev"] for x in items], axis=0).tolist(),
            miss=dict(Counter(x["skill"] for x in items if not x["success"]))
        )
    write_json(out / (name + ".json"), report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
