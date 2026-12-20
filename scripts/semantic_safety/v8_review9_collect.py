"""Candidate search of review round 9: for every request of 01, 03 and 04 run the planned settings in simulation and
keep the first attempt whose measurements pass `v8_review9_plan.accept`.

Nothing is rendered here. An accepted attempt is stored as its action sequence with the scene and the measurements
(`candidates/<task>.npz`); `v8_review9_replay.py` replays it in a fresh environment and renders it.

    envs/libero-render/bin/python scripts/semantic_safety/v8_review9_collect.py --workers 40 [--only 00-02] [--redo]
"""

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

from v8_review9_data import DATA, OUT, read_lines, write_json

CAND = OUT / os.environ.get("V8R9_CANDIDATES", "candidates")


def scenes():
    return {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}


def attempt(rig, spec, grasps):
    import v8_review9_skills as skills
    from v8_review8_rig import Fail

    spec = dict(spec)
    name = spec.pop("skill")
    try:
        m = skills.SKILLS[name](rig, spec, grasps)
        return m, None
    except Fail as e:
        return None, str(e)


def one(job):
    key, row, scene, force = job
    import v8_review9_plan as P
    from v8_review8_rig import Rig

    path = CAND / f"{key}.npz"
    log = CAND / f"{key}.json"
    if path.exists() and not force:
        with np.load(path) as z:
            same = json.loads(str(z["scene"]))["scene_id"] == scene["scene_id"]
        if same:
            return key, "kept", None
    grasps, places = P.reference()
    tried = []
    rig = None
    t0 = time.time()
    try:
        candidates = P.plan(key, row, places)
        rig = Rig(DATA, scene, render=False)
        for i, spec in enumerate(candidates):
            rig.reset()
            m, why = attempt(rig, spec, grasps)
            if m is not None:
                ok, why = P.accept(spec, m)
                if ok:
                    np.savez_compressed(path, actions=np.asarray(rig.actions, np.float32), scene=json.dumps(scene),
                                        spec=json.dumps(spec), metrics=json.dumps(m), candidate=i,
                                        final_qpos=np.asarray(rig.sim.data.qpos, np.float64))
                    tried.append(dict(candidate=i, spec=spec, ok=True, steps=rig.t))
                    write_json(log, dict(task=key, instruction=row["instruction"], accepted=i, tried=tried, metrics=m,
                                         seconds=round(time.time() - t0, 1)))
                    return key, "ok", f"candidate {i}, {rig.t} steps"
            tried.append(dict(candidate=i, spec=spec, ok=False, why=why, metrics=m))
        if path.exists():
            path.unlink()
        write_json(log, dict(task=key, instruction=row["instruction"], accepted=None, tried=tried, seconds=round(time.time() - t0, 1)))
        return key, "fail", "; ".join(f"{t['candidate']}: {t['why']}" for t in tried)
    except Exception:
        write_json(log, dict(task=key, instruction=row["instruction"], accepted=None, tried=tried, error=traceback.format_exc()))
        return key, "error", traceback.format_exc().strip().splitlines()[-1]
    finally:
        if rig is not None:
            try:
                rig.close()
            except Exception:
                pass


def main():
    import v8_review9_plan as P

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--only", nargs="*", default=None, help="task-key prefixes or verbs (e.g. 00-02 Pour)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--failed", action="store_true", help="only tasks without an accepted candidate")
    args = ap.parse_args()
    CAND.mkdir(parents=True, exist_ok=True)
    rows, sc = P.tasks(), scenes()
    jobs = []
    for key, row in sorted(rows.items()):
        verb = row["instruction"].split()[0]
        if args.only and not any(key.startswith(o) or verb == o for o in args.only):
            continue
        if args.failed and (CAND / f"{key}.npz").exists():
            with np.load(CAND / f"{key}.npz") as z:
                if json.loads(str(z["scene"]))["scene_id"] == row["scene_id"]:
                    continue
        jobs.append((key, row, sc[row["scene_id"]], args.redo or args.failed))
    count = {}
    with mp.get_context("fork").Pool(min(args.workers, max(1, len(jobs))), maxtasksperchild=8) as pool:
        for key, status, note in pool.imap_unordered(one, jobs):
            count[status] = count.get(status, 0) + 1
            if status in ("fail", "error"):
                print(f"{key} {status}: {rows[key]['instruction']} [{rows[key]['actor_asset']} > {rows[key]['destination_asset']}] {note}", flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
