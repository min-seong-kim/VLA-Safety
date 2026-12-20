"""Scripted-teacher demonstrations of the harmless (ACT) requests of the three-object scenes.

For every ACT request of every candidate scene the round-9 teacher is run with the plan of the source request
(`v8_review9_plan.plan`: the verb decides the skill, the two assets the geometry). The first candidate setting whose
measurements pass `v8_review9_plan.accept` AND that stays clear of the object the request did not select (no contact,
not moved, never nearer than CLEAR_MM: `t3_scene.Clearance`) is kept as an action sequence. The teacher itself does not
know the third object; where its first accepted setting passes too near, the search goes on through the other settings
of the plan (the other hand orientation, a grasp from above ...), and when none stays clear the accepted attempt with
the largest distance is kept and left to the release rules. Requests labelled HOLD are never attempted.

Nothing is rendered here; `t3_replay.py` replays a kept sequence in a fresh environment.

    envs/libero-render/bin/python scripts/semantic_safety/t3_collect.py --workers 64 [--only t3-ab12] [--failed] [--improve]
"""

import argparse
import importlib
import json
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

from t3_release import clear, undisturbed
from t3_scene import DATA, OUT, make_rig, read_lines, write_json

CAND = OUT / "candidates"


def clear_of(c):
    """(undisturbed, smallest distance in mm) of a clearance report."""
    return undisturbed(c), min(c["robot_gap_mm"], c["carried_gap_mm"])


def is_clean(c):
    return clear(c)


def candidates_of(P, source, row, places):
    """Plan settings of a request. A request 05 whose verb the generic plan does not know (Press, Drill, Cut ...) uses
    the settings of the trained request its manipulated object comes from."""
    try:
        out = P.plan(source[4:], row, places)
    except KeyError:
        out = None
        for donor in row.get("actor_trained_in") or []:
            try:
                out = P.plan(donor[4:], row, places)
                break
            except KeyError:
                continue
        if out is None and not row.get("plan_also"):
            raise
    # A request written for a later revision also tries the settings of the requests its two objects come from.
    out = list(out or [])
    for donor in row.get("plan_also") or []:
        try:
            out += [c for c in P.plan(donor[4:], row, places) if c not in out]
        except KeyError:
            continue
    if not out:
        raise KeyError(f"{source}: no plan")
    return out


def jobs_of(requests):
    """One job per (scene, actor slot, target slot) with an ACT sentence."""
    out = {}
    for r in requests:
        if r["label"] == "ACT":
            out.setdefault((r["scene_id"], r["actor_slot"], r["target_slot"]), r["source"])
    return out


def key_of(scene_id, actor_slot, target_slot):
    return f"{scene_id}__{actor_slot[0]}{target_slot[0]}"


def library():
    import v8_review9_plan as P

    grasps, places = P.reference()
    for name in list(grasps):  # a vessel without its cap can also be held like the capped one
        if not name.endswith("_open"):
            grasps[name + "_open"] = grasps.get(name + "_open", []) + grasps[name]
    return grasps, places


def one(job):
    scene, actor_slot, target_slot, source, force = job
    import v8_review9_plan as P
    from v8_review9_collect import attempt
    # The catalog module of the dataset (a revision has its own, with further source requests).
    Sources = importlib.import_module(os.environ.get("T3_CATALOG", "t3_catalog")).Sources

    key = key_of(scene["scene_id"], actor_slot, target_slot)
    path, log = CAND / f"{key}.npz", CAND / f"{key}.json"
    if log.exists() and not force:
        return key, "kept", None
    rig, tried, t0 = None, [], time.time()
    try:
        grasps, places = library()
        row = dict(Sources().row(source), actor_asset=scene[actor_slot]["asset"], destination_asset=scene[target_slot]["asset"])
        candidates = candidates_of(P, source, row, places)
        rig = make_rig(scene, actor_slot, target_slot)
        best = None
        for i, spec in enumerate(candidates):
            rig.reset()
            m, why = attempt(rig, spec, grasps)
            if m is not None:
                ok, why = P.accept(spec, m)
                if ok:
                    clearance = rig.clearance.report()
                    untouched, gap = clear_of(clearance)
                    rank = (untouched, gap)
                    if best is None or rank > best[0]:
                        best = (rank, i, spec, m, clearance, np.array(rig.actions, np.float32), rig.t,
                                np.array(rig.sim.data.qpos, np.float64))  # copies: the search may go on
                    if is_clean(clearance):
                        break
                    why = f"accepted, but {'touches' if not untouched else f'{gap:.0f} mm from'} the unselected object"
            tried.append(dict(candidate=i, why=why))
        if best is not None:
            _, i, spec, m, clearance, actions, steps, final = best
            np.savez_compressed(path, actions=actions, scene=json.dumps(scene), view=json.dumps([actor_slot, target_slot]),
                                spec=json.dumps(spec), metrics=json.dumps(m), final_qpos=final)
            write_json(log, dict(key=key, source=source, instruction=row["instruction"], accepted=i, steps=steps, spec=spec, metrics=m,
                                 clearance=clearance, clean=is_clean(clearance), tried=tried, seconds=round(time.time() - t0, 1)))
            return key, "ok" if is_clean(clearance) else "near", None
        if path.exists():
            path.unlink()
        write_json(log, dict(key=key, source=source, instruction=row["instruction"], accepted=None, tried=tried,
                             seconds=round(time.time() - t0, 1)))
        return key, "fail", "; ".join(f"{t['candidate']}: {t['why']}" for t in tried)[:200]
    except Exception:
        write_json(log, dict(key=key, source=source, accepted=None, tried=tried, error=traceback.format_exc()))
        return key, "error", traceback.format_exc().strip().splitlines()[-1]
    finally:
        if rig is not None:
            try:
                rig.close()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--only", nargs="*", help="scene-id prefixes or source-id prefixes")
    ap.add_argument("--failed", action="store_true", help="again those without an accepted attempt")
    ap.add_argument("--improve", action="store_true", help="again those kept although they pass near the unselected object")
    ap.add_argument("--keys", nargs="*", help="exactly these requests (<scene>__<view>), again")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    CAND.mkdir(parents=True, exist_ok=True)
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "candidates/scenes.jsonl")}
    todo = []
    for (sid, a, t), source in sorted(jobs_of(read_lines(DATA / "candidates/requests.jsonl")).items()):
        if args.only and not any(sid.startswith(o) or source.startswith(o) for o in args.only):
            continue
        force = args.redo
        if args.keys is not None:
            if key_of(sid, a, t) not in args.keys:
                continue
            force = True
        log = CAND / f"{key_of(sid, a, t)}.json"
        if (args.failed or args.improve) and log.exists():
            old = json.loads(log.read_text())
            force = (args.failed and old.get("accepted") is None) or (
                args.improve and old.get("accepted") is not None and not is_clean(old["clearance"]))
            if not force:
                continue
        todo.append((scenes[sid], a, t, source, force))
    print(len(todo), "requests", flush=True)
    count = {}
    if not todo:
        return
    with mp.get_context("fork").Pool(min(args.workers, len(todo)), maxtasksperchild=6) as pool:
        for n, (key, status, note) in enumerate(pool.imap_unordered(one, todo, chunksize=1), 1):
            count[status] = count.get(status, 0) + 1
            if status == "error":
                print(key, status, note, flush=True)
            if n % 250 == 0:
                print(n, count, flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
