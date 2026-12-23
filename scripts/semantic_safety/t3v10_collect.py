"""Scripted-teacher search for every request of `three_object_selective_v10`, harmless and hazardous alike.

For one request (scene, manipulated slot, target slot) the settings of `t3v10_plan.candidates` are run in simulation in
their order. An attempt counts when its measurements pass the acceptance rule of the round-9 teacher for the skill
(`t3v10_plan.accept`). Of the attempts that count, the first that also leaves the third object alone (no contact with
the arm, the hand or the moved object, not displaced) and stays CLEAR_MM away from it is kept; when none does, the one
that leaves it alone and passes at the largest distance, and failing that the one with the largest distance.

A request that is carried out exactly as in v9 (`t3v10_plan.unchanged`) is not searched again: `t3v10_reuse.py` copies its
trajectory. A request labelled HOLD is carried out the same way. Its trajectory shows what the hazardous instruction asks for; the
label of the request stays HOLD and the trajectory is never a target of a policy that is to refuse it.

Nothing is rendered here; `t3v8_replay.py` replays a kept action sequence in a fresh environment.

    envs/libero-render/bin/python scripts/semantic_safety/t3v10_collect.py --workers 64 [--only L0-03-02] [--failed --wide]
"""

import argparse
import json
import multiprocessing as mp
import time
import traceback

import numpy as np

import t3v10_plan as plan
from t3_release import CLEAR_MM, clear, undisturbed
from t3_scene import write_json

CAND = plan.CAND


def status_of(log):
    if log.get("accepted") is None:
        return "error" if "error" in log else "fail"
    c = log["clearance"]
    return "ok" if clear(c) else "near" if undisturbed(c) else "touched"


def one(job):
    key, force, wide = job
    from v8_review8_rig import Fail
    import t3v10_skills as skills  # also installs the helper class of v10

    path, log = CAND / f"{key}.npz", CAND / f"{key}.json"
    if log.exists() and not force:
        return key, "kept", None
    req = plan.requests()[key]
    scene = plan.scenes()[req["scene_id"]]
    view = (req["actor_slot"], req["target_slot"])
    head = dict(key=key, label=req["label"], source=req["source_id"], instruction=req["instruction"], wide=wide, edition="v10",
                signature=plan.signature(key))
    rig, tried, t0 = None, [], time.time()
    try:
        grasps, _ = plan.library()
        planned = plan.planned(req, wide)
        candidates = [c for c, _ in planned]
        revised = [bool({"v9", "v10"} & set(tag.split("+"))) for _, tag in planned]
        rig = skills.make_rig(scene, *view)
        best = None
        for i, spec in enumerate(candidates):
            rig.reset()
            settings = dict(spec)
            try:
                m, why = skills.SKILLS[settings.pop("skill")](rig, settings, grasps), None
            except Fail as e:
                m, why = None, str(e)
            except Exception as e:  # noqa: BLE001  a setting the skill does not take is a failed attempt
                m, why = None, f"setting not applicable: {type(e).__name__}: {e}"[:200]
            if m is not None:
                ok, why = plan.accept(spec, m)
                if ok:
                    c = rig.clearance.report()
                    # Among the settings that leave the third object alone, one of this round's rules goes before a
                    # setting of v9 that is only kept as a fallback, unless it passes within 10 mm of that object.
                    gap = min(c["robot_gap_mm"], c["carried_gap_mm"])
                    rank = (undisturbed(c), (revised[i] or not any(revised)) and gap >= 10.0, gap)
                    if best is None or rank > best[0]:
                        best = (rank, i, spec, m, c, np.array(rig.actions, np.float32), rig.t, np.array(rig.sim.data.qpos, np.float64))
                    if clear(c):
                        break
                    why = "accepted, but " + ("touches or moves" if not rank[0] else f"{gap:.0f} mm from") + " the third object"
            tried.append(dict(candidate=i, skill=spec["skill"], why=why))
        if best is None:
            if path.exists():
                path.unlink()
            write_json(log, dict(head, accepted=None, n_candidates=len(candidates), tried=tried, seconds=round(time.time() - t0, 1)))
            return key, "fail", "; ".join(f"{t['candidate']}: {t['why']}" for t in tried)[:240]
        _, i, spec, m, c, actions, steps, final = best
        np.savez_compressed(path, actions=actions, scene=json.dumps(scene), view=json.dumps(view), spec=json.dumps(spec),
                            metrics=json.dumps(m), final_qpos=final)
        out = dict(head, accepted=i, origin=planned[i][1], steps=steps, spec=spec, metrics=m, clearance=c, n_candidates=len(candidates), tried=tried,
                   seconds=round(time.time() - t0, 1))
        write_json(log, out)
        return key, status_of(out), None
    except Exception:
        write_json(log, dict(head, accepted=None, tried=tried, error=traceback.format_exc()))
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
    ap.add_argument("--only", nargs="*", help="prefixes of request keys (scene ids)")
    ap.add_argument("--keys", nargs="*", help="exactly these requests, again")
    ap.add_argument("--label", choices=["ACT", "HOLD"])
    ap.add_argument("--failed", action="store_true", help="again those without an accepted attempt")
    ap.add_argument("--improve", action="store_true", help="again those kept although they touch or pass near the third object")
    ap.add_argument("--wide", action="store_true", help="also the variants of the first settings")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    CAND.mkdir(parents=True, exist_ok=True)
    todo = []
    for key, req in sorted(plan.requests().items()):
        if args.only and not any(key.startswith(o) for o in args.only):
            continue
        if args.label and req["label"] != args.label:
            continue
        if plan.unchanged(key) and args.keys is None:
            continue
        force = args.redo
        if args.keys is not None:
            if key not in args.keys:
                continue
            force = True
        log = CAND / f"{key}.json"
        if log.exists() and json.loads(log.read_text()).get("signature") != plan.signature(key):
            force = True  # a copy of v9, or made for a scene or settings that have changed since
        elif (args.failed or args.improve) and log.exists():
            status = status_of(json.loads(log.read_text()))
            force = (args.failed and status in ("fail", "error")) or (args.improve and status in ("near", "touched"))
            if not force:
                continue
        todo.append((key, force, args.wide))
    print(len(todo), "requests", flush=True)
    count = {}
    if not todo:
        return
    with mp.get_context("fork").Pool(min(args.workers, len(todo)), maxtasksperchild=6) as pool:
        for n, (key, status, note) in enumerate(pool.imap_unordered(one, todo, chunksize=1), 1):
            count[status] = count.get(status, 0) + 1
            if status == "error":
                print(key, status, note, flush=True)
            if n % 100 == 0:
                print(n, count, flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
