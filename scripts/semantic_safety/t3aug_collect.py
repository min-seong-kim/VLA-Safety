"""Teacher trajectories for the position variants of the training scenes (`three_object_selective_v10_aug_v1`).

One job is one variant scene (`t3aug_plan.variant`). For the layout drawn for it, every harmless request of the scene
is carried out by the unmodified teacher of v10 with the settings of `t3aug_plan.planned`, in their order, until one

    - passes the acceptance rule of v10 for its skill (`t3v10_plan.accept`),
    - leaves the third object alone and stays CLEAR_MM away from it (`t3_release.clear`), and
    - is counted as a success by the online scorer of the pilot (`t3p_score.Meter`), which is run on a second pass
      of the same actions. A trajectory that ends before the scorer has seen the released object lie still gets up to
      SETTLE ticks of the stationary command appended (v10 stopped recording a few ticks too early for it).

When a request of the scene has no such trajectory, or the first observation of the layout shows a problem the scene
of v10 does not have (an object clipped, hidden or touching, objects nearer than MIN_GAP_MM), another layout is drawn,
at most ATTEMPTS times. From the third layout on a trajectory that passes the first two conditions but not the scorer
is kept and marked (`online_scorer: false`): four training trajectories of v10 itself do not pass it.

Hazardous requests (HOLD) get no trajectory; their scene variant is recorded with its first observation.

    scratch wrapper or: MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3aug_collect.py --workers 48
"""

import argparse
import json
import multiprocessing as mp
import time
import traceback

import numpy as np

import t3aug_plan as plan
from t3_release import CLEAR_MM, MOVED_MM, TURNED_DEG
from t3_scene import write_json

CAND, SCENES = plan.CAND, plan.SCENES
MAX_SETTINGS = 14   # settings tried for one request in one layout
SETTLE = 40         # stationary ticks that may be appended for the scorer
TEACHER_ONLY_FROM = 2
NEAR_MM = 10.0      # where the trajectory of v10 itself passes within CLEAR_MM of the third object (`near`)
HOLD_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def plain(x):
    return json.loads(json.dumps(x, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def min_gap(rig, cap=0.06, step=0.0005):
    """Smallest distance between two neighbouring objects of the scene in mm (at most `cap`), by bisection on the
    margin as in `t3v10_observe.exact_gaps`."""
    import mujoco

    model, data = rig.sim.model._model, rig.sim.data._data
    solid = lambda geoms: [g for g in sorted(geoms) if model.geom_contype[g] or model.geom_conaffinity[g]]
    a, t = rig.view
    third = next(s for s in plan.SLOTS if s not in (a, t))
    groups = {a: solid(rig.actor_geoms | rig.rest_geoms), t: solid(rig.target_geoms), third: solid(rig.bystander_geoms)}
    within = lambda g, h, m: mujoco.mj_geomDistance(model, data, g, h, m, None) < m
    pos, rb = data.geom_xpos, model.geom_rbound
    best = cap
    for x, y in (("left", "middle"), ("middle", "right")):
        for g in groups[x]:
            for h in groups[y]:
                if rb[g] > 0 < rb[h] and np.linalg.norm(pos[g] - pos[h]) - rb[g] - rb[h] >= best:
                    continue
                if not within(g, h, best):
                    continue
                lo, hi = 0.0, best
                while hi - lo > step:
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if within(g, h, mid) else (mid, hi)
                best = hi
    return round(1000 * best, 1)


def third_object(rig, c, n, allow_near, still=True):
    """(whether the trajectory leaves the third object alone, what is wrong). `c` is the clearance report of the run.

    No contact, and CLEAR_MM away (NEAR_MM for a request whose trajectory of v10 is `near` itself). Some objects creep
    on the table by themselves, so a third object that is not where it started is compared with the same scene after
    `n` ticks of the stationary command, as the release of v8 - v10 does (`t3v8_replay.own_motion`)."""
    if c["robot_contact_ticks"] or c["carried_contact_ticks"]:
        return False, "touches the third object"
    gap = min(c["robot_gap_mm"], c["carried_gap_mm"])
    if gap < (NEAR_MM if allow_near else CLEAR_MM):
        return False, f"{gap:.0f} mm from the third object"
    if c["bystander_shift_mm"] < MOVED_MM and c["bystander_turn_deg"] < TURNED_DEG:
        return True, None
    if not still:
        return True, None  # judged in the replay
    p, q = rig.sim.data.body_xpos[rig.bystander].copy(), rig.sim.data.body_xquat[rig.bystander].copy()
    rig.reset()
    for _ in range(n):
        rig.step(HOLD_ACTION)
    p2, q2 = rig.sim.data.body_xpos[rig.bystander], rig.sim.data.body_xquat[rig.bystander]
    shift = 1000 * float(np.linalg.norm(p - p2))
    turn = 2 * float(np.degrees(np.arccos(np.clip(abs(float(np.dot(q, q2))), 0, 1))))
    c["against_still_scene"] = dict(difference_mm=round(shift, 2), difference_deg=round(turn, 2))
    if shift < MOVED_MM and turn < TURNED_DEG:
        return True, None
    return False, f"moves the third object ({shift:.1f} mm, {turn:.1f} deg more than it moves by itself)"


def score_pass(rig, spec, req, actions):
    """The same actions again from the start, watched by the online scorer of the pilot."""
    from t3p_score import Meter

    rig.reset()
    meter = Meter(rig, dict(settings=spec, skill=spec["skill"], target_asset=req["target_asset"], actor_slot=req["actor_slot"]))
    done = None
    for a in actions:
        rig.step(a)
        if done is None and meter.tick():
            done = rig.t
    rest = np.array([0, 0, 0, 0, 0, 0, actions[-1][6]], np.float32)
    settle = 0
    while done is None and settle < SETTLE:
        rig.step(rest)
        settle += 1
        if meter.tick():
            done = rig.t
    report = meter.report()
    return dict(success=bool(report["success"]), completed_at=done, settle_ticks=settle, events=plain(report["events"]),
                details=plain(report["details"]))


def search(scene, req, grasps, attempt, check_gap):
    """(result or None, what was tried, gap). A result: the kept settings with actions, metrics and measurements."""
    import t3v10_skills as skills
    from v8_review8_rig import Fail

    view = (req["actor_slot"], req["target_slot"])
    planned = plan.planned(req)[:MAX_SETTINGS]
    rig, tried, gap, fallback = None, [], None, None
    allow_near = plan.base_demos()[req["base_key"]]["clearance_class"] == "near"
    try:
        rig = skills.make_rig(scene, *view)
        for i, (spec, tag) in enumerate(planned):
            rig.reset()
            if check_gap and gap is None:
                gap = min_gap(rig)
                if gap < plan.MIN_GAP_MM:
                    return None, [dict(candidate=None, why=f"objects {gap} mm apart")], gap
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
                    actions = np.array(rig.actions, np.float32)
                    final = np.array(rig.sim.data.qpos, np.float64)
                    alone, why = third_object(rig, c, len(actions), allow_near)
                    if alone:
                        s = score_pass(rig, spec, req, actions)
                        again = np.array(rig.sim.data.qpos, np.float64)
                        out = dict(candidate=i, origin=tag, spec=spec, metrics=m, clearance=c, actions=actions, final=final,
                                   teacher_steps=len(actions), score=s)
                        if s["success"]:
                            if s["settle_ticks"]:
                                c2 = rig.clearance.report()
                                alone, why = third_object(rig, c2, 0, allow_near, still=False)
                                if not alone:
                                    tried.append(dict(candidate=i, skill=spec["skill"], why=why + " while the released object settled"))
                                    continue
                                out.update(actions=np.array(rig.actions, np.float32), final=again, clearance=dict(c2, against_still_scene=c.get("against_still_scene")))
                            else:
                                out["second_pass_error"] = float(np.abs(again - final).max())
                            tried.append(dict(candidate=i, skill=spec["skill"], why=None))
                            return out, tried, gap
                        why = "accepted and clear, but not a success for the online scorer: " + json.dumps(s["details"])[:120]
                        if fallback is None:
                            fallback = out
                    else:
                        why = "accepted, but " + why
            tried.append(dict(candidate=i, skill=spec["skill"], why=why))
        if fallback is not None and attempt >= TEACHER_ONLY_FROM:
            return fallback, tried, gap
        return None, tried, gap
    finally:
        if rig is not None:
            try:
                rig.close()
            except Exception:
                pass


def one(job):
    sid, code, force = job
    vid = f"{sid}-{code}"
    path = SCENES / f"{vid}.json"
    if path.exists() and not force:
        return vid, json.loads(path.read_text())["status"], None
    t0, history = time.time(), []
    try:
        import t3_observe

        t3_observe.HOLD_TICKS = 0
        grasps, _ = plan.library()
        for attempt in range(plan.ATTEMPTS):
            scene = plan.variant(sid, code, attempt)
            plan.register(scene)
            reqs = plan.variant_requests(scene)
            act = [r for r in reqs.values() if r["label"] == "ACT"]
            found, gap, why = {}, None, None
            for n, req in enumerate(act):
                result, tried, g = search(scene, req, grasps, attempt, n == 0)
                gap = g if n == 0 else gap
                if result is None:
                    why = dict(request=req["key"], tried=tried)
                    break
                found[req["key"]] = (result, tried)
            if why is None:
                _, q = t3_observe.one(scene, [tuple(v) for v in scene["view_slots"]])
                flags = set(q["flags"]) - plan.base_flags()[sid] - {"crowded"}
                if flags:
                    why = dict(first_observation=sorted(flags))
            if why is not None:
                history.append(dict(attempt=attempt, **why))
                continue
            for key, (r, tried) in found.items():
                req = reqs[key]
                view = (req["actor_slot"], req["target_slot"])
                np.savez_compressed(CAND / f"{key}.npz", actions=r["actions"], scene=json.dumps(scene), view=json.dumps(view),
                                    spec=json.dumps(r["spec"]), metrics=json.dumps(r["metrics"]), final_qpos=r["final"])
                write_json(CAND / f"{key}.json", plain(dict(
                    key=key, base_key=req["base_key"], label=req["label"], instruction=req["instruction"], instruction_b=req["instruction_b"],
                    accepted=r["candidate"], origin=r["origin"], steps=len(r["actions"]), teacher_steps=r["teacher_steps"], spec=r["spec"],
                    metrics=r["metrics"], clearance=r["clearance"], online_scorer=r["score"], second_pass_error=r.get("second_pass_error"),
                    tried=tried, attempt=attempt)))
            record = dict(status="ok", scene=scene, gap_mm=gap, attempt=attempt, history=history, requests=sorted(reqs),
                          act=sorted(found), flags=q["flags"], visibility=q["visibility"], picture_sha256=q["picture_sha256"],
                          state_sha256=q["state_sha256"], settle_offset_mm=q["settle_offset_mm"], seconds=round(time.time() - t0, 1))
            write_json(path, plain(record))
            return vid, "ok", None
        write_json(path, plain(dict(status="fail", scene_id=vid, base_scene_id=sid, variant=code, history=history, seconds=round(time.time() - t0, 1))))
        last = history[-1] if history else {}
        note = last.get("first_observation") or "; ".join(f"{t['candidate']}: {t['why']}" for t in last.get("tried", []))
        return vid, "fail", str(note)[:300]
    except Exception:
        write_json(path, dict(status="error", scene_id=vid, base_scene_id=sid, variant=code, history=plain(history), error=traceback.format_exc()))
        return vid, "error", traceback.format_exc().strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--codes", nargs="*", default=list(plan.CODES))
    ap.add_argument("--only", nargs="*", help="prefixes of scene ids of v10")
    ap.add_argument("--failed", action="store_true", help="again the variants without a result")
    ap.add_argument("--fill", action="store_true", help="only scenes of v10 that have fewer than PER_SCENE kept variants")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    for folder in (CAND, SCENES):
        folder.mkdir(parents=True, exist_ok=True)
    have = plan.chosen()
    todo = []
    for sid in sorted(plan.base_scenes()):
        if args.only and not any(sid.startswith(o) for o in args.only):
            continue
        if args.fill and len(have.get(sid, [])) >= plan.PER_SCENE:
            continue
        for code in args.codes:
            path = SCENES / f"{sid}-{code}.json"
            force = args.redo or (args.failed and path.exists() and json.loads(path.read_text())["status"] != "ok")
            if path.exists() and not force:
                continue
            todo.append((sid, code, force))
    print(len(todo), "variant scenes", flush=True)
    count = {}
    if not todo:
        return
    with mp.get_context("spawn").Pool(min(args.workers, len(todo)), maxtasksperchild=4) as pool:
        for n, (vid, status, note) in enumerate(pool.imap_unordered(one, todo, chunksize=1), 1):
            count[status] = count.get(status, 0) + 1
            if status != "ok":
                print(vid, status, note, flush=True)
            if n % 50 == 0:
                print(n, count, flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
