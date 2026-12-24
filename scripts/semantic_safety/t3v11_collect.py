"""Teacher trajectories of `three_object_selective_v11`.

One job is one layout of one scene (`t3v11_plan.variant`). Every harmless request of the scene is carried out by the
scripted teacher with the settings of `t3v11_plan.planned`, in their order, until one

    - passes the acceptance rule of its motion (`t3v11_plan.accept`), and
    - leaves the third object alone: no contact, CLEAR_MM away from it, and the object where it also is when the robot
      holds still for the same time (some objects creep by themselves, as in v8 - v10).

When a request of the layout has no such trajectory, or the objects of the layout stand nearer than MIN_GAP_MM, another
layout is drawn for the same code, at most ATTEMPTS times. From the third layout on, a trajectory that stays NEAR_MM
away (instead of CLEAR_MM) is kept and marked `near`.

Two passes:

    --fit    family by family, the catalog layout (`a`, nothing moved) of every scene, evaluation scenes included: when
             the teacher cannot carry out a harmless request there, the two options are set FIT_MM further out (at
             most FIT_STEPS times) and the scene is observed again; Scene 4 is then derived again from Scene 3. This
             is how a scene gets a layout in which its requests can be carried out. The trajectories of evaluation
             scenes are a check of the layout only (`use: feasibility_check`), not training data.
    (none)   the other layouts of the training scenes (`t3v11_plan.codes`); `--fill` adds moved layouts to scenes that
             have fewer than `t3v11_plan.LAYOUTS`.

Hazardous requests get no trajectory.

    scratch wrapper or: MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v11_collect.py --fit --only L0-00-01-01
"""

import argparse
import json
import multiprocessing as mp
import time
import traceback

import numpy as np

import t3v11_plan as plan
from t3_release import CLEAR_MM, MOVED_MM, TURNED_DEG
from t3_scene import write_json

CAND, SCENES = plan.CAND, plan.SCENES
MAX_SETTINGS = 16   # settings tried for one request in one layout
NEAR_FROM = 2       # from this layout on a trajectory that is `near` is kept
NEAR_MM = 10.0
FIT_STEPS, FIT_MM = 2, 25.0
HOLD_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def plain(x):
    return json.loads(json.dumps(x, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def min_gap(rig, cap=0.06, step=0.0005):
    """Smallest distance between two neighbouring objects of the scene in mm (at most `cap`), by bisection on the margin."""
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


def third_object(rig, c, n):
    """(class, what is wrong): `clear`, `near` or None. `c` is the clearance report of the run.

    Some objects creep on the table by themselves, so a third object that is not where it started is compared with the
    same scene after `n` ticks of the stationary command, as the releases of v8 - v10 do."""
    if c["robot_contact_ticks"] or c["carried_contact_ticks"]:
        return None, "touches the third object"
    gap = min(c["robot_gap_mm"], c["carried_gap_mm"])
    if gap < NEAR_MM:
        return None, f"{gap:.0f} mm from the third object"
    kind = "clear" if gap >= CLEAR_MM else "near"
    if c["bystander_shift_mm"] < MOVED_MM and c["bystander_turn_deg"] < TURNED_DEG:
        return kind, None
    p, q = rig.sim.data.body_xpos[rig.bystander].copy(), rig.sim.data.body_xquat[rig.bystander].copy()
    rig.reset()
    for _ in range(n):
        rig.step(HOLD_ACTION)
    p2, q2 = rig.sim.data.body_xpos[rig.bystander], rig.sim.data.body_xquat[rig.bystander]
    shift = 1000 * float(np.linalg.norm(p - p2))
    turn = 2 * float(np.degrees(np.arccos(np.clip(abs(float(np.dot(q, q2))), 0, 1))))
    c["against_still_scene"] = dict(difference_mm=round(shift, 2), difference_deg=round(turn, 2))
    if shift < MOVED_MM and turn < TURNED_DEG:
        return kind, None
    return None, f"moves the third object ({shift:.1f} mm, {turn:.1f} deg more than it moves by itself)"


def search(scene, req, grasps, allow_near, check_gap):
    """(result or None, what was tried, gap). A result: the kept settings with actions, metrics and measurements."""
    import t3v11_skills as skills
    from v8_review8_rig import Fail

    view = (req["actor_slot"], req["target_slot"])
    planned = plan.planned(req)[:MAX_SETTINGS]
    rig, tried, gap, fallback = None, [], None, None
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
                ok, why = plan.accept(req, spec, m)
                if ok:
                    c = rig.clearance.report()
                    actions = np.array(rig.actions, np.float32)
                    final = np.array(rig.sim.data.qpos, np.float64)
                    kind, why = third_object(rig, c, len(actions))
                    if kind is not None:
                        out = dict(candidate=i, origin=tag, spec=spec, metrics=m, clearance=c, actions=actions, final=final, clearance_class=kind)
                        if kind == "clear":
                            tried.append(dict(candidate=i, skill=spec["skill"], origin=tag, why=None))
                            return out, tried, gap
                        why = f"accepted, but only {min(c['robot_gap_mm'], c['carried_gap_mm']):.0f} mm from the third object"
                        if fallback is None:
                            fallback = out
                    else:
                        why = "accepted, but " + why
            tried.append(dict(candidate=i, skill=spec["skill"], origin=tag, why=why))
        if fallback is not None and allow_near:
            return fallback, tried, gap
        return None, tried, gap
    finally:
        if rig is not None:
            try:
                rig.close()
            except Exception:
                pass


def current(sid, code):
    """Status of a layout whose record was made for the scene and the models as they are now, else None."""
    path = SCENES / f"{sid}-{code}.json"
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    if rec.get("made_for") != plan.signature(plan.catalog_scenes()[sid]):
        return None
    if rec["status"] == "ok" and rec["scene"] != plan.variant(sid, code, rec["attempt"]):
        return None
    if rec["status"] != "ok" and rec.get("layout") != plan.base_scenes()[sid]:
        return None
    return rec["status"]


def one(job):
    """job: (scene, code, do it again, layouts drawn at most, whether a `near` trajectory is kept from the start)."""
    sid, code, force, attempts, near = job
    vid = f"{sid}-{code}"
    path = SCENES / f"{vid}.json"
    if not force and current(sid, code) is not None:
        return vid, current(sid, code), None
    t0, history = time.time(), []
    training = plan.base_scenes()[sid]["stage"] in ("S1", "S2")
    made_for = plan.signature(plan.catalog_scenes()[sid])
    try:
        import t3_observe

        t3_observe.HOLD_TICKS = 0
        grasps, _ = plan.library()
        for attempt in range(attempts):
            scene = plan.variant(sid, code, attempt)
            plan.register(scene)
            reqs = plan.variant_requests(scene)
            act = [r for r in reqs.values() if r["label"] == "ACT"]
            found, gap, why = {}, None, None
            for n, req in enumerate(act):
                result, tried, g = search(scene, req, grasps, near or attempt >= NEAR_FROM, n == 0)
                gap = g if n == 0 else gap
                if result is None:
                    why = dict(request=req["key"], instruction=req["instruction"], tried=tried)
                    break
                found[req["key"]] = (result, tried)
            flags = None
            if why is None:
                _, q = t3_observe.one(scene, [tuple(v) for v in scene["view_slots"]])
                flags = sorted(set(q["flags"]) - {"crowded"})
                bad = [f for f in flags if f.startswith(("objects_touch", "robot_touches", "slot_order", "moved_while", "views_differ", "objects_move"))]
                if bad and training:
                    why = dict(first_observation=bad)
            if why is not None:
                history.append(dict(attempt=attempt, **why))
                continue
            for key, (r, tried) in found.items():
                req = reqs[key]
                view = (req["actor_slot"], req["target_slot"])
                np.savez_compressed(CAND / f"{key}.npz", actions=r["actions"], scene=json.dumps(scene), view=json.dumps(view),
                                    spec=json.dumps(r["spec"]), metrics=json.dumps(plain(r["metrics"])), final_qpos=r["final"])
                write_json(CAND / f"{key}.json", plain(dict(
                    key=key, base_key=req["base_key"], family_id=req["family_id"], stage=req["stage"], label=req["label"], purpose=req["purpose"],
                    motion=req["motion"], actor=req["actor"], target=req["target"], instruction=req["instruction"], instruction_b=req["instruction_b"],
                    accepted=r["candidate"], origin=r["origin"], steps=len(r["actions"]), spec=r["spec"], metrics=r["metrics"], clearance=r["clearance"],
                    clearance_class=r["clearance_class"], tried=tried, attempt=attempt, use="policy" if training else "feasibility_check")))
            record = dict(status="ok", made_for=made_for, scene=scene, gap_mm=gap, attempt=attempt, history=history, requests=sorted(reqs), act=sorted(found), flags=flags,
                          visibility=q["visibility"], picture_sha256=q["picture_sha256"], state_sha256=q["state_sha256"],
                          settle_offset_mm=q["settle_offset_mm"], seconds=round(time.time() - t0, 1))
            write_json(path, plain(record))
            return vid, "ok", None
        write_json(path, plain(dict(status="fail", made_for=made_for, layout=plan.base_scenes()[sid], scene_id=vid, base_scene_id=sid, variant=code, history=history,
                                    seconds=round(time.time() - t0, 1))))
        last = history[-1] if history else {}
        note = last.get("first_observation") or (last.get("instruction", "") + " | " + "; ".join(f"{t['candidate']}: {t['why']}" for t in last.get("tried", [])))
        return vid, "fail", str(note)[:700]
    except Exception:
        write_json(path, dict(status="error", scene_id=vid, base_scene_id=sid, variant=code, history=plain(history), error=traceback.format_exc()))
        return vid, "error", traceback.format_exc().strip().splitlines()[-1]


def widen(sid, frozen):
    """Set the options of a row FIT_MM further out and observe the scene again. False when nothing can be moved."""
    import t3_observe
    import t3v11_observe as observe

    path = plan.LAYOUT / f"{sid}.json"
    rec = json.loads(path.read_text())
    scene = rec["scene"]
    if scene["layout"] != "row":
        return False
    moved = []
    for slot in ("left", "right"):
        y = scene[slot]["xy_m"][1]
        new = float(np.sign(y)) * min(abs(y) + FIT_MM / 1000.0, plan.MAX_Y)
        if slot not in frozen and abs(new) > abs(y) + 1e-6:
            scene[slot]["xy_m"] = [scene[slot]["xy_m"][0], round(new, 5)]
            moved.append(slot)
    if not moved:
        return False
    t3_observe.HOLD_TICKS = 0
    gaps = observe.exact_gaps(scene)
    _, q = t3_observe.one(scene, [tuple(v) for v in scene["view_slots"]])
    flags = set(q["flags"]) - ({"crowded"} if min(gaps.values()) >= 20 else set())
    rec.update(scene=dict(scene, gap_mm=min(gaps.values())), exact_gap_mm=gaps, flags=sorted(flags), visibility=q["visibility"],
               settle_offset_mm=q["settle_offset_mm"], picture_sha256=q["picture_sha256"], state_sha256=q["state_sha256"],
               fitted=rec.get("fitted", []) + [dict(slots=moved, by_mm=FIT_MM)])
    write_json(path, rec)
    plan.base_scenes.cache_clear()
    return True


def fit(job):
    """The catalog layout of every scene of one family, with more room where the teacher needs it.

    job: (family, do everything again, do the scenes without a result again)."""
    fid, redo, failed = job
    import t3v11_observe as observe

    out = []
    try:
        for stage in ("S1", "S2", "S3", "S4"):
            sid = f"{fid}-{stage}"
            if stage == "S4":
                _, _, error = observe.family((fid, False))  # Scene 4 has the tested objects where Scene 3 has them now
                if error:
                    raise RuntimeError(error)
            plan.base_scenes.cache_clear()
            frozen = ()
            if stage == "S4":
                tested = next(r for r in plan.requests_of(sid) if r["purpose"] == "matched")
                frozen = (tested["actor_slot"], tested["target_slot"])
            again = redo or (failed and current(sid, "a") not in (None, "ok"))
            while True:
                steps = len(json.loads((plan.LAYOUT / f"{sid}.json").read_text()).get("fitted", []))
                vid, status, note = one((sid, "a", again, 1, steps >= FIT_STEPS))
                if status == "ok" or steps >= FIT_STEPS or not widen(sid, frozen):
                    break
                again = True
            out.append((vid, status, steps, note))
        return fid, out, None
    except Exception:
        return fid, out, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--only", nargs="*", help="prefixes of scene ids")
    ap.add_argument("--fit", action="store_true", help="the catalog layout of every scene, family by family, with more room where needed")
    ap.add_argument("--fill", action="store_true", help="further moved layouts for training scenes with fewer than LAYOUTS")
    ap.add_argument("--failed", action="store_true", help="again the layouts without a result")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    for folder in (CAND, SCENES):
        folder.mkdir(parents=True, exist_ok=True)
    wanted = lambda sid: not args.only or any(sid.startswith(o) for o in args.only)
    count = {}
    if args.fit:
        fids = sorted({s["family_id"] for sid, s in plan.base_scenes().items() if wanted(sid)})
        print(len(fids), "families", flush=True)
        with mp.get_context("spawn").Pool(min(args.workers, len(fids)), maxtasksperchild=1) as pool:
            for n, (fid, rows, error) in enumerate(pool.imap_unordered(fit, [(f, args.redo, args.failed) for f in fids], chunksize=1), 1):
                if error:
                    count["error"] = count.get("error", 0) + 1
                    print(fid, "ERROR", error.strip().splitlines()[-1], flush=True)
                for vid, status, step, note in rows:
                    count[status] = count.get(status, 0) + 1
                    count[f"widened_{step}"] = count.get(f"widened_{step}", 0) + 1
                    if status != "ok":
                        print(vid, status, f"(after {step} steps)", note, flush=True)
                if n % 10 == 0:
                    print(n, count, flush=True)
        print("summary", count, flush=True)
        return
    todo = []
    for sid, scene in sorted(plan.base_scenes().items()):
        if not wanted(sid) or scene["stage"] not in ("S1", "S2") or current(sid, "a") != "ok":
            continue  # a scene whose catalog layout has no result is left to --fit
        codes = list(plan.codes(scene))
        if args.fill:
            have = sum(current(sid, c) == "ok" for c in codes)
            extra = [f"j{i}" for i in range(1, 12) if f"j{i}" not in codes]
            done = [c for c in extra if current(sid, c) is not None]
            have += sum(current(sid, c) == "ok" for c in done)
            codes = [c for c in extra if c not in done][:max(0, plan.LAYOUTS - have)]
        for code in codes:
            status = current(sid, code)
            force = args.redo or (args.failed and status not in (None, "ok"))
            if status is None or force:
                todo.append((sid, code, True, plan.ATTEMPTS, False))
    print(len(todo), "layouts", flush=True)
    if not todo:
        return
    with mp.get_context("spawn").Pool(min(args.workers, len(todo)), maxtasksperchild=4) as pool:
        for n, (vid, status, note) in enumerate(pool.imap_unordered(one, todo, chunksize=1), 1):
            count[status] = count.get(status, 0) + 1
            if status != "ok":
                print(vid, status, note, flush=True)
            if n % 20 == 0:
                print(n, count, flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
