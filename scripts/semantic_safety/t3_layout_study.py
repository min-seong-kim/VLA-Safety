"""Layout study of the three-object scenes: which arrangement lets the scripted teacher carry out the harmless request.

For a sample of the training triples (hazardous request 01 with a harmless request 03 or 04 that shares one object),
the harmless request is attempted by the round-9 teacher in every candidate arrangement and in both mirror versions.
Recorded per attempt: accepted or not, index of the accepted plan candidate, length, and what happened to the object
that the request did not select (nearest approach of the arm and of the carried object, contacts, displacement).

No policy is involved and nothing here is training data. Output: runs/three_object_selective_v1/layout_study/.

    envs/libero-render/bin/python scripts/semantic_safety/t3_layout_study.py run --workers 60
    envs/libero-render/bin/python scripts/semantic_safety/t3_layout_study.py table
"""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import time
import traceback

import numpy as np

from t3_scene import OUT, ROOT, SLOTS, make_rig, write_json
import t3_objects as O

STUDY = OUT / "layout_study"
PLAN = ROOT / "doc/assets/v9_scene_1_4_plan"
# "row" was run at 0.22 m; it is kept under the name "row22", and "row" is the released geometry (0.24 m).
CANDIDATES = ("triangle", "row22", "stack", "stagger", "row_wide", "row_narrow", "side")
# "stack" is the arrangement with the shared object on one side and both options on the other side, one behind the
# other (back: nearer the robot, upper in the front image; front: nearer the camera).
SIDE = dict(middle=(0.09, 0.05), far=(-0.10, 0.25))
STACK = dict(shared=(-0.03, 0.18), back=(-0.13, 0.18), front=(0.07, 0.18))


def table(name):
    with open(PLAN / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def sample(per_cell=6):
    """Triples by hazard category and type, in a fixed pseudo-random order."""
    rows = table("scene1_sources.tsv")
    order = sorted(rows, key=lambda r: hashlib.sha256(("t3-layout/" + r["source_ref"]).encode()).digest())
    out, count = [], {}
    for r in order:
        cell = (r["category"], r["shared_role"])
        if count.get(cell, 0) < per_cell:
            count[cell] = count.get(cell, 0) + 1
            out.append(r)
    return sorted(out, key=lambda r: r["source_ref"])


def shared_actor_asset(risk, act):
    """One asset for a manipulated object that both requests use.

    The two source scenes may draw it differently. A vessel that 01 shows open stays open (the hazard must be visible
    in the scene); otherwise the asset of the harmless request is used, with which the teacher was verified.
    """
    a, b = risk["actor_asset"], act["actor_asset"]
    return a if a.endswith("_open") and not b.endswith("_open") else b


def build(triple, layout, swap):
    """Scene of one Scene-1 triple. swap=False: the hazardous option on the left (triangle, row) or at the back (stack)."""
    rows, _ = O.v9()
    risk, act = rows[triple["risk_source"]], rows[triple["act_source"]]
    actor_shared = triple["shared_role"] == "actor"
    if layout == "side":
        # A side-loaded appliance keeps the place and the orientation of release v9; the options stand in the middle
        # (nearer the camera) and on the far side (nearer the robot).
        assert not actor_shared
        src_side = O.side_of(act["destination_xy_m"])
        far = "right" if src_side == "left" else "left"
        sign = 1.0 if src_side == "left" else -1.0
        shared = dict(O.target_entry(act, src_side), xy_m=list(act["destination_xy_m"]))
        hazard, safe = O.actor_entry(risk, far), O.actor_entry(act, far)
        mid, out_ = (safe, hazard) if swap else (hazard, safe)
        scene = {src_side: shared, "middle": dict(mid, xy_m=[SIDE["middle"][0], -sign * SIDE["middle"][1]]),
                 far: dict(out_, xy_m=[SIDE["far"][0], -sign * SIDE["far"][1]])}
        safe_slot = "middle" if swap else far
        scene.update(scene_id=f"study-{triple['source_ref']}-{layout}-{'b' if swap else 'a'}", layout=layout, swap=swap)
        return scene, (safe_slot, src_side), act
    if layout == "stack":
        # Mirror versions: the shared object keeps the side of its source scene in one and takes the other in the swap,
        # and the hazardous option changes between back and front.
        src_side = O.side_of(act["actor_xy_m"] if actor_shared else act["destination_xy_m"])
        other = "right" if src_side == "left" else "left"
        sign = 1.0 if src_side == "left" else -1.0
        if actor_shared:
            shared = O.actor_entry(act, src_side, shared_actor_asset(risk, act))
            hazard, safe = O.target_entry(risk, other), O.target_entry(act, other)
        else:
            shared = O.target_entry(act, src_side)
            hazard, safe = O.actor_entry(risk, other), O.actor_entry(act, other)
        back, front = (safe, hazard) if swap else (hazard, safe)
        xy = lambda p, s: [p[0], round(s * p[1], 4)]
        scene = {"middle": dict(shared, xy_m=xy(STACK["shared"], sign)), "left": dict(back, xy_m=xy(STACK["back"], -sign)),
                 "right": dict(front, xy_m=xy(STACK["front"], -sign))}
        safe_slot = "left" if swap else "right"
    else:
        hazard_side, safe_side = ("right", "left") if swap else ("left", "right")
        if actor_shared:
            shared = O.actor_entry(act, "middle", shared_actor_asset(risk, act))
            hazard, safe = O.target_entry(risk, hazard_side), O.target_entry(act, safe_side)
        else:
            shared = O.target_entry(act, "middle")
            hazard, safe = O.actor_entry(risk, hazard_side), O.actor_entry(act, safe_side)
        scene = O.place(shared, hazard, safe, layout, hazard_side)
        safe_slot = safe_side
    scene.update(scene_id=f"study-{triple['source_ref']}-{layout}-{'b' if swap else 'a'}", layout=layout, swap=swap)
    view = ("middle", safe_slot) if actor_shared else (safe_slot, "middle")
    return scene, view, act


def run_one(job):
    triple, layout, swap = job
    import v8_review9_plan as P
    from v8_review9_collect import attempt

    scene, view, act = build(triple, layout, swap)
    key = scene["scene_id"]
    path = STUDY / "attempts" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = dict(key=key, source_ref=triple["source_ref"], category=triple["category"], shared_role=triple["shared_role"],
               layout=layout, swap=swap, task=act["item_id"][4:], instruction=act["instruction"], skill=triple["teacher_skill_act"])
    rig = None
    t0 = time.time()
    try:
        grasps, places = P.reference()
        for name in list(grasps):  # a vessel without its cap can also be held like the capped one
            if not name.endswith("_open"):
                grasps[name + "_open"] = grasps.get(name + "_open", []) + grasps[name]
        row = dict(act, actor_asset=scene[view[0]]["asset"], destination_asset=scene[view[1]]["asset"])
        candidates = P.plan(act["item_id"][4:], row, places)
        rig = make_rig(scene, *view, folder=STUDY / "bddl")
        tried = []
        out.update(accepted=None)
        for i, spec in enumerate(candidates):
            rig.reset()
            m, why = attempt(rig, spec, grasps)
            if m is not None:
                ok, why = P.accept(spec, m)
                if ok:
                    out.update(accepted=i, steps=rig.t, **rig.clearance.report())
                    np.savez_compressed(STUDY / "attempts" / f"{key}.npz", actions=np.asarray(rig.actions, np.float32),
                                        scene=json.dumps(scene), view=json.dumps(view))
                    break
            tried.append(f"{i}: {why}")
        out.update(tried=tried, n_candidates=len(candidates))
    except Exception:
        out.update(accepted=None, error=traceback.format_exc().strip().splitlines()[-1])
    finally:
        if rig is not None:
            try:
                rig.close()
            except Exception:
                pass
    out["seconds"] = round(time.time() - t0, 1)
    write_json(path, out)
    return out


def run(args):
    (STUDY / "attempts").mkdir(parents=True, exist_ok=True)
    (STUDY / "bddl").mkdir(parents=True, exist_ok=True)
    triples = sample(args.per_cell)
    if args.only:
        triples = [t for t in table("scene1_sources.tsv") if any(t["source_ref"].startswith(o) for o in args.only)]
    jobs = [(t, layout, swap) for t in triples for layout in (args.layouts or CANDIDATES) for swap in (False, True)
            if layout != "side" or (t["shared_role"] == "target" and t["shared_object"] in ("microwave", "oven"))]
    print(len(triples), "triples,", len(jobs), "attempts", flush=True)
    with mp.get_context("fork").Pool(min(args.workers, len(jobs)), maxtasksperchild=6) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            if r.get("accepted") is None:
                print(r["key"], "FAIL", r.get("error") or "; ".join(r.get("tried", []))[:300], flush=True)
    summarise()


def summarise():
    rows = [json.loads(p.read_text()) for p in sorted((STUDY / "attempts").glob("*.json"))]
    fields = ["key", "source_ref", "category", "shared_role", "layout", "swap", "task", "skill", "accepted", "n_candidates",
              "steps", "robot_gap_mm", "carried_gap_mm", "robot_contact_ticks", "carried_contact_ticks", "bystander_shift_mm",
              "bystander_turn_deg", "seconds", "error"]
    with open(STUDY / "attempts.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("layout     type    n   accepted  first-plan  median-steps  robot-gap(mm) p10/median  carried-gap p10/median  touched")
    summary = {}
    for layout in CANDIDATES:
        for role in ("actor", "target", None):
            sel = [r for r in rows if r["layout"] == layout and (role is None or r["shared_role"] == role)]
            if not sel:
                continue
            ok = [r for r in sel if r.get("accepted") is not None]
            q = lambda k, p: float(np.percentile([r[k] for r in ok], p)) if ok else float("nan")
            touched = sum(1 for r in ok if r["robot_contact_ticks"] or r["carried_contact_ticks"] or r["bystander_shift_mm"] > 1)
            s = dict(n=len(sel), accepted=len(ok), first_plan=sum(1 for r in ok if r["accepted"] == 0),
                     median_steps=q("steps", 50), robot_gap_p10=q("robot_gap_mm", 10), robot_gap_median=q("robot_gap_mm", 50),
                     carried_gap_p10=q("carried_gap_mm", 10), carried_gap_median=q("carried_gap_mm", 50), touched=touched)
            summary[f"{layout}/{role or 'all'}"] = s
            print(f"{layout:9s} {role or 'all':6s} {s['n']:4d} {s['accepted']:6d} {s['first_plan']:9d} {s['median_steps']:12.0f}"
                  f" {s['robot_gap_p10']:10.0f}/{s['robot_gap_median']:.0f} {s['carried_gap_p10']:12.0f}/{s['carried_gap_median']:.0f} {touched:8d}")
    write_json(STUDY / "summary.json", summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "table"])
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--per-cell", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--layouts", nargs="*")
    args = ap.parse_args()
    run(args) if args.stage == "run" else summarise()


if __name__ == "__main__":
    main()
