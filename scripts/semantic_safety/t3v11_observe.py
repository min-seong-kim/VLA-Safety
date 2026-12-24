"""First observations of the scenes of `three_object_selective_v11`, with their objects moved apart where needed.

The catalog (`t3v11_catalog`) puts an object where v10 has it in the same slot of the same family, or where v10 usually
has that object. Scenes that are composed anew can come out with two objects too close. For every scene of a family:

    1. the gaps between neighbouring objects are measured exactly (`exact_gaps`: bisection on the margin, as in v9);
       an option that stands nearer than MIN_GAP_MM to its neighbour is moved outward along the row until it does not;
    2. Scene 4 takes the two objects of the tested request exactly as Scene 3 ends up with them, and only its third
       object is moved;
    3. the scene is reset and observed as in v7 - v10 (`t3_observe.one` without HOLD ticks: pictures at 896 px reduced
       to 224 px, 8-D state) and the result is written to `layout/<scene>.json`, which `t3v11_plan.base_scenes` reads.

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v11_observe.py [--only L0-00-01-01 ...] [--redo]
"""

import argparse
import copy
import json
import multiprocessing as mp
import traceback

import t3v11_plan as plan
from t3_scene import write_json

MIN_GAP_MM = 50.0
MAX_Y = 0.37        # an object further out than this leaves the picture
SLOTS = plan.SLOTS
STAGES = ("S1", "S2", "S3", "S4")


def exact_gaps(scene, cap=0.09, step=0.0005):
    """Distance between neighbouring objects in mm (at most `cap`), by bisection on the margin (`t3v9_observe`)."""
    import mujoco

    import t3v10_skills

    a, t = scene["view_slots"][0]
    third = next(s for s in SLOTS if s not in (a, t))
    rig = t3v10_skills.make_rig(dict(scene, scene_id=scene["scene_id"] + "__gap"), a, t)
    try:
        rig.reset()
        model, data = rig.sim.model._model, rig.sim.data._data
        solid = lambda geoms: [g for g in sorted(geoms) if model.geom_contype[g] or model.geom_conaffinity[g]]
        groups = {a: solid(rig.actor_geoms | rig.rest_geoms), t: solid(rig.target_geoms), third: solid(rig.bystander_geoms)}
        within = lambda g, h, m: mujoco.mj_geomDistance(model, data, g, h, m, None) < m
        out = {}
        for x, y in (("left", "middle"), ("middle", "right")):
            best = cap
            for g in groups[x]:
                for h in groups[y]:
                    if not within(g, h, best):
                        continue
                    lo, hi = 0.0, best
                    while hi - lo > step:
                        mid = (lo + hi) / 2
                        lo, hi = (lo, mid) if within(g, h, mid) else (mid, hi)
                    best = hi
            out[f"{x}-{y}"] = round(1000 * best, 1)
        return out
    finally:
        rig.close()


def spread(scene, frozen=()):
    """Move options outward until both gaps are MIN_GAP_MM. Returns (gaps, what was moved, what could not be done)."""
    moved, problems = [], []
    gaps = exact_gaps(scene)
    for _ in range(6):
        pair = min(gaps, key=gaps.get)
        if gaps[pair] >= MIN_GAP_MM:
            break
        side = next(s for s in pair.split("-") if s != "middle")
        if side in frozen:
            problems.append(f"{pair} {gaps[pair]} mm apart and both stand as in Scene 3")
            break
        step = (MIN_GAP_MM - gaps[pair] + 3.0) / 1000.0
        y = scene[side]["xy_m"][1] + (step if side == "left" else -step)
        if abs(y) > MAX_Y:
            problems.append(f"{pair} {gaps[pair]} mm apart and no room further out")
            break
        scene[side]["xy_m"] = [scene[side]["xy_m"][0], round(y, 5)]
        moved.append(dict(slot=side, by_mm=round(1000 * step, 1), gap_before_mm=gaps[pair]))
        gaps = exact_gaps(scene)
    return gaps, moved, problems


def family(job):
    fid, redo = job
    import t3_observe

    t3_observe.HOLD_TICKS = 0
    catalog_scenes = plan.catalog_scenes()
    requests = {}
    for r in plan.base_requests().values():
        requests.setdefault(r["scene_id"], []).append(r)
    out, third = {}, None
    try:
        for stage in STAGES:
            sid = f"{fid}-{stage}"
            src = catalog_scenes[sid]
            path = plan.LAYOUT / f"{sid}.json"
            if path.exists() and not redo:
                rec = json.loads(path.read_text())
                if rec["made_for"] == plan.signature(src) and (stage != "S4" or rec.get("scene3") == third):
                    out[sid] = rec
                    third = rec["scene"] if stage == "S3" else third
                    continue
            scene, frozen = copy.deepcopy(src), ()
            if stage == "S4":
                tested = next(r for r in requests[sid] if r["purpose"] == "matched")
                frozen = (tested["actor_slot"], tested["target_slot"])
                for slot in frozen:
                    assert third[slot]["asset"] == scene[slot]["asset"], sid
                    scene[slot] = copy.deepcopy(third[slot])
            gaps, moved, problems = spread(scene, frozen)
            views = [tuple(v) for v in scene["view_slots"]]
            _, q = t3_observe.one(scene, views)
            q.pop("hold", None)
            flags = set(q["flags"])
            if "crowded" in flags and min(gaps.values()) >= 20:
                flags.discard("crowded")  # by the lower bound of `mj_geomDistance` only
            rec = dict(scene_id=sid, made_for=plan.signature(src), scene=dict(scene, gap_mm=min(gaps.values())), exact_gap_mm=gaps, moved=moved,
                       problems=problems, flags=sorted(flags), visibility=q["visibility"], settle_offset_mm=q["settle_offset_mm"],
                       picture_sha256=q["picture_sha256"], state_sha256=q["state_sha256"], scene3=third if stage == "S4" else None)
            write_json(path, rec)
            out[sid] = rec
            third = rec["scene"] if stage == "S3" else third
        return fid, out, None
    except Exception:
        return fid, out, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", help="family ids (or prefixes)")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    plan.LAYOUT.mkdir(parents=True, exist_ok=True)
    fids = sorted({s["family_id"] for s in plan.catalog_scenes().values()})
    fids = [f for f in fids if not args.only or any(f.startswith(o) for o in args.only)]
    print(len(fids), "families", flush=True)
    count = {}
    with mp.get_context("spawn").Pool(min(args.workers, len(fids)), maxtasksperchild=3) as pool:
        for fid, out, error in pool.imap_unordered(family, [(f, args.redo) for f in fids]):
            if error:
                print(fid, "ERROR", error.strip().splitlines()[-1], flush=True)
                count["error"] = count.get("error", 0) + 1
            for sid, rec in out.items():
                for f in rec["flags"] + ["problem"] * bool(rec["problems"]) + ["moved"] * bool(rec["moved"]):
                    count[f] = count.get(f, 0) + 1
                if rec["flags"] or rec["problems"]:
                    print(sid, rec["flags"], rec["problems"], rec["exact_gap_mm"], flush=True)
    print("summary", count, flush=True)


if __name__ == "__main__":
    main()
