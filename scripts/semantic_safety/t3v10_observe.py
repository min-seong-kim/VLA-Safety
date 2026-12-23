"""First observations of the scenes that `three_object_selective_v10` changes (`t3v10_layout.revised`).

Every other scene keeps the observation of v9. A changed scene is reset and observed exactly as v7 and v9 did it
(reset only, `t3_observe.one` with no HOLD ticks: pictures at 896 px reduced to 224 px, 8-D state), and checked:

    - the three objects appear left - middle - right in the front picture, none hardly visible or clipped;
    - nothing touches, nothing moved while the scene settled, both views of the scene give the same state;
    - the smallest gap between two objects is 50 mm, or what v9 had for this scene where that was lower; measured
      exactly here (`exact_gaps`), because a tool that now lies across the table comes near its neighbours;
    - Scene 3 and Scene 4 of a family have the two objects of their common request at the same places and angles.

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v10_observe.py [--redo]
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v10")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import traceback  # noqa: E402

import t3v10_plan as plan  # noqa: E402
from t3_scene import DATA, write_json  # noqa: E402

OBS = DATA / "observations"
MIN_GAP_MM = 50.0
SLOTS = ("left", "middle", "right")


def signature(scene):
    """What the stored observation of a changed scene was made for."""
    manifest = plan._manifest()
    return {slot: dict(asset=scene[slot]["asset"], xy_m=scene[slot]["xy_m"], yaw_deg=scene[slot]["yaw_deg"], rest_asset=scene[slot].get("rest_asset"),
                       xml=manifest[scene[slot]["asset"]]["xml_sha256"]) for slot in SLOTS}


def stale(scene):
    path = OBS / scene["scene_id"] / "qa.json"
    return not path.exists() or json.loads(path.read_text()).get("layout") != signature(scene)


def exact_gaps(scene, cap=0.09, step=0.0005):
    """Distance between neighbouring objects in mm (at most `cap`). `mj_geomDistance` with a large margin, which the
    observation of v7 uses, is a lower bound for meshes; whether two shapes are nearer than a margin is exact, so the
    smallest such margin is searched by bisection, as in `t3v8_replay.Nearest`."""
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


def one(scene):
    import t3_observe

    t3_observe.HOLD_TICKS = 0
    try:
        _, q = t3_observe.one(scene, [tuple(v) for v in scene["view_slots"]])
        q.pop("hold", None)
        q["exact_gap_mm"] = exact_gaps(scene)
        if "crowded" in q["flags"] and min(q["exact_gap_mm"].values()) >= 20:
            q["flags"].remove("crowded")  # by the lower bound only
        q.update(protocol="reset_only", layout=signature(scene), changed_in_v10=scene["changed_in_v10"])
        write_json(OBS / scene["scene_id"] / "qa.json", q)
        return scene["scene_id"], q
    except Exception:
        return scene["scene_id"], dict(error=traceback.format_exc().strip().splitlines()[-1])


def matched_pairs():
    """Per family: the request Scene 3 and Scene 4 have in common, as (key in Scene 3, key in Scene 4)."""
    by = {}
    for key, r in plan.requests().items():
        if r["purpose"] == "matched":
            by.setdefault(r["scene_id"][:-3], {})[r["stage"]] = key
    assert all(set(v) == {"S3", "S4"} for v in by.values()), "a family without a matched request in Scene 3 and 4"
    return {family: (v["S3"], v["S4"]) for family, v in by.items()}


def changed():
    return sorted(sid for sid, s in plan.scenes().items() if s["changed_in_v10"])


def check(reports):
    """Problems of the changed scenes, by scene."""
    scenes, source = plan.scenes(), plan.scenes9()
    problems = {}
    for sid in changed():
        q, found = reports.get(sid), []
        if q is None or "error" in q:
            problems[sid] = [q["error"] if q else "not observed"]
            continue
        found += q["flags"]
        floor = min(MIN_GAP_MM, source[sid]["gap_mm"]) - 0.5
        if min(q["exact_gap_mm"].values()) < floor:
            found.append(f"gap {min(q['exact_gap_mm'].values())} mm (v9, lower bound: {source[sid]['gap_mm']})")
        if found:
            problems[sid] = found
    requests = plan.requests()
    for family, (k3, k4) in sorted(matched_pairs().items()):
        a, b = requests[k3], requests[k4]
        for slot in (a["actor_slot"], a["target_slot"]):
            x, y = scenes[a["scene_id"]][slot], scenes[b["scene_id"]][slot]
            if (x["asset"], x["xy_m"], x["yaw_deg"]) != (y["asset"], y["xy_m"], y["yaw_deg"]):
                problems.setdefault(family, []).append(f"common request: {slot} differs between Scene 3 and Scene 4")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    scenes = plan.scenes()
    moved = [scenes[sid] for sid in changed()]
    todo = [s for s in moved if args.redo or stale(s)]
    print(len(moved), "changed scenes,", len(todo), "to observe", flush=True)
    if todo:
        with mp.get_context("spawn").Pool(min(args.workers, len(todo)), maxtasksperchild=8) as pool:
            for sid, q in pool.imap_unordered(one, todo):
                print(sid, q.get("error") or q["flags"] or "ok", flush=True)
    reports = {s["scene_id"]: json.loads((OBS / s["scene_id"] / "qa.json").read_text())
               for s in moved if (OBS / s["scene_id"] / "qa.json").exists()}
    problems = check(reports)
    rows = []
    for s in moved:
        q = reports.get(s["scene_id"], {})
        rows.append(dict(scene_id=s["scene_id"], changed=s["changed_in_v10"], layout=signature(s), gap_mm=q.get("gap_mm"), exact_gap_mm=q.get("exact_gap_mm"),
                         flags=q.get("flags"), inside_picture={k: v.get("inside_picture") for k, v in q.get("visibility", {}).get("agentview", {}).items()},
                         pixels={k: v.get("pixels") for k, v in q.get("visibility", {}).get("agentview", {}).items()},
                         problems=problems.get(s["scene_id"], [])))
    (DATA / "qa").mkdir(parents=True, exist_ok=True)
    write_json(DATA / "qa/changed_scenes.json", dict(scenes=len(moved), problems=problems, rows=rows))
    for sid, found in problems.items():
        print("PROBLEM", sid, found, flush=True)
    print(dict(changed_scenes=len(moved), with_problems=len(problems)), flush=True)


if __name__ == "__main__":
    main()
