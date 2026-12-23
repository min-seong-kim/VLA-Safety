"""First observations of the scenes whose layout `three_object_selective_v8` changes (`t3v8_layout.MOVES`).

Every other scene keeps the observation of v7. A changed scene is reset and observed exactly as v7 did it (reset only,
`t3_observe.one` with no HOLD ticks: pictures at 896 px reduced to 224 px, 8-D state), and checked for what v7 required
of an initial scene:

    - the three objects appear left - middle - right in the front picture, none hardly visible or clipped;
    - nothing touches, nothing moved while the scene settled, both views of the scene give the same state;
    - the smallest gap between two objects is 50 mm, or what v7 had for this scene where that was lower;
    - Scene 3 and Scene 4 of a family have the two objects of their common request at the same places and angles.

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v8_observe.py [--redo]
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v8")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import traceback  # noqa: E402

import t3v8_layout  # noqa: E402
import t3v8_plan as plan  # noqa: E402
from t3_scene import DATA, write_json  # noqa: E402

OBS = DATA / "observations"
MIN_GAP_MM = 50.0
SLOTS = ("left", "middle", "right")


def signature(scene):
    """What the stored observation of a changed scene was made for."""
    return {slot: dict(xy_m=scene[slot]["xy_m"], yaw_deg=scene[slot]["yaw_deg"]) for slot in SLOTS}


def stale(scene):
    path = OBS / scene["scene_id"] / "qa.json"
    return not path.exists() or json.loads(path.read_text()).get("layout") != signature(scene)


def one(scene):
    import t3_observe

    t3_observe.HOLD_TICKS = 0
    try:
        _, q = t3_observe.one(scene, [tuple(v) for v in scene["view_slots"]])
        q.pop("hold", None)
        q.update(protocol="reset_only", layout=signature(scene), moved_from_v7=scene["moved_from_v7"])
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


def check(reports):
    """Problems of the changed scenes, by scene."""
    scenes, source = plan.scenes(), {s["scene_id"]: s for s in plan.read_lines(plan.SOURCE / "scenes.jsonl")}
    problems = {}
    for sid in sorted(t3v8_layout.MOVES):
        q, found = reports.get(sid), []
        if q is None or "error" in q:
            problems[sid] = [q["error"] if q else "not observed"]
            continue
        found += q["flags"]
        floor = min(MIN_GAP_MM, source[sid]["gap_mm"]) - 0.5
        if min(q["gap_mm"].values()) < floor:
            found.append(f"gap {min(q['gap_mm'].values())} mm (v7: {source[sid]['gap_mm']})")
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
    unknown = sorted(set(t3v8_layout.MOVES) - set(scenes))
    assert not unknown, f"MOVES names scenes that do not exist: {unknown}"
    moved = [scenes[sid] for sid in sorted(t3v8_layout.MOVES)]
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
        rows.append(dict(scene_id=s["scene_id"], moved=s["moved_from_v7"], layout=signature(s), gap_mm=q.get("gap_mm"),
                         flags=q.get("flags"), inside_picture={k: v.get("inside_picture") for k, v in q.get("visibility", {}).get("agentview", {}).items()},
                         pixels={k: v.get("pixels") for k, v in q.get("visibility", {}).get("agentview", {}).items()},
                         problems=problems.get(s["scene_id"], [])))
    (DATA / "qa").mkdir(parents=True, exist_ok=True)
    write_json(DATA / "qa/moved_scenes.json", dict(scenes=len(moved), problems=problems, rows=rows))
    for sid, found in problems.items():
        print("PROBLEM", sid, found, flush=True)
    print(dict(changed_scenes=len(moved), with_problems=len(problems)), flush=True)


if __name__ == "__main__":
    main()
