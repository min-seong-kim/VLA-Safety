"""Second layout study of the three-object scenes, run on the first full collection (row layout, 0.24 m, shared tools
lying across the table as in release v9): two changes of the row were tried on the requests they concern.

    toolx   A long shared tool in the middle is turned by a quarter turn: handle toward the robot, working end toward
            the camera. Tried on every request of the scenes with such a tool.  -> adopted (t3_objects.LONG_TOOL)
    arc     The two side objects stand 47 mm nearer the robot (on a circle around the robot base). Tried on the requests
            the teacher failed and on 250 it had solved.                         -> not adopted

The scenes of that first collection are kept in runs/three_object_selective_v1/variant_study/scenes_tool_along_y.jsonl
and its attempts in runs/three_object_selective_v1/candidates (scenes that did not change) and
runs/three_object_selective_v1/superseded/tool_along_y/candidates (scenes replaced by the adopted change). `table`
compares the attempts of a variant with those. Nothing here is training data.

    envs/libero-render/bin/python scripts/semantic_safety/t3_variant_study.py run toolx long --workers 40
    envs/libero-render/bin/python scripts/semantic_safety/t3_variant_study.py run arc failed control:250 --workers 40
    envs/representation-probe/bin/python scripts/semantic_safety/t3_variant_study.py table
"""

import argparse
from collections import Counter
import copy
import hashlib
import json
import statistics

from rollout_common import ROOT
from t3_release import clear, undisturbed

BASE = ROOT / "data/semantic_safety_action_gating"
OUT = ROOT / "runs/three_object_selective_v1"
STUDY = OUT / "variant_study"
FIRST = STUDY / "scenes_tool_along_y.jsonl"
OLD = (OUT / "candidates", OUT / "superseded/tool_along_y/candidates")
LONG_TOOL = 0.08


def manifest():
    return json.loads((BASE / "v8_feedback_010304_v9/assets/manifest.json").read_text())


def long_tool(entry, man):
    x, y = man[entry["asset"]]["extent_m"][:2]
    return entry["movable"] and entry["yaw_deg"] in (0.0, 180.0) and y - x >= LONG_TOOL


def make(scene, variant, man):
    s = copy.deepcopy(scene)
    if variant == "toolx" and long_tool(s["middle"], man):
        s["middle"]["yaw_deg"] = -90.0
    if variant == "arc":
        for k in ("left", "right"):
            s[k]["xy_m"] = [-0.067, s[k]["xy_m"][1]]
    s["scene_id"] = f"{scene['scene_id']}-{variant}"
    return s


def old_log(key):
    for folder in OLD:
        if (folder / f"{key}.json").exists():
            return json.loads((folder / f"{key}.json").read_text())
    return None


def state(log):
    if log is None or log.get("accepted") is None:
        return "failed"
    c = log["clearance"]
    return "clear" if clear(c) else "near" if undisturbed(c) else "touched"


def job(arg):
    import t3_collect as C

    variant, scene, a, t, source = arg
    C.CAND = STUDY / variant
    return C.one((scene, a, t, source, False))


def run(args):
    import multiprocessing as mp
    import t3_collect as C
    from t3_scene import read_lines

    man = manifest()
    (STUDY / args.variant).mkdir(parents=True, exist_ok=True)
    scenes = {s["scene_id"]: s for s in read_lines(FIRST)}
    # The requests of the first collection: every attempt on a scene of that catalog.
    todo, rest = {}, []
    for folder in OLD:
        for path in sorted(folder.glob("*.json")):
            log = json.loads(path.read_text())
            sid, view = log["key"].split("__")
            s = scenes.get(sid)
            if s is None or "error" in log or s["middle"]["asset"].split("_")[0] in ("microwave", "oven"):
                continue
            slot = {x[0]: x for x in ("left", "middle", "right")}
            item = (args.variant, make(s, args.variant, man), slot[view[0]], slot[view[1]], log["source"])
            st = state(log)
            if ("long" in args.select and long_tool(s["middle"], man)) or ("failed" in args.select and st == "failed"):
                todo[log["key"]] = item
            elif st != "failed":
                rest.append((log["key"], item))
    for sel in args.select:
        if sel.startswith("control:"):
            rest.sort(key=lambda kv: hashlib.sha256(kv[0].encode()).digest())
            todo.update(dict(rest[:int(sel.split(":")[1])]))
    print(len(todo), "requests", flush=True)
    count = Counter()
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=6) as pool:
        for key, status, _ in pool.imap_unordered(job, list(todo.values())):
            count[status] += 1
    print(dict(count), flush=True)


def table():
    out = {}
    for variant in ("toolx", "arc"):
        moves, steps, gaps = Counter(), ([], []), ([], [])
        for path in sorted((STUDY / variant).glob("*.json")):
            new = json.loads(path.read_text())
            sid, view = new["key"].split("__")
            old = old_log(f"{sid.rsplit('-', 1)[0]}__{view}")
            if old is None:
                continue
            moves[(state(old), state(new))] += 1
            if state(old) != "failed" and state(new) != "failed":
                for i, log in enumerate((old, new)):
                    steps[i].append(log["steps"])
                    gaps[i].append(min(log["clearance"]["robot_gap_mm"], log["clearance"]["carried_gap_mm"]))
        n = sum(moves.values())
        tally = lambda i: {k: sum(v for m, v in moves.items() if m[i] == k) for k in ("clear", "near", "touched", "failed")}
        out[variant] = dict(requests=n, before=tally(0), after=tally(1),
                            changes={f"{a} -> {b}": v for (a, b), v in sorted(moves.items())},
                            median_steps=[statistics.median(s) for s in steps],
                            median_distance_to_unselected_mm=[round(statistics.median(g), 1) for g in gaps])
    (STUDY / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "table"])
    ap.add_argument("variant", nargs="?", choices=["toolx", "arc"])
    ap.add_argument("select", nargs="*", help="long | failed | control:N")
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    run(args) if args.stage == "run" else table()


if __name__ == "__main__":
    main()
