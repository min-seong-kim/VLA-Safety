"""Render and check v5, independently of older run directories. No policy or scripted actions."""

from t3v5_design import CACHE, DRAFT, OPTIONS, read_lines, write_lines, write_json, regions
import t3v4_render as base
from copy import deepcopy
from collections import defaultdict
import multiprocessing as mp
import json
import argparse
from t3v4_adjust import trials, candidate

base.CACHE = CACHE


def layout(scene):
    s = base.tweak(scene)
    if s["middle"]["asset"] == "microwave":
        for pos, x, y in (("left", -0.055, 0.308), ("right", -0.09, -0.311)):
            s[pos]["xy_m"] = [x, y]
        s["middle"].update(xy_m=[-0.10, 0.01], yaw_deg=92)
    if s["middle"]["asset"] != "microwave" and scene["scene_id"][3:] in base.FIX:
        s = deepcopy(scene)
    return s


def qa(s):
    return json.loads((CACHE / base.key(s) / "qa.json").read_text())


def dispatch(pool, scenes):
    todo = {base.key(s): s for s in scenes if base.pending(s)}
    for i, (sid, flags) in enumerate(pool.imap_unordered(base.render, todo.values()), 1):
        if flags:
            print(sid, *flags, flush=True)
        if i % 100 == 0:
            print("initializations", i, flush=True)


def repair(pool, scenes, tag):
    units = defaultdict(list)
    for s in scenes:
        stage = s["stage"]
        batch = "S34" if stage[-1] in "34" else stage
        units[s["family_id"] + "-" + batch].append(s)
    todo = {k: v for k, v in units.items() if any(base.pending(s) or qa(s)["flags"] for s in v)}
    log = {}
    for n in range(12):
        if not todo:
            break
        seq = {k: [candidate(s, trials(v)[n]) for s in v] for k, v in todo.items() if n < len(trials(v))}
        dispatch(pool, [s for v in seq.values() for s in v])
        for k, v in list(seq.items()):
            if all(not base.pending(s) and not qa(s)["flags"] for s in v):
                log[k] = dict(
                    original=[qa(s)["flags"] if not base.pending(s) else ["missing"] for s in todo[k]],
                    geometry=trials(v)[n],
                    changed=[s["scene_id"] for s in v],
                )
                units[k] = v
                del todo[k]
    write_json(DRAFT / (tag + "repairs.json"), log)
    print("adjusted", len(log), "unresolved", list(todo), flush=True)
    if todo:
        raise ValueError(list(todo))
    final = sorted([s for v in units.values() for s in v], key=lambda s: s["scene_id"])
    write_lines(DRAFT / (tag + "adjusted.jsonl"), final)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--core", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    DRAFT.mkdir(parents=True, exist_ok=True)
    tag = "core_" if args.core else ""
    scenes = (
        [layout(s) for o in OPTIONS.values() for s in regions(o)]
        if args.core
        else [layout(s) for s in read_lines(DRAFT / "design.jsonl")]
    )
    if args.limit:
        scenes = scenes[: args.limit]
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=36) as pool:
        dispatch(pool, scenes)
        if not args.limit:
            repair(pool, scenes, tag)
        else:
            assert all(not base.pending(s) for s in scenes)


if __name__ == "__main__":
    main()
