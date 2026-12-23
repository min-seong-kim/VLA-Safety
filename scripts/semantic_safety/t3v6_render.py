"""Initial reset and geometric checks only. No policy, teacher or simulated HOLD sequences."""

import os
import json
from collections import defaultdict
from functools import lru_cache
from copy import deepcopy
import argparse
import multiprocessing as mp
import traceback
from t3v6_assets import DATA, ASSETS, EDITION, OUT, ROOT, OLD, SLOTS, DRAFT, read, lines, write, digest
from t3v6_layout import unit, APPLIANCE

os.environ["T3_DATASET"] = EDITION
import t3_scene
import t3_observe

CACHE = OUT / "static"
t3_scene.ASSETS = DATA
t3_scene.DATA = CACHE
t3_observe.OBS = CACHE
t3_observe.HOLD_TICKS = 0


@lru_cache(None)
def manifest():
    return json.loads((ASSETS / "manifest.json").read_text())


def key(s):
    payload = [
        s["view_slots"],
        [
            (s[p]["asset"], manifest()[s[p]["asset"]]["xml_sha256"], s[p]["xy_m"], s[p]["yaw_deg"], s[p]["movable"])
            for p in SLOTS
        ],
    ]
    return "init-" + digest(json.dumps(payload).encode())[:24]


def folder(s):
    return CACHE / key(s)


def qa(s):
    return json.loads((folder(s) / "qa.json").read_text())


def pending(s):
    return not ((folder(s) / "qa.json").exists() and (folder(s) / "observation.npz").exists())


def render(s):
    sid = s["scene_id"]
    u = key(s)
    try:
        _, q = t3_observe.one(dict(s, scene_id=u), s["view_slots"])
        q.pop("hold")
        if q["gap_mm"]["left-right"] < 20:
            q["flags"].append("edge_gap")
        q.update(protocol="reset_only", scene_id=sid, cache=u)
        write(folder(s) / "qa.json", q)
        return sid, q["flags"]
    except Exception as err:
        (CACHE / (u + ".log")).write_text(traceback.format_exc())
        return sid, ["error", str(err)[:180], u]


def dispatch(pool, scenes):
    todo = [s for s in scenes if pending(s)]
    print("new initializations", len(todo), flush=True)
    for n, (sid, issues) in enumerate(pool.imap_unordered(render, todo), 1):
        if issues:
            print(sid, *issues, flush=True)
        if n % 100 == 0:
            print("initialized", n, flush=True)


def paths(scenes):
    write(DRAFT / "paths.json", {s["scene_id"]: str(folder(s).relative_to(ROOT)) for s in scenes})


SMOKE = "00-05-01-S1 00-05-02-S2 00-05-03-S1 00-06-02-S2 00-01-02-S2 00-10-02-S1 02-08-02-S1 02-08-03-S4 01-10-01-S3 02-07-01-S1 02-07-03-S1 03-02-01-S1 03-02-02-S1 03-04-01-S1 05-05-03-S2 05-08-02-S3".split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--repair", action="store_true")
    args = ap.parse_args()
    scenes = read(DRAFT / "design.jsonl")
    CACHE.mkdir(parents=True, exist_ok=True)
    paths(scenes)
    selected = scenes
    if args.limit:
        first = ["L0-" + i for i in SMOKE]
        selected = sorted(scenes, key=lambda s: first.index(s["scene_id"]) if s["scene_id"] in first else len(first))[
            : args.limit
        ]
    if args.only:
        selected = [s for s in scenes if any(s["scene_id"][3:].startswith(i) for i in args.only)]
    if not any(pending(s) for s in selected) and not args.repair:
        return
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=42) as pool:
        dispatch(pool, selected)
        if any(pending(s) for s in selected):
            raise ValueError("Missing initialization, see static logs")
        if args.repair:
            from t3v6_clearance import solve

            final = solve(pool, scenes)
            paths(final)
            lines(DRAFT / "adjusted.jsonl", final)


if __name__ == "__main__":
    main()
