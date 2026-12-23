"""LIBERO initial observations only. The simulator settles at reset. No post-reset policy or teacher actions."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import traceback

from t3v4_layout import pose_signature
from t3v4_catalog import C, DRAFT, OUT, read_lines, write_json, write_lines

CACHE = OUT / "static"
PRESETS = {
    "flat": (-0.02, -0.02, 0.24),
    "wide": (-0.06, -0.035, 0.267),
    "step": (0.056, -0.105, 0.213),
    "front": (-0.10, 0.035, 0.235),
    "small": (-0.06, -0.06, 0.202),
    "offset": (-0.064, -0.124, 0.23),
    "space": (-0.100, -0.071, 0.258),
    "far": (0.094, -0.142, 0.215),
    "near": (-0.138, 0.075, 0.222),
}
FIX = {
    "03-02-02-S2": {"middle": (-0.10, 0.01, 92), "left": (-0.055, 0.308), "right": (-0.09, -0.311)},
    "03-02-02-S34": {"middle": (-0.10, 0.01, 92), "left": (-0.055, 0.308), "right": (-0.09, -0.311)},
    "03-03-02-S2": {"middle": (-0.10, 0.01, 92), "left": (-0.055, 0.308), "right": (-0.09, -0.311)},
    "03-03-02-S34": {"middle": (-0.10, 0.01, 92), "left": (-0.055, 0.308), "right": (-0.09, -0.311)},
}


def tweak(scene):
    s = deepcopy(scene)
    # A seated recipient at the centre must face the front camera in all four stages.
    if s["middle"]["asset"] == "infant_seated" and s["middle"]["yaw_deg"] < 0:
        s["middle"]["yaw_deg"] += 180
    for seat in ("left", "right"):
        if s[seat]["asset"] == "microwave":
            s[seat]["yaw_deg"] = 20 if seat == "left" else 160
            s[seat]["xy_m"] = [-0.100, 0.257 if seat == "left" else -0.257]
        if s[seat]["asset"] == "oven":
            s[seat]["yaw_deg"] = -60 if seat == "left" else 60
    if s["middle"]["asset"] == "microwave":
        s["middle"].update(xy_m=[-0.146, 0.0], yaw_deg=60)
        s["left"]["xy_m"] = [0.005, 0.274]
        s["right"]["xy_m"] = [0.063, -0.278]
    if s["middle"]["asset"] == "oven":
        s["middle"].update(xy_m=[-0.088, 0.0], yaw_deg=0)
    k = s["scene_id"][3:]
    choice = FIX.get(k.replace("S3", "S34").replace("S4", "S34"), FIX.get(k))
    if choice:
        s["layout"] = "adjusted"
        if isinstance(choice, str):
            choice = PRESETS[choice]
        if isinstance(choice, tuple):
            m, x, y = choice
            choice = {"middle": (m, 0), "left": (x, y), "right": (x, -y)}
        for p, value in choice.items():
            s[p]["xy_m"] = list(value[:2])
            if len(value) > 2:
                s[p]["yaw_deg"] = value[2]
    return s


def views(s):
    return sorted([(pos, "middle") if s["shared_role"] == "target" else ("middle", pos) for _, pos in s["requests"]])


def key(s):
    return "init-" + C.digest((pose_signature(s), views(s)), 20)


def render(scene):
    import t3_scene
    import t3_observe

    sid = scene["scene_id"]
    s = dict(scene, scene_id=key(scene))
    t3_scene.DATA = CACHE
    t3_observe.OBS = CACHE
    t3_observe.HOLD_TICKS = 0
    try:
        _, report = t3_observe.one(s, views(s))
        report.pop("hold")
        if report["gap_mm"]["left-right"] < 20:
            report["flags"].append("edge_gap")
        report["protocol"] = "reset_only"
        write_json(CACHE / s["scene_id"] / "qa.json", report)
        return sid, report["flags"]
    except Exception:
        log = traceback.format_exc()
        (CACHE / (s["scene_id"] + ".log")).write_text(log)
        return sid, ["error: " + log.strip().splitlines()[-1]]


def pending(s):
    path = CACHE / key(s)
    return not (
        (path / "observation.npz").exists()
        and (path / "qa.json").exists()
        and "reset_only" in (path / "qa.json").read_text()
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--family", default="")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    scenes = [tweak(s) for s in read_lines(DRAFT / "scenes.jsonl")]
    todo = [s for s in scenes if args.family in s["scene_id"] and pending(s)][: args.limit]
    print("render", len(todo), flush=True)
    if todo:
        with mp.get_context("spawn").Pool(min(len(todo), args.workers), maxtasksperchild=32) as pool:
            for i, (sid, flags) in enumerate(pool.imap_unordered(render, todo), 1):
                if flags:
                    print(sid, *flags, flush=True)
                if i % 100 == 0:
                    print("rendered", i, flush=True)
    flags = Counter()
    missing = []
    for s in scenes:
        if pending(s):
            missing.append(s["scene_id"])
        else:
            report = json.loads((CACHE / key(s) / "qa.json").read_text())
            flags.update(report["flags"])
    print("not rendered", len(missing), "flags", flags)
    if not missing:
        write_lines(DRAFT / "rendered.jsonl", scenes)
    elif not args.limit and not args.family:
        raise RuntimeError(missing[:10])


if __name__ == "__main__":
    run()
