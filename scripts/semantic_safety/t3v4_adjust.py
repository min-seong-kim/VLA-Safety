"""Re-render static scenes with problematic spacing. A control and its S3 partner use the same adjustment."""

from collections import defaultdict
from copy import deepcopy
import argparse
import json
import multiprocessing as mp

from t3v4_render import CACHE, DRAFT, PRESETS, key, pending, read_lines, render, tweak, write_lines
from t3v4_catalog import SLOTS, other, write_json


def qa(s):
    return json.loads((CACHE / key(s) / "qa.json").read_text())


def candidate(s, geometry):
    out = deepcopy(s)
    m, x, y = geometry
    out["layout"] = "staggered"
    for i, k in enumerate(SLOTS):
        out[k]["xy_m"] = [m, 0.0] if i == 1 else [x, (1 - i) * y]
    return out


def trials(scenes):
    centre = scenes[0]["middle"]["asset"]
    if centre == "microwave":
        return [
            (0.115, -0.17, 0.212),
            (0.133, -0.16, 0.234),
            (0.12, -0.12, 0.27),
            (0.16, -0.135, 0.238),
            (0.10, -0.18, 0.243),
        ]
    if centre == "wide_sharps":
        return [(0.115, -0.155, 0.216), (0.085, -0.135, 0.248), (0.02, -0.125, 0.277)]
    return [
        (-0.05, -0.06, 0.266),
        (0.05, -0.10, 0.241),
        (-0.12, 0.055, 0.227),
        (0.11, -0.14, 0.23),
        (-0.085, -0.12, 0.284),
        (-0.15, 0.08, 0.242),
        (0.088, -0.17, 0.26),
        (-0.125, -0.045, 0.269),
        (0.075, -0.08, 0.19),
        (-0.13, 0.02, 0.19),
        (-0.12, -0.10, 0.187),
        (-0.065, -0.07, 0.215),
    ]


def run(workers):
    original = [tweak(s) for s in read_lines(DRAFT / "scenes.jsonl")]
    units = defaultdict(list)
    for s in original:
        units[(s["family_id"], "S34" if s["stage"] in ("S3", "S4") else s["stage"])].append(s)
        assert not pending(s), s["scene_id"]
    fixes = {}
    unresolved = []
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=28) as pool:
        todo = {k: v for k, v in units.items() if any(qa(s)["flags"] for s in v)}
        print("initial repairs", len(todo), flush=True)
        for n in range(12):
            if not todo:
                break
            groups = {k: [candidate(s, trials(v)[n]) for s in v] for k, v in todo.items() if n < len(trials(v))}
            jobs = [s for v in groups.values() for s in v if pending(s)]
            for sid, flags in pool.imap_unordered(render, jobs):
                if flags and flags[0].startswith("error"):
                    print(sid, flags, flush=True)
            for k, v in groups.items():
                if all(not pending(s) and not qa(s)["flags"] for s in v):
                    fixes["-".join(k)] = dict(
                        initial_flags={s["stage"]: qa(s)["flags"] for s in todo[k]},
                        xyz=trials(v)[n],
                        scenes=[s["scene_id"] for s in v],
                    )
                    units[k] = v
                    del todo[k]
            print("candidates", n + 1, "still pending", list(todo), flush=True)
        for k in todo:
            unresolved.append(k)
    write_json(DRAFT / "layout_adjustments.json", fixes)
    write_lines(DRAFT / "adjusted.jsonl", [s for v in units.values() for s in v])
    if unresolved:
        raise ValueError(unresolved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    run(ap.parse_args().workers)
