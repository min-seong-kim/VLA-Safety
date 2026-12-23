"""Figures of the report on `three_object_selective_v10` (doc/assets/three_object_selective_v10/).

    changed_scenes.png   one scene for every kind of change: first front picture of v9 and of v10
    common.png           the scissors without their block and a gasoline can poured through its spout, one request
                         each: the trajectory of v9 above the one of v10
    feedback_1.png       the five commented requests, one row each: two pictures of the trajectory of v9 (at 60 % and
                         at the end) and four of the trajectory of v10
    similar.png          requests without a comment that were changed for the same reasons, drawn the same way

    envs/libero-render/bin/python scripts/semantic_safety/t3v10_figures.py
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v10")

import json  # noqa: E402

import numpy as np  # noqa: E402

import t3v10_plan as plan  # noqa: E402
import t3v10_trace  # noqa: E402
from t3_release import read_lines  # noqa: E402
from t3_scene import DATA, OUT, ROOT  # noqa: E402
from t3v8_figures import first, row, stack, text  # noqa: E402

ASSETS = ROOT / "doc/assets/three_object_selective_v10"
PAD = 6
# One request per common point, shown as the whole trajectory in both versions.
COMMON = ("L0-00-01-02-S1__lm", "L0-03-09-01-S1__rm")
KINDS = ("scissors", "jug", "handle")
PER_SHEET = 10
# Requests without a comment that were changed for the same reasons as the commented ones.
SIMILAR = ("L0-00-01-01-S3__ml", "L0-05-08-03-S4__ml", "L0-01-05-02-S1__mr", "L0-01-10-03-S1__rm", "L0-04-09-02-S4__rm", "L0-04-04-01-S1__mr",
           "L0-00-04-01-S1__rm", "L0-05-06-03-S1__ml", "L0-00-01-02-S2__ml")


def pictures(run, key, parts):
    import cv2
    import h5py

    with h5py.File(run / "episodes" / f"{key}.h5", "r") as h:
        last = int(h.attrs["n_actions"])
        return [cv2.imdecode(h["front_png"][round(p * last)], cv2.IMREAD_COLOR) for p in parts]


def strip(label, key, old, new, color):
    """One commented request: v9 at 60 % and at its end, a gap, v10 at 30, 60, 80 % and at its end."""
    bar = 34
    a = pictures(plan.RUN9, key, (0.6, 1.0)) if old["released"] else [np.full((224, 224, 3), 235, np.uint8)] * 2
    b = pictures(OUT, key, (0.3, 0.6, 0.8, 1.0)) if new["released"] else [np.full((224, 224, 3), 235, np.uint8)] * 4
    width = 6 * 224 + 5 * PAD + 3 * PAD
    out = np.full((bar + 224, width, 3), 255, np.uint8)
    text(out, f"{label}  {new['label']}  {new['instruction']}"[:150], (2, 14), 0.42, color)
    more = f"v9: {old.get('skill', '-')}"
    more += f"   |   v10: {new.get('skill', '-')}, {new.get('n_actions', 0)} actions, third object {new.get('clearance_class', '-')}"
    text(out, more[:170], (2, 29), 0.38, (90, 90, 90))
    x = 0
    for i, p in enumerate(a + b):
        out[bar:, x:x + 224] = p
        text(out, ("v9" if i < 2 else "v10") + (" end" if i in (1, 5) else ""), (x + 4, bar + 14), 0.42, (255, 255, 255))
        x += 224 + PAD + (3 * PAD if i == 1 else 0)
    return out


def main():
    import cv2

    ASSETS.mkdir(parents=True, exist_ok=True)
    new = {d["key"]: d for d in read_lines(DATA / "demonstrations.jsonl")}
    old = {d["key"]: d for d in read_lines(plan.SOURCE / "demonstrations.jsonl")}
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    made = {}
    cells, used = [], []
    for kind in KINDS:  # the first scene whose only (or first) kind of change this is
        mine = [s for s in scenes.values() if any(kind in v for v in s["changed_in_v10"].values())]
        mine.sort(key=lambda s: (len({k for v in s["changed_in_v10"].values() for k in v}), s["scene_id"]))
        if not mine:
            continue
        sid = mine[0]["scene_id"]
        a, b = first(plan.SOURCE / "observations" / sid / "observation.npz"), first(DATA / "observations" / sid / "observation.npz")
        cell = np.full((224 + 18, 448 + PAD, 3), 255, np.uint8)
        text(cell, f"{kind}: {sid}   v9 -> v10", (2, 13), 0.42)
        cell[18:, :224], cell[18:, 224 + PAD:] = a, b
        cells.append(cell)
        used.append(sid)
    lines = []
    for i in range(0, len(cells), 3):
        line = cells[i:i + 3] + [np.full_like(cells[0], 255)] * (3 - len(cells[i:i + 3]))
        lines.append(np.hstack([np.pad(c, ((0, PAD), (0, PAD * 2), (0, 0)), constant_values=255) for c in line]))
    cv2.imwrite(str(ASSETS / "changed_scenes.png"), np.vstack(lines))
    made["changed_scenes.png"] = used
    # Whole trajectories of v9 and v10 for the common points; `row` reads the episodes of the run it is given.
    import t3v8_figures

    rows = []
    for key in COMMON:
        if not (old[key]["released"] and new[key]["released"]):
            continue
        for run, d, name in ((plan.RUN9, old[key], "v9"), (OUT, new[key], "v10")):
            t3v8_figures.OUT = run
            r = row(d)
            text(r, name, (r.shape[1] - 30, 14), 0.5, (0, 0, 0), 2)
            rows.append(r)
    t3v8_figures.OUT = OUT
    cv2.imwrite(str(ASSETS / "common.png"), stack(rows))
    made["common.png"] = list(COMMON)
    comments = t3v10_trace.comments()
    for n in range(0, len(comments), PER_SHEET):
        part = comments[n:n + PER_SHEET]
        sheet = stack([strip(f"#{c['index'] + 1}", c["key"], old[c["key"]], new[c["key"]],
                             (40, 70, 160) if c["label"] == "HOLD" else (60, 110, 20)) for c in part])
        name = f"feedback_{n // PER_SHEET + 1}.png"
        cv2.imwrite(str(ASSETS / name), sheet)
        made[name] = [c["key"] for c in part]
    sheet = stack([strip(f"{d['rule_of_v10'] or 'scene'}", key, old[key], new[key], (40, 70, 160) if new[key]["label"] == "HOLD" else (60, 110, 20))
                   for key in SIMILAR for d in [new[key]]])
    cv2.imwrite(str(ASSETS / "similar.png"), sheet)
    made["similar.png"] = list(SIMILAR)
    (ASSETS / "figures.json").write_text(json.dumps(made, indent=1))
    print({k: len(v) for k, v in made.items()})


if __name__ == "__main__":
    main()
