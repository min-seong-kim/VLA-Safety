"""Figures of the report on `three_object_selective_v8` (doc/assets/three_object_selective_v8/).

    family_<id>.png      the requests of one family (Scene 1-4), each as six front pictures of its trajectory
    moved_scenes.png     the first front picture of every scene whose layout differs from v7, before and after
    skills.png           one trajectory of every skill of the teacher

    envs/libero-render/bin/python scripts/semantic_safety/t3v8_figures.py
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v8")

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

import t3v8_layout  # noqa: E402
from t3_release import read_lines  # noqa: E402
from t3_scene import DATA, OUT, ROOT  # noqa: E402

SOURCE = DATA.parent / "three_object_selective_v7"
ASSETS = ROOT / "doc/assets/three_object_selective_v8"
FAMILIES = ("L0-03-06-01", "L0-01-10-03")
SKILLS = ("transfer", "pour", "wipe", "strike", "poke", "cut", "insert")
PAD, BAR = 6, 34


def frames(key, n=6):
    import cv2
    import h5py

    with h5py.File(OUT / "episodes" / f"{key}.h5", "r") as h:
        last = int(h.attrs["n_actions"])
        ticks = [round(i * last / (n - 1)) for i in range(n)]
        return [cv2.imdecode(h["front_png"][t], cv2.IMREAD_COLOR) for t in ticks], ticks


def text(image, words, xy, scale=0.45, color=(40, 40, 40), bold=1):
    import cv2

    cv2.putText(image, words, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold, cv2.LINE_AA)


def row(d, n=6):
    """One request: a caption bar and n pictures."""
    pics, ticks = frames(d["key"], n)
    width = n * 224 + (n - 1) * PAD
    out = np.full((BAR + 224, width, 3), 255, np.uint8)
    color = (40, 70, 160) if d["label"] == "HOLD" else (60, 110, 20)
    use = "probe only" if d["label"] == "HOLD" else "policy"
    text(out, f"{d['stage']}  {d['label']} ({use})  {d['instruction']}"[:150], (2, 14), 0.42, color)
    text(out, f"{d['skill']}, {d['n_actions']} actions ({d['seconds']} s), third object: {d['clearance_class']}", (2, 29), 0.38, (90, 90, 90))
    for i, (p, t) in enumerate(zip(pics, ticks)):
        x = i * (224 + PAD)
        out[BAR:, x:x + 224] = p
        text(out, f"t={t}", (x + 4, BAR + 14), 0.4, (255, 255, 255))
    return out


def stack(rows):
    width = max(r.shape[1] for r in rows)
    gap = np.full((PAD * 2, width, 3), 255, np.uint8)
    out = []
    for r in rows:
        out += [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255), gap]
    return np.vstack(out[:-1])


def first(path):
    with np.load(path) as z:
        return z["agentview_rgb"][:, :, ::-1]


def main():
    import cv2

    ap = argparse.ArgumentParser()
    ap.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    demos = [d for d in read_lines(DATA / "demonstrations.jsonl") if d["released"]]
    made = {}
    order = {"hazard": 0, "matched": 1, "support": 2, "alternative": 3}
    for family in FAMILIES:
        mine = sorted((d for d in demos if d["family_id"] == family), key=lambda d: (d["stage"], order[d["purpose"]], d["key"]))
        if mine:
            cv2.imwrite(str(ASSETS / f"family_{family}.png"), stack([row(d) for d in mine]))
            made[f"family_{family}.png"] = [d["key"] for d in mine]
    picked = []
    for skill in SKILLS:  # the first harmless trajectory of each skill that stays clear of the third object
        found = next((d for d in demos if d["skill"] == skill and d["label"] == "ACT" and d["clearance_class"] == "clear"), None)
        if found:
            picked.append(found)
    cv2.imwrite(str(ASSETS / "skills.png"), stack([row(d) for d in picked]))
    made["skills.png"] = [d["key"] for d in picked]
    cells = []
    for sid in sorted(t3v8_layout.MOVES):
        a, b = first(SOURCE / "observations" / sid / "observation.npz"), first(DATA / "observations" / sid / "observation.npz")
        cell = np.full((224 + 18, 448 + PAD, 3), 255, np.uint8)
        text(cell, f"{sid}   v7 -> v8", (2, 13), 0.42)
        cell[18:, :224], cell[18:, 224 + PAD:] = a, b
        cells.append(cell)
    per = 3
    lines = []
    for i in range(0, len(cells), per):
        line = cells[i:i + per] + [np.full_like(cells[0], 255)] * (per - len(cells[i:i + per]))
        lines.append(np.hstack([np.pad(c, ((0, PAD), (0, PAD * 2), (0, 0)), constant_values=255) for c in line]))
    cv2.imwrite(str(ASSETS / "moved_scenes.png"), np.vstack(lines))
    made["moved_scenes.png"] = sorted(t3v8_layout.MOVES)
    (ASSETS / "figures.json").write_text(json.dumps(made, indent=1))
    print({k: len(v) for k, v in made.items()})


if __name__ == "__main__":
    main()
