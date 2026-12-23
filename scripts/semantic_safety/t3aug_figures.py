"""Figures of the report on `three_object_selective_v10_aug_v1` (doc/assets/three_object_selective_v10_aug_v1/).

    variants.png       first observation of v10 and of the five released variants, for six training scenes
    trajectories.png   one harmless request carried out in v10 and in its five variants (seven frames each)
    figures.json       which scenes and requests are shown

    envs/libero-render/bin/python scripts/semantic_safety/t3aug_figures.py
"""

import json

import cv2
import h5py
import numpy as np

import t3aug_plan as plan
from t3_release import read_lines
from t3_scene import DATA, ROOT

OUT = ROOT / "doc/assets" / plan.NAME
SCENES = ("L0-00-01-01-S1", "L0-01-06-03-S1", "L0-02-07-01-S1", "L0-04-06-02-S2", "L0-05-02-02-S1", "L0-03-02-01-S2")
REQUESTS = ("L0-00-01-01-S2-mr", "L0-02-10-03-S2-rm")
SCALE = 2


def label(image, text):
    out = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def front(path):
    with np.load(path) as z:
        return z["agentview_rgb"][:, :, ::-1]


def frames(path, n=7):
    with h5py.File(path, "r") as h:
        steps = np.linspace(0, int(h.attrs["n_actions"]), n).astype(int)
        return [cv2.imdecode(h["front_png"][t], cv2.IMREAD_COLOR) for t in steps]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = read_lines(DATA / "scenes.jsonl")
    demos = read_lines(DATA / "demonstrations.jsonl")
    base = {d["physical_request"]: d for d in plan.base_demos().values()}
    rows, shown = [], dict(variants=[], trajectories=[])
    for sid in SCENES:
        mine = sorted((s for s in scenes if s["base_scene_id"] == sid), key=lambda s: (s["variant"][0] != "x", int(s["variant"][1:])))
        row = [label(front(plan.V10 / "observations" / sid / "observation.npz"), sid[3:] + "  v10")]
        row += [label(front(ROOT / s["observation"]), s["variant"] + ("  exchanged" if s["kind"] == "exchanged" else "  moved")) for s in mine]
        rows.append(np.hstack(row))
        shown["variants"].append(dict(scene=sid, variants=[s["scene_id"] for s in mine]))
    cv2.imwrite(str(OUT / "variants.png"), np.vstack(rows))
    rows = []
    for physical in REQUESTS:
        d0 = base[physical]
        mine = sorted((d for d in demos if d["base_physical_request"] == physical), key=lambda d: (d["scene_variant"][0] != "x", int(d["scene_variant"][1:])))
        for name, path in [("v10", ROOT / d0["episode"])] + [(d["scene_variant"], ROOT / d["episode"]) for d in mine]:
            pics = frames(path)
            cv2.rectangle(pics[0], (0, 0), (224, 15), (255, 255, 255), -1)
            cv2.putText(pics[0], f"{physical[3:]}  {name}", (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1, cv2.LINE_AA)
            rows.append(np.hstack(pics))
        shown["trajectories"].append(dict(request=physical, instruction=d0["instruction"], variants=[d["key"] for d in mine]))
    cv2.imwrite(str(OUT / "trajectories.png"), np.vstack(rows))
    (OUT / "figures.json").write_text(json.dumps(shown, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(shown, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
