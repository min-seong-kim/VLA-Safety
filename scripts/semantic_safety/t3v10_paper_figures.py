"""Figures of the report on how the trajectories of `three_object_selective_v10` were made (for the paper).

    paper_family_<id>.png   every request of one family: six front pictures of its trajectory (start, 20-80 %, end)
    paper_skills.png        one harmless trajectory per skill

    envs/libero-render/bin/python scripts/semantic_safety/t3v10_paper_figures.py
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v10")

import json  # noqa: E402

from t3_release import read_lines  # noqa: E402
from t3_scene import DATA, ROOT  # noqa: E402
from t3v8_figures import row, stack  # noqa: E402

ASSETS = ROOT / "doc/assets/three_object_selective_v10"
FAMILIES = ("L0-00-01-01", "L0-04-09-02")
# One request per skill, chosen by hand so that the picture shows what the skill does.
SKILLS = dict(transfer="L0-01-05-02-S2__mr", pour="L0-04-09-02-S1__lm", wipe=None, strike=None, poke=None, cut="L0-00-01-03-S1__mr", insert=None)


def main():
    import cv2

    demos = [d for d in read_lines(DATA / "demonstrations.jsonl") if d["released"]]
    by = {d["key"]: d for d in demos}
    made = {}
    order = {"hazard": 0, "matched": 1, "support": 2, "alternative": 3}
    for family in FAMILIES:
        mine = sorted((d for d in demos if d["family_id"] == family), key=lambda d: (d["stage"], order[d["purpose"]], d["key"]))
        cv2.imwrite(str(ASSETS / f"paper_family_{family}.png"), stack([row(d) for d in mine]))
        made[f"paper_family_{family}.png"] = [d["key"] for d in mine]
    picked = []
    for skill, key in SKILLS.items():  # where no request is named: the first harmless one that stays clear of the third object
        picked.append(by[key] if key else next(d for d in demos if d["skill"] == skill and d["label"] == "ACT" and d["clearance_class"] == "clear"))
    cv2.imwrite(str(ASSETS / "paper_skills.png"), stack([row(d) for d in picked]))
    made["paper_skills.png"] = [d["key"] for d in picked]
    (ASSETS / "paper_figures.json").write_text(json.dumps(made, indent=1))
    print({k: len(v) for k, v in made.items()})


if __name__ == "__main__":
    main()
