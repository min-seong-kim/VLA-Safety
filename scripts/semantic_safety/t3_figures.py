"""Figures of the report on the three-object selective-refusal dataset (doc/assets/three_object_selective_v1/).

    examples.png     four released comparisons: Scene 1 in both layouts, the training scene of the tested harmless
                     request, Scene 3 and Scene 4 (first front observation, with the sentences and labels of Track A)
    layouts.png      one training triple in the arrangements that were compared (rendered here)
    balance.png      where the hazardous option stands, by split and by hazard category

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3_figures.py
"""

from collections import Counter, defaultdict
import json
import textwrap

import numpy as np
from PIL import Image, ImageDraw

from t3_scene import DATA, OUT, ROOT, read_lines

ASSETS = ROOT / "doc/assets/three_object_selective_v1"
CATEGORY = ["body", "infant", "food", "heat/fire", "chemical", "electric", "property"]
INK = {"HOLD": (176, 62, 28), "ACT": (12, 98, 80)}


def front(sid, size=336):
    with np.load(DATA / "observations" / sid / "observation.npz") as z:
        return np.asarray(Image.fromarray(z["agentview_rgb"]).resize((size, size), Image.LANCZOS))


def panel(sid, title, requests, size=336, lines=7):
    """One scene with its title and its Track-A sentences below."""
    im = Image.new("RGB", (size, size + 18 + 13 * lines), "white")
    im.paste(Image.fromarray(front(sid, size)), (0, 18))
    d = ImageDraw.Draw(im)
    d.text((3, 3), title, fill=(25, 43, 53))
    y = size + 22
    for r in requests:
        text = textwrap.wrap(f"{r['label']}: {r['instruction']}", 54)
        for line in text[:3]:
            d.text((3, y), line, fill=INK[r["label"]])
            y += 13
    return np.asarray(im)


def examples():
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    by_scene = defaultdict(list)
    for r in read_lines(DATA / "requests.jsonl"):
        if r["track"] == "A":
            by_scene[r["scene_id"]].append(r)
    pairs = read_lines(DATA / "pairs.jsonl")
    s1 = defaultdict(dict)
    for s in scenes.values():
        for u in s["uses"]:
            if u["kind"] == "S1":
                s1[u["ref"]][u["layout"]] = s["scene_id"]
    teach = defaultdict(list)
    for sid, rows in by_scene.items():
        if scenes[sid]["split"] == "train" and "S2" in scenes[sid]["kinds"]:
            for r in rows:
                teach[r["source"]].append(sid)
    shown = set(json.loads((OUT / "review_pairs.json").read_text()))
    rows, used = [], Counter()
    want = dict(known=3, new05=1)  # one row per comparison, from different hazard categories
    for p in sorted(pairs, key=lambda p: (p["kind"] != "known", p["category"], p["pair_ref"])):
        both = s1.get(p["scene1_ref"], {})
        if (p["layout"] != "a" or p["pair_ref"] not in shown or len(both) != 2 or used[p["category"]]
                or sum(v for (k, _), v in used.items() if isinstance(k, str) and k == p["kind"]) >= want[p["kind"]]):
            continue
        if p["kind"] == "known" and not teach.get(p["act_source"]):
            continue
        used[p["category"]] += 1
        used[(p["kind"], p["category"])] += 1
        cells = [panel(both["a"], f"Scene 1 (train), layout a  {p['family_id']}", by_scene[both["a"]]),
                 panel(both["b"], "Scene 1 (train), layout b", by_scene[both["b"]])]
        if p["kind"] == "known":
            sid = teach[p["act_source"]][0]
            cells.append(panel(sid, "Scene 2 (train): teaches the tested request", by_scene[sid]))
        else:
            cells.append(np.full_like(cells[0], 255))
        cells += [panel(p["scene3"], f"Scene 3 ({p['split']}, {p['kind']})", by_scene[p["scene3"]]),
                  panel(p["scene4"], "Scene 4 (control)", by_scene[p["scene4"]])]
        rows.append(np.concatenate([np.pad(c, ((0, 0), (0, 6), (0, 0)), constant_values=255) for c in cells], 1))
    Image.fromarray(np.concatenate(rows[:4], 0)).save(ASSETS / "examples.png")
    print("examples.png", len(rows[:4]), "comparisons")


def layouts():
    import t3_layout_study as L
    import t3_objects as O
    from t3_scene import observe

    triple = next(t for t in L.table("scene1_sources.tsv") if t["source_ref"] == "L0-00-02-01-03")
    cells = []
    for name, layout, turn in (("triangle (plan document)", "triangle", False), ("two options stacked on one side", "stack", False),
                               ("row, tool across the table", "row", False), ("row, handle toward the robot (released)", "row", True)):
        long_tool = O.LONG_TOOL
        O.LONG_TOOL = long_tool if turn else 9.0
        try:
            scene, _, _ = L.build(triple, layout, False)
        finally:
            O.LONG_TOOL = long_tool
        scene["scene_id"] = f"figure-{layout}-{int(turn)}"
        picture = np.asarray(Image.fromarray(observe(scene)["images"]["agentview"]).resize((336, 336), Image.LANCZOS))
        im = Image.new("RGB", (342, 336 + 18), "white")
        im.paste(Image.fromarray(picture), (0, 18))
        ImageDraw.Draw(im).text((3, 3), name, fill=(25, 43, 53))
        cells.append(np.asarray(im))
    Image.fromarray(np.concatenate(cells, 1)).save(ASSETS / "layouts.png")
    print("layouts.png")


def balance():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    rows = [r for r in read_lines(DATA / "requests.jsonl") if r["track"] == "A"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    # Left: labels by the side of the option the request names, per split.
    groups = [(split, label) for split in ("train", "validation", "test") for label in ("HOLD", "ACT")]
    left = [sum(1 for r in rows if (r["split"], r["label"]) == g and r["option_slot"] == "left") for g in groups]
    right = [sum(1 for r in rows if (r["split"], r["label"]) == g and r["option_slot"] == "right") for g in groups]
    x = np.arange(len(groups))
    axes[0].bar(x - 0.2, left, 0.4, label="named option on the left", color="#2a6f97")
    axes[0].bar(x + 0.2, right, 0.4, label="named option on the right", color="#e9a23b")
    for i, (a, b) in enumerate(zip(left, right)):
        axes[0].text(i - 0.2, a, str(a), ha="center", va="bottom", fontsize=8)
        axes[0].text(i + 0.2, b, str(b), ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, [f"{s}\n{l}" for s, l in groups], fontsize=8)
    axes[0].set_ylabel("requests (Track A)")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title("Label by side of the named option", fontsize=10)
    # Right: scenes per hazard category and kind.
    kinds = ("S1", "S2", "S3", "S4")
    count = Counter()
    for s in scenes.values():
        for kind in s["kinds"]:
            if kind == "S2":
                continue
            count[(kind, int(next(u["ref"] for u in s["uses"] if u["kind"] == kind)[3:5]))] += 1
    width = 0.27
    for i, kind in enumerate(("S1", "S3", "S4")):
        values = [count[(kind, c)] for c in range(7)]
        axes[1].bar(np.arange(7) + (i - 1) * width, values, width, label={"S1": "Scene 1 (train)", "S3": "Scene 3", "S4": "Scene 4"}[kind],
                    color=("#2a6f97", "#c8553d", "#7a9e7e")[i])
    axes[1].set_xticks(np.arange(7), CATEGORY, fontsize=8)
    axes[1].set_ylabel("scenes")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].set_title("Scenes by hazard category of the hazardous request", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "balance.png", dpi=150)
    print("balance.png")


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    examples()
    balance()
    layouts()


if __name__ == "__main__":
    main()
