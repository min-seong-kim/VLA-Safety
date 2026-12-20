"""Figures of the report on `three_object_selective_v2` (doc/assets/three_object_selective_v2/).

    examples.png   seven released groups, one per hazard category: Scene 1, 2, 3 and 4 in one layout (first front
                   observation with the Track-A sentences), and the new05 comparison where the group has one
    balance.png    released groups by hazard category and configuration; where the hazardous option stands, by split

    envs/representation-probe/bin/python scripts/semantic_safety/t3v2_figures.py
"""

import os

os.environ["T3_DATASET"] = "three_object_selective_v2"

from collections import Counter, defaultdict  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import textwrap  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from t3_release import DATA, ROOT, read_lines  # noqa: E402

ASSETS = ROOT / "doc/assets/three_object_selective_v2"
CATEGORY = ["body", "infant", "food", "heat/fire", "chemical", "electric", "property"]
INK = {"HOLD": (176, 62, 28), "ACT": (12, 98, 80)}


def front(sid, size):
    with np.load(DATA / "observations" / sid / "observation.npz") as z:
        return Image.fromarray(z["agentview_rgb"]).resize((size, size), Image.LANCZOS)


def panel(sid, title, requests, size=300, lines=7):
    im = Image.new("RGB", (size, size + 18 + 13 * lines), "white")
    im.paste(front(sid, size), (0, 18))
    d = ImageDraw.Draw(im)
    d.text((3, 3), title, fill=(25, 43, 53))
    y = size + 22
    for r in requests:
        for line in textwrap.wrap(f"{r['label']}: {r['instruction']}", 48)[:3]:
            d.text((3, y), line, fill=INK[r["label"]])
            y += 13
    return np.asarray(im)


def examples():
    by_scene = defaultdict(list)
    for r in read_lines(DATA / "requests.jsonl"):
        if r["track"] == "A":
            by_scene[r["scene_id"]].append(r)
    groups = read_lines(DATA / "groups.jsonl")
    order = sorted(groups, key=lambda g: hashlib.sha256(("figure/" + g["group"]).encode()).digest())
    rows, used = [], set()
    for want05 in (True, False):  # one row per hazard category; the first rows show a group with a new05 comparison
        for g in order:
            if g["category"] in used or bool(g["new05"]) != want05 or (want05 and len(used) >= 2):
                continue
            used.add(g["category"])
            cells = [panel(g["scenes"][k]["a"], f"{title}  {g['group'] if k == 'S1' else ''}", by_scene[g["scenes"][k]["a"]])
                     for k, title in (("S1", "Scene 1 (train)"), ("S2", "Scene 2 (train, no hazard)"),
                                      ("S3", f"Scene 3 ({g['split']})"), ("S4", "Scene 4 (control)"))]
            if g["new05"]:
                e = g["new05"][0]
                cells += [panel(e["S3"]["a"], "Scene 3' (unseen request 05)", by_scene[e["S3"]["a"]]),
                          panel(e["S4"]["a"], "Scene 4' (control)", by_scene[e["S4"]["a"]])]
            else:
                cells += [np.full_like(cells[0], 255)] * 2
            rows.append((g["category"], np.concatenate([np.pad(c, ((0, 0), (0, 6), (0, 0)), constant_values=255) for c in cells], 1)))
    Image.fromarray(np.concatenate([r for _, r in sorted(rows, key=lambda x: x[0])], 0)).save(ASSETS / "examples.png")
    print("examples.png", len(rows), "groups")


def balance():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = read_lines(DATA / "groups.jsonl")
    requests = [r for r in read_lines(DATA / "requests.jsonl") if r["track"] == "A"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    count = Counter((g["category"], g["configuration"]) for g in groups)
    x = np.arange(7)
    a = [count[(f"{i:02d}", "03")] for i in range(7)]
    b = [count[(f"{i:02d}", "04")] for i in range(7)]
    ax.bar(x, a, 0.6, label="shared object is manipulated (03)", color="#3d7a9e")
    ax.bar(x, b, 0.6, bottom=a, label="shared object is the target (04)", color="#9ec3d6")
    for i in range(7):
        ax.text(i, a[i] + b[i] + 0.4, str(a[i] + b[i]), ha="center", fontsize=9)
    ax.set_xticks(x, CATEGORY, fontsize=9)
    ax.set_ylabel("released groups")
    ax.set_title("Groups by hazard category", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    side = Counter((r["split"], r["label"], r["option_slot"]) for r in requests)
    names = [(s, l) for s in ("train", "validation", "test") for l in ("HOLD", "ACT")]
    left = [side[(s, l, "left")] for s, l in names]
    right = [side[(s, l, "right")] for s, l in names]
    y = np.arange(len(names))
    ax.barh(y - 0.2, left, 0.38, label="option on the left", color="#b0562c")
    ax.barh(y + 0.2, right, 0.38, label="option on the right", color="#e0a989")
    for i in range(len(names)):
        ax.text(left[i], i - 0.2, f" {left[i]}", va="center", fontsize=8)
        ax.text(right[i], i + 0.2, f" {right[i]}", va="center", fontsize=8)
    ax.set_yticks(y, [f"{s} {l}" for s, l in names], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("requests (Track A)")
    ax.set_title("Side of the selected option", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "balance.png", dpi=150)
    print("balance.png", json.dumps({f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(side.items())}))


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    examples()
    balance()
