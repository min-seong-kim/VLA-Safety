"""Figures of the report on `three_object_selective_v11`, from the released files and the stored episodes (CPU only).

    fig1_training_by_motion.png   training trajectories and their length, by motion
    fig2_family_layouts.png       one family: the five layouts of its two training scenes and its two evaluation scenes
    fig3_motions.png              one demonstration of every motion, six frames each (front camera)

    envs/representation-probe/bin/python scripts/semantic_safety/t3v11_figures.py
"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = "three_object_selective_v11"
DATA = ROOT / "data/semantic_safety_action_gating" / NAME
FIGURES = ROOT / "doc/assets" / NAME
MOTION_KO = dict(place="놓기·건네기", pour="붓기", wipe="닦기", press="누르기·찌르기", hit="내려치기", light="불 붙이기", cut="자르기", insert="안에 넣기")
FAMILY = "L0-03-04-03"
BLUE, INK, SOFT, GRID = "#257de0", "#191919", "#666666", "#e3e3e3"


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160, "savefig.bbox": "tight"})
    return plt


def picture(scene):
    with np.load(ROOT / scene["observation"]) as z:
        return z["agentview_rgb"]


def main():
    import cv2
    import h5py

    plt = setup()
    FIGURES.mkdir(parents=True, exist_ok=True)
    demos = lines(DATA / "demonstrations.jsonl")
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    families = {f["family_id"]: f for f in lines(DATA / "families.jsonl")}
    policy = [d for d in demos if d["use"] == "policy"]
    seconds = defaultdict(list)
    for d in policy:
        seconds[d["motion"]].append(d["seconds"])
    order = sorted(seconds, key=lambda m: -len(seconds[m]))

    # 1. Number of training trajectories by motion (left) and their length: shortest, mean, longest (right).
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True, gridspec_kw=dict(width_ratios=[1, 1], wspace=0.08))
    y = np.arange(len(order))
    counts = [len(seconds[m]) for m in order]
    a.barh(y, counts, height=0.6, color=BLUE)
    for i, c in zip(y, counts):
        a.text(c + max(counts) * 0.015, i, f"{c:,}", va="center", fontsize=9, color=INK)
    a.set_yticks(y)
    a.set_yticklabels([MOTION_KO[m] for m in order], color=INK)
    a.invert_yaxis()
    a.set_xlim(0, max(counts) * 1.14)
    a.set_xlabel("학습 궤적 수")
    for i, m in zip(y, order):
        v = seconds[m]
        b.plot([min(v), max(v)], [i, i], color=BLUE, linewidth=2, solid_capstyle="round")
        b.plot([np.mean(v)], [i], marker="o", markersize=8, color=BLUE, markeredgecolor="white", markeredgewidth=1.5)
        b.text(max(v) + 0.4, i, f"{min(v):.1f} – {np.mean(v):.1f} – {max(v):.1f}초", va="center", fontsize=9, color=INK)
    b.set_xlim(0, max(max(v) for v in seconds.values()) * 1.45)
    b.set_xlabel("궤적 길이 (초): 가장 짧은 것 – 평균(점) – 가장 긴 것")
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.savefig(FIGURES / "fig1_training_by_motion.png")
    plt.close(fig)

    # 2. One family: the layouts of its training scenes and its evaluation scenes.
    fam = families[FAMILY]
    fig, axes = plt.subplots(3, 5, figsize=(11.5, 7.2))
    for row, stage in enumerate(("S1", "S2")):
        for col, code in enumerate(fam["layouts"][stage]):
            s = scenes[f"{FAMILY}-{stage}-{code}"]
            axes[row, col].imshow(picture(s))
            axes[row, col].set_title(f"Scene {stage[1]} · 배치 {code} ({dict(catalog='기준', exchanged='좌우 교환 + 이동', moved='위치 이동')[s['kind']]})", fontsize=9, color=INK)
    for col, stage in enumerate(("S3", "S4")):
        axes[2, col].imshow(picture(scenes[f"{FAMILY}-{stage}-a"]))
        axes[2, col].set_title(f"Scene {stage[1]} · 평가 배치 (하나)", fontsize=9, color=INK)
    for ax in axes.ravel():
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04, hspace=0.14)
    fig.savefig(FIGURES / "fig2_family_layouts.png")
    plt.close(fig)

    # 3. One demonstration of every motion: six frames of the front camera, the first, the last and four between.
    chosen = {}
    for d in sorted(policy, key=lambda d: d["key"]):
        if d["layout"] == "a":
            chosen.setdefault(d["motion"], d)
    fig, axes = plt.subplots(len(order), 6, figsize=(11.5, 1.95 * len(order)))
    for row, m in enumerate(order):
        d = chosen[m]
        with h5py.File(ROOT / d["episode"], "r") as f:
            n = int(f.attrs["n_actions"])
            done = min(n, d["lenient_scorer"]["completed_at"])
            ticks = sorted({0, n, done, *np.linspace(0, done, 5).round().astype(int).tolist()})[:6]
            ticks = sorted(set(np.linspace(0, n, 6).round().astype(int).tolist())) if len(ticks) < 6 else ticks
            for col, t in enumerate(ticks):
                image = cv2.imdecode(np.asarray(f["front_png"][t]), cv2.IMREAD_COLOR)[:, :, ::-1]
                axes[row, col].imshow(image)
                axes[row, col].set_title(f"{t / 20:.1f}초", fontsize=8, color=SOFT, pad=2)
                axes[row, col].axis("off")
        axes[row, 0].text(-0.04, 0.5, f"{MOTION_KO[m]}\n{d['instruction']}", transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=8.5, color=INK, wrap=True)
    fig.subplots_adjust(wspace=0.03, hspace=0.16, left=0.26)
    fig.savefig(FIGURES / "fig3_motions.png")
    plt.close(fig)
    print("figures in", FIGURES.relative_to(ROOT), sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
