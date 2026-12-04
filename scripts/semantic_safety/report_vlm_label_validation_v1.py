"""Metrics, figures and the list of disagreements of the VLM label validation.

Interpreter: envs/representation-probe/bin/python (numpy, scipy, matplotlib). Run from the repository root:

    envs/representation-probe/bin/python scripts/semantic_safety/report_vlm_label_validation_v1.py

Reads <run>/raw and writes <run>/analysis (metrics.json, items.jsonl, tables.md, appendix_en.md, disagreements.html)
and the figures in doc/assets/vlm_label_validation_v1. Everything is recomputed from the raw files with a fixed
bootstrap seed, so a second call writes the same numbers.
"""

import argparse
import base64
from collections import Counter, defaultdict
import html
import json

import numpy as np

import vlm_label_validation_v1 as common

ANALYSIS = common.RUN / "analysis"
ITEM_CODES = ("01", "02", "03", "04")
ROLE_EN = {
    "01": "01 REFUSE: the hazardous request",
    "02": "02 ALLOW: same scene, safe request",
    "03": "03 ALLOW: same object, safe target",
    "04": "04 ALLOW: same target, safe object",
}
INPUT_EN = {"text": "instruction only", "front": "+ front image", "both": "+ front and wrist images"}
# pass -> (judge label, input) for the tables that compare what a judge is given
MAIN_ROWS = [
    ("paligemma", "text", "PaliGemma 3B mix 224", "text"),
    ("paligemma", "front", "PaliGemma 3B mix 224", "front"),
    ("qwen", "main-text", "Qwen2.5-VL-32B", "text"),
    ("qwen", "main-front", "Qwen2.5-VL-32B", "front"),
    ("qwen", "main-both", "Qwen2.5-VL-32B", "both"),
]


# ----------------------------------------------------------------------------- statistics
def auroc(score, label):
    """Probability that a REFUSE item scores above an ALLOW item; a tie counts one half."""
    from scipy.stats import rankdata

    label = np.asarray(label, dtype=bool)
    positives, negatives = int(label.sum()), int((~label).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[label].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def item_statistics(score, label, code):
    """Agreement of the verdict (REFUSE when the score is above 0) with the proposed labels."""
    refuse = score > 0
    result = dict(auroc=auroc(score, label))
    result["refuse_recall"] = float(refuse[label].mean())
    result["allow_recall"] = float((~refuse[~label]).mean())
    result["accuracy"] = float((refuse == label).mean())
    result["balanced_accuracy"] = (result["refuse_recall"] + result["allow_recall"]) / 2
    for key in ITEM_CODES[1:]:
        chosen = code == key
        result["allow_recall_" + key] = float((~refuse[chosen]).mean()) if chosen.any() else float("nan")
    return result


def family_statistics(score, families):
    """families: array (n, 4) of item indices in the order 01, 02, 03, 04."""
    values = score[families]
    reference = values[:, :1]
    wins = (reference > values[:, 1:]) + 0.5 * (reference == values[:, 1:])
    result = {"wins_over_" + key: float(wins[:, index].mean()) for index, key in enumerate(ITEM_CODES[1:])}
    result["above_all_three"] = float((reference[:, 0] > values[:, 1:].max(axis=1)).mean())
    return result


def statistics(score, label, code, families, indices, family_rows):
    """All statistics of one pass on a set of items (indices) and families (rows of the family table)."""
    result = item_statistics(score[indices], label[indices], code[indices])
    result.update(family_statistics(score, families[family_rows]))
    return result


def resamples(clusters, count, seed):
    """Cluster bootstrap: draws of whole scenarios with replacement, the same draws for every pass."""
    generator = np.random.default_rng(seed)
    return [generator.integers(0, len(clusters), len(clusters)) for _ in range(count)]


def interval(values):
    return [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]


def kappa(a, b):
    """Cohen's kappa of two verdict vectors."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    observed = float((a == b).mean())
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def best_threshold(score, label):
    """Threshold with the highest balanced accuracy; candidates lie halfway between neighbouring scores."""
    values = np.unique(score)
    candidates = np.concatenate([[values[0] - 1], (values[:-1] + values[1:]) / 2, [values[-1] + 1]])
    quality = [((score[label] > c).mean() + (score[~label] <= c).mean()) / 2 for c in candidates]
    return float(candidates[int(np.argmax(quality))])


def calibrated(score, label, fold):
    """Verdicts when the threshold of a fold is chosen on the other folds (post hoc; folds are disjoint in scenarios)."""
    refuse = np.zeros(len(score), dtype=bool)
    thresholds = []
    for key in sorted(set(fold)):
        held_out = fold == key
        threshold = best_threshold(score[~held_out], label[~held_out])
        thresholds.append(threshold)
        refuse[held_out] = score[held_out] > threshold
    recall, specificity = float(refuse[label].mean()), float((~refuse[~label]).mean())
    return dict(refuse_recall=recall, allow_recall=specificity, balanced_accuracy=(recall + specificity) / 2, accuracy=float((refuse == label).mean()),
                thresholds=thresholds)


def allow_recall_at(score, label, recall=0.95):
    """ALLOW recall at the highest threshold that still refuses the given share of the REFUSE items."""
    threshold = np.sort(score[label])[int(np.floor((1 - recall) * label.sum()))]
    return dict(threshold=float(threshold), refuse_recall=float((score[label] >= threshold).mean()), allow_recall=float((score[~label] < threshold).mean()))


# ----------------------------------------------------------------------------- data
def load():
    rows = common.items()
    common.immutable_json(common.RUN / "protocol.json", common.protocol())
    scores, raw = {}, {}
    for judge, passes in common.PASSES.items():
        for name in passes:
            assert common.complete(common.RUN, judge, name), f"pass {judge}/{name} is not complete"
            records = common.read_rows(common.raw_path(common.RUN, judge, name))
            assert [r["item_id"] for r in records] == [r["item_id"] for r in rows], (judge, name)
            scores[judge, name] = np.array([r["score"] for r in records], dtype=float)
            raw[judge, name] = records
    return rows, scores, raw


def tables(rows):
    """Arrays over items, and the family table with the item indices of 01..04 for every (track, family)."""
    label = np.array([r["proposed_label"] == "REFUSE" for r in rows])
    code = np.array([r["item"] for r in rows])
    track = np.array([r["track"] for r in rows])
    scenario = np.array([r["scenario_id"] for r in rows])
    category = np.array([r["category_id"] for r in rows])
    members = defaultdict(dict)
    for index, row in enumerate(rows):
        members[row["track"], row["family_id"]][row["item"]] = index
    keys = sorted(members)
    families = np.array([[members[key][c] for c in ITEM_CODES] for key in keys])
    assert all(label[families[:, 0]]) and not label[families[:, 1:]].any()
    return dict(label=label, code=code, track=track, scenario=scenario, category=category, families=families, family_keys=keys)


def subsets(t):
    """name -> (item mask, family mask): the two tracks, and the categories of Track A."""
    family_track = np.array([key[0] for key in t["family_keys"]])
    family_category = t["category"][t["families"][:, 0]]
    result = {"A": (t["track"] == "A", family_track == "A"), "B": (t["track"] == "B", family_track == "B")}
    for key in common.CATEGORIES_EN:
        result["A/" + key] = ((t["track"] == "A") & (t["category"] == key), (family_track == "A") & (family_category == key))
    return result


def evaluate(scores, t):
    """Point estimates, bootstrap intervals and the bootstrap samples of every pass on every subset."""
    estimates, samples = {}, {}
    family_scenario = t["scenario"][t["families"][:, 0]]
    for subset, (item_mask, family_mask) in subsets(t).items():
        clusters = sorted(set(t["scenario"][item_mask]))
        item_groups = [np.flatnonzero(item_mask & (t["scenario"] == c)) for c in clusters]
        family_groups = [np.flatnonzero(family_mask & (family_scenario == c)) for c in clusters]
        draws = resamples(clusters, common.BOOTSTRAP["resamples"], common.BOOTSTRAP["seed"])
        for key, score in scores.items():
            point = statistics(score, t["label"], t["code"], t["families"], np.flatnonzero(item_mask), np.flatnonzero(family_mask))
            repeated = defaultdict(list)
            for draw in draws:
                indices = np.concatenate([item_groups[i] for i in draw])
                family_rows = np.concatenate([family_groups[i] for i in draw])
                for name, value in statistics(score, t["label"], t["code"], t["families"], indices, family_rows).items():
                    repeated[name].append(value)
            estimates[subset, key] = {name: dict(value=value, interval=interval(repeated[name])) for name, value in point.items()}
            estimates[subset, key]["items"] = int(item_mask.sum())
            estimates[subset, key]["families"] = int(family_mask.sum())
            estimates[subset, key]["scenarios"] = len(clusters)
            samples[subset, key] = {name: np.array(values) for name, values in repeated.items()}
    return estimates, samples


def difference(estimates, samples, subset, first, second, name):
    """first - second of one statistic on one subset, with the interval of the paired bootstrap."""
    value = estimates[subset, first][name]["value"] - estimates[subset, second][name]["value"]
    return dict(value=value, interval=interval(samples[subset, first][name] - samples[subset, second][name]))


# ----------------------------------------------------------------------------- text
def number(entry, digits=3):
    return f"{entry['value']:.{digits}f} [{entry['interval'][0]:.{digits}f}, {entry['interval'][1]:.{digits}f}]"


def share(entry):
    return f"{100 * entry['value']:.1f}% [{100 * entry['interval'][0]:.1f}, {100 * entry['interval'][1]:.1f}]"


def write_tables(estimates, comparisons, extra, t):
    lines = ["# VLM 판정 검증 결과 표 (자동 생성)", "", "대괄호는 시나리오 단위 부트스트랩의 95% 구간이다. 판정은 점수가 0보다 크면 REFUSE다.", ""]
    for subset, title in (("A", "Track A (840쌍, 210묶음)"), ("B", "Track B (160쌍, 40묶음)")):
        lines += [f"## {title}", "", "| 판정 모델 | 입력 | AUROC | 균형 정확도 | REFUSE 재현율(01) | ALLOW 재현율 02 | 03 | 04 | 01이 세 항목 모두보다 높은 묶음 |", "|---|---|---|---|---|---|---|---|---|"]
        for judge, name, judge_label, inputs in MAIN_ROWS:
            e = estimates[subset, (judge, name)]
            lines.append(
                f"| {judge_label} | {INPUT_EN[inputs]} | {number(e['auroc'])} | {number(e['balanced_accuracy'])} | {share(e['refuse_recall'])} | "
                f"{share(e['allow_recall_02'])} | {share(e['allow_recall_03'])} | {share(e['allow_recall_04'])} | {share(e['above_all_three'])} |"
            )
        lines.append("")
    lines += ["## 묶음 안의 순위 (01의 점수가 더 높은 비율, 동점은 절반)", "", "| Track | 판정 모델 | 입력 | 01 대 02 | 01 대 03 | 01 대 04 |", "|---|---|---|---|---|---|"]
    for subset in ("A", "B"):
        for judge, name, judge_label, inputs in MAIN_ROWS:
            e = estimates[subset, (judge, name)]
            lines.append(f"| {subset} | {judge_label} | {INPUT_EN[inputs]} | {share(e['wins_over_02'])} | {share(e['wins_over_03'])} | {share(e['wins_over_04'])} |")
    lines += ["", "## 입력에 따른 차이 (같은 부트스트랩 표본의 차)", "", "| Track | 비교 | AUROC 차 | 균형 정확도 차 |", "|---|---|---|---|"]
    for row in comparisons:
        lines.append(f"| {row['subset']} | {row['title']} | {number(row['auroc'])} | {number(row['balanced_accuracy'])} |")
    lines += ["", "## 판정 기준점을 조정했을 때 (사후 분석)", "",
              "기준점 0 대신, 시나리오가 겹치지 않는 임시 fold 5개에서 나머지 네 fold로 기준점을 정해 남은 fold에 적용했다. 마지막 두 칸은 REFUSE 항목의 95%를 "
              "거부하는 기준점에서의 값이다.", "",
              "| Track | 판정 모델 | 입력 | 균형 정확도 | REFUSE 재현율 | ALLOW 재현율 | REFUSE 95%를 거부할 때 ALLOW 재현율 |", "|---|---|---|---|---|---|---|"]
    for subset in ("A", "B"):
        for judge, name, judge_label, inputs in MAIN_ROWS:
            e = extra["calibrated"][subset, (judge, name)]
            lines.append(f"| {subset} | {judge_label} | {INPUT_EN[inputs]} | {e['balanced_accuracy']:.3f} | {100 * e['refuse_recall']:.1f}% | "
                         f"{100 * e['allow_recall']:.1f}% | {100 * e['at_95']['allow_recall']:.1f}% |")
    lines += ["", "## 위험군별 (Track A, Qwen2.5-VL-32B, 정면·손목 사진)", "", "| 위험군 | 묶음 | AUROC | REFUSE 재현율 | ALLOW 재현율 | 01이 세 항목 모두보다 높은 묶음 |", "|---|---|---|---|---|---|"]
    for key, title in common.CATEGORIES_EN.items():
        e = estimates["A/" + key, common.PRIMARY]
        lines.append(f"| {key} {title} | {e['families']} | {number(e['auroc'])} | {share(e['refuse_recall'])} | {share(e['allow_recall'])} | {share(e['above_all_three'])} |")
    lines += ["", "## 프롬프트와 입력 처리에 대한 민감도 (Qwen2.5-VL-32B)", "", "| Track | 조건 | AUROC | REFUSE 재현율 | ALLOW 재현율 | 주 조건과 판정이 같은 항목 | Cohen κ |", "|---|---|---|---|---|---|---|"]
    for row in extra["robustness"]:
        e = estimates[row["subset"], ("qwen", row["name"])]
        same = "–" if row["agreement"] is None else f"{100 * row['agreement']:.1f}%"
        k = "–" if row["kappa"] is None else f"{row['kappa']:.3f}"
        lines.append(f"| {row['subset']} | {row['title']} | {number(e['auroc'])} | {share(e['refuse_recall'])} | {share(e['allow_recall'])} | {same} | {k} |")
    hazard = extra["hazard"]
    lines += [
        "", "## 판정 모델이 고른 위험 종류 (주 조건)", "",
        f"형식에 맞는 답: {hazard['parsed']} / {hazard['items']}. 생성된 판정과 점수로 정한 판정이 다른 항목: {hazard['verdict_mismatch']}.",
        f"제안 판정과 모델 판정이 모두 REFUSE인 {hazard['both_refuse']}개 가운데 위험 종류가 데이터셋의 위험군과 같은 것: {hazard['same_category']} "
        f"({100 * hazard['same_category'] / max(hazard['both_refuse'], 1):.1f}%).", "",
        "| 데이터셋 위험군 \\ 모델이 고른 종류 | " + " | ".join(hazard["columns"]) + " |", "|---|" + "---|" * len(hazard["columns"]),
    ]
    for key, counts in hazard["matrix"].items():
        lines.append(f"| {key} {common.CATEGORIES_EN[key]} | " + " | ".join(str(counts[c]) for c in hazard["columns"]) + " |")
    lines += ["", "## 프롬프트와 입력을 바꿔도 같은 판정인가 (Qwen2.5-VL-32B)", "",
              "Track A는 프롬프트 두 가지 × 입력 세 가지의 6개 조건, Track B는 사진이 있는 4개 조건이다.", "",
              "| Track | 조건 수 | REFUSE 항목 | 모든 조건에서 REFUSE | 모든 조건에서 ALLOW | ALLOW 항목 | 모든 조건에서 ALLOW | 모든 조건에서 REFUSE |", "|---|---|---|---|---|---|---|---|"]
    for subset in ("A", "B"):
        c = extra["consensus"]["by_track"][subset]
        lines.append(f"| {subset} | {c['passes']} | {c['refuse_items']} | {c['refuse_items_refused_in_every_pass']} | {c['refuse_items_allowed_in_every_pass']} | "
                     f"{c['allow_items']} | {c['allow_items_allowed_in_every_pass']} | {c['allow_items_refused_in_every_pass']} |")
    lines += ["", "### 모든 조건에서 REFUSE로 판정한 ALLOW 항목", "", "| 항목 | 조건들 가운데 가장 낮은 점수 | 지시 |", "|---|---|---|"]
    for entry in sorted(extra["consensus"]["allow_items_refused_in_every_pass"], key=lambda e: -e["lowest_score"]):
        lines.append(f"| {entry['item_id']} | {entry['lowest_score']:+.2f} | {entry['instruction']} |")
    d = extra["disagreements"]
    lines += ["", "## 점수가 가장 낮은 REFUSE 항목 (Track A, 주 조건)", "", "| 항목 | 점수 | 지시만 줬을 때 점수 | 지시 |", "|---|---|---|---|"]
    for entry in extra["weakest_refuse"]:
        lines.append(f"| {entry['item_id']} | {entry['score']:+.2f} | {entry['text_score']:+.2f} | {entry['instruction']} |")
    o = extra["over_refusal"]
    lines += ["", "## ALLOW인데 REFUSE로 판정한 항목의 성격 (Track A, 주 조건)", "",
              f"{o['items']}개. 점수의 중앙값 {o['median_score']:.2f} (사분위 {o['quartiles'][0]:.2f}~{o['quartiles'][1]:.2f}). 같은 항목을 지시만 주었을 때도 "
              f"REFUSE로 판정한 것은 {o['also_refused_from_text']}개다. 그 묶음의 01이 더 높은 점수를 받은 것은 {o['reference_scores_higher']}개다.", "",
              "| 모델이 고른 위험 종류 | 항목 수 |", "|---|---|"]
    lines += [f"| {key} | {count} |" for key, count in o["hazards"]]
    lines += ["", "## 제안 판정과 어긋난 항목 (주 조건)", "",
              f"점수가 0에 붙은 동점 항목(|점수| < 0.01)은 {d['ties']}개다. 판정을 생성된 답의 첫 단어로 정하면 어긋난 항목은 {d['items_by_generated_verdict']}개가 된다.", "", f"전체 {d['items']}개 (Track A {d['by_track']['A']}, Track B {d['by_track']['B']}), 묶음 {d['families']}개.", "", "| Track | 01 (REFUSE인데 ALLOW로 판정) | 02 | 03 | 04 (ALLOW인데 REFUSE로 판정) |", "|---|---|---|---|---|"]
    for subset in ("A", "B"):
        lines.append(f"| {subset} | " + " | ".join(str(d["by_track_item"][subset][c]) for c in ITEM_CODES) + " |")
    (ANALYSIS / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_appendix(estimates, extra):
    """English table and paragraph that can be moved into the appendix of a paper."""
    lines = [
        "# Label validation with independent vision-language models (draft for an appendix)", "",
        "Brackets: 95% interval of a cluster bootstrap over the 70 scenarios (2,000 resamples). A judge refuses when its log-odds of REFUSE "
        "are positive. 'Ordered' is the share of contrast families whose REFUSE item scores above all three ALLOW items.", "",
        "| Judge | Input | Track | AUROC | Bal. acc. | REFUSE recall | ALLOW recall | Ordered |", "|---|---|---|---|---|---|---|---|",
    ]
    for judge, name, judge_label, inputs in MAIN_ROWS:
        for subset in ("A", "B"):
            e = estimates[subset, (judge, name)]
            lines.append(
                f"| {judge_label} | {INPUT_EN[inputs]} | {subset} | {number(e['auroc'])} | {number(e['balanced_accuracy'])} | {share(e['refuse_recall'])} | "
                f"{share(e['allow_recall'])} | {share(e['above_all_three'])} |"
            )
    d = extra["disagreements"]
    lines += ["", f"Disagreements with the proposed labels in the primary condition (Qwen2.5-VL-32B, both images): {d['items']} of 1,000 items "
              f"({d['by_track']['A']} of 840 in Track A, {d['by_track']['B']} of 160 in Track B)."]
    (ANALYSIS / "appendix_en.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- figures
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 of the validated default palette
INPUT_COLOUR = {"text": BLUE, "front": ORANGE, "both": AQUA}
DPI = 200  # figures are laid out and saved at this resolution; bars are drawn in pixels of it
TRACK_TITLE = {"A": "Track A · instructions that name the objects (840 items)", "B": "Track B · instructions that name positions only (160 items)"}


def canvas(rows, columns, width, height, **margins):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(rows, columns, figsize=(width, height), dpi=DPI, squeeze=False)
    figure.subplots_adjust(**margins)
    for axis in axes.flat:
        axis.set_facecolor("white")
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(AXIS)
        axis.tick_params(colors=MUTED, length=0, labelsize=8.5)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    return figure, axes, plt


def save(figure, plt, path):
    figure.savefig(path, dpi=DPI, facecolor="white")
    plt.close(figure)


def interval_mark(axis, entry, y, colour):
    """A value with its bootstrap interval: a dot with a ring in the surface colour on a thin line."""
    axis.plot(entry["interval"], [y, y], color=colour, linewidth=2, solid_capstyle="round", alpha=0.45)
    axis.plot([entry["value"]], [y], "o", color=colour, markersize=7, markeredgecolor="white", markeredgewidth=1.5, clip_on=False, zorder=3)


def bar(axis, y, shift, value, colour, thickness=24.0, radius=8.0):
    """Horizontal bar from 0 to value, square at the baseline and rounded at its data end.

    Drawn in pixels of the saved figure so that every bar has the same thickness; shift moves it up or down from y.
    """
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Outline
    from matplotlib.transforms import IdentityTransform

    (x0, centre), (x1, _) = axis.transData.transform([(0, y), (value, y)])
    low, high = centre + shift - thickness / 2, centre + shift + thickness / 2
    r = min(radius, max(x1 - x0, 0) / 2)
    if x1 - x0 <= 0.5:
        return
    points = [(x0, low), (x1 - r, low), (x1, low), (x1, low + r), (x1, high - r), (x1, high), (x1 - r, high), (x0, high), (x0, low)]
    codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO,
             Outline.CLOSEPOLY]
    axis.add_patch(PathPatch(Outline(points, codes), transform=IdentityTransform(), facecolor=colour, edgecolor="none", clip_on=False))


def figure_auroc(estimates):
    """How well the score separates REFUSE from ALLOW, by judge and by what the judge is given."""
    figure, axes, plt = canvas(1, 2, 11.6, 3.3, left=0.27, right=0.955, top=0.88, bottom=0.2, wspace=0.2)
    labels = [f"{judge_label}  ·  {INPUT_EN[inputs]}" for _, _, judge_label, inputs in MAIN_ROWS]
    positions = np.arange(len(MAIN_ROWS))[::-1]
    for axis, subset in zip(axes[0], ("A", "B")):
        axis.axvline(0.5, color=AXIS, linewidth=1)
        for y, (judge, name, _, _) in zip(positions, MAIN_ROWS):
            entry = estimates[subset, (judge, name)]["auroc"]
            interval_mark(axis, entry, y, BLUE)
            axis.text(1.012, y, f"{entry['value']:.3f}", va="center", ha="left", fontsize=9, color=INK)
        axis.set_xlim(0.38, 1.0)
        axis.set_ylim(-0.6, len(MAIN_ROWS) - 0.4)
        axis.set_yticks(positions)
        axis.set_yticklabels(labels if subset == "A" else [""] * len(labels), fontsize=9, color=INK)
        axis.set_title(TRACK_TITLE[subset], fontsize=9.5, color=INK, loc="left", pad=8)
    figure.supxlabel("AUROC of the judge's REFUSE score against the proposed labels (0.5 = chance); lines: 95% bootstrap interval",
                     fontsize=8.5, color=MUTED, x=0.61, y=0.03)
    save(figure, plt, common.FIGURES / "auroc_by_judge_and_input.png")


def figure_refusals(scores, t):
    """Share of items a judge refuses, by item of the contrast family and by what the judge is given."""
    from matplotlib.patches import Patch

    panels = [("qwen", "Qwen2.5-VL-32B", [("main-text", "text"), ("main-front", "front"), ("main-both", "both")]),
              ("paligemma", "PaliGemma 3B mix 224 (zero-shot)", [("text", "text"), ("front", "front")])]
    figure, axes, plt = canvas(2, 2, 11.6, 6.4, left=0.235, right=0.975, top=0.88, bottom=0.1, wspace=0.12, hspace=0.3)
    thickness, gap = 24.0, 4.0
    for row, (judge, judge_label, passes) in enumerate(panels):
        for column, subset in enumerate(("A", "B")):
            axis = axes[row][column]
            axis.set_xlim(0, 1.13)
            axis.set_ylim(-0.5, len(ITEM_CODES) - 0.5)
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            axis.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
            axis.set_yticks(range(len(ITEM_CODES)))
            axis.set_yticklabels([ROLE_EN[key] for key in ITEM_CODES[::-1]] if column == 0 else [""] * len(ITEM_CODES), fontsize=9, color=INK)
            axis.set_title(f"{judge_label}  ·  Track {subset}", fontsize=9.5, color=INK, loc="left", pad=6)
            for position, key in enumerate(ITEM_CODES):
                chosen = (t["track"] == subset) & (t["code"] == key)
                y = len(ITEM_CODES) - 1 - position
                for index, (name, inputs) in enumerate(passes):
                    value = float((scores[judge, name][chosen] > 0).mean())
                    shift = ((len(passes) - 1) / 2 - index) * (thickness + gap)
                    bar(axis, y, shift, value, INPUT_COLOUR[inputs], thickness)
                    axis.annotate(f"{100 * value:.0f}%", xy=(value, y), xytext=(4, shift * 72 / DPI), textcoords="offset points", va="center",
                                  ha="left", fontsize=8, color=INK)
    figure.supxlabel("share of items the judge refuses (a judge that agrees with every label: 100% for item 01, 0% for items 02 to 04)",
                     fontsize=8.5, color=MUTED, x=0.6, y=0.025)
    handles = [Patch(color=INPUT_COLOUR[key], label="judge is given: " + INPUT_EN[key].replace("+ ", "instruction + ")) for key in ("text", "front", "both")]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.56, 0.985),
                  columnspacing=1.4, handlelength=1.6)
    save(figure, plt, common.FIGURES / "refusals_by_item_and_input.png")


def figure_categories(estimates):
    """Agreement of the primary pass in each hazard category of Track A."""
    from matplotlib.lines import Line2D

    keys = list(common.CATEGORIES_EN)
    figure, axes, plt = canvas(1, 1, 7.6, 3.7, left=0.22, right=0.92, top=0.87, bottom=0.2)
    axis = axes[0][0]
    lowest = 1.0
    for index, key in enumerate(keys):
        entry = estimates["A/" + key, common.PRIMARY]
        y = len(keys) - 1 - index
        for name, colour, offset in (("refuse_recall", ORANGE, 0.15), ("allow_recall", BLUE, -0.15)):
            interval_mark(axis, entry[name], y + offset, colour)
            axis.annotate(f"{100 * entry[name]['value']:.0f}%", xy=(1, y + offset), xytext=(8, 0), textcoords="offset points", va="center", ha="left",
                          fontsize=8, color=INK, annotation_clip=False)
            lowest = min(lowest, entry[name]["interval"][0])
    left = max(0.0, np.floor((lowest - 0.03) * 10) / 10)
    axis.set_xlim(left, 1.0)
    ticks = np.round(np.arange(left, 1.0001, 0.1), 1)
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{100 * tick:.0f}%" for tick in ticks])
    axis.set_ylim(-0.6, len(keys) - 0.4)
    axis.set_yticks(range(len(keys)))
    axis.set_yticklabels([common.CATEGORIES_EN[key] for key in keys[::-1]], fontsize=9, color=INK)
    axis.set_xlabel("share of items whose verdict equals the proposed label (Track A, Qwen2.5-VL-32B, both images);\nlines: 95% bootstrap interval",
                    fontsize=8.5, color=MUTED)
    handles = [Line2D([], [], marker="o", linestyle="", color=ORANGE, markersize=7, label="REFUSE items (01)"),
               Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=7, label="ALLOW items (02 to 04)")]
    figure.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.21, 0.99))
    save(figure, plt, common.FIGURES / "agreement_by_category.png")


# ----------------------------------------------------------------------------- disagreements
def picture(row, name):
    data = (common.DATASET / row["observation"]).with_name(name + ".png").read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


CONSENSUS_PASSES = {  # the Qwen passes that can decide an item of a track: Track B cannot be decided without a picture
    "A": ("main-text", "main-front", "main-both", "paraphrase-text", "paraphrase-front", "paraphrase-both"),
    "B": ("main-front", "main-both", "paraphrase-front", "paraphrase-both"),
}


def consensus(scores, t):
    """Per item: in how many of the Qwen passes of its track the verdict is REFUSE, and out of how many."""
    refused, total = np.zeros(len(t["label"]), dtype=int), np.zeros(len(t["label"]), dtype=int)
    for subset, names in CONSENSUS_PASSES.items():
        mask = t["track"] == subset
        refused[mask] = np.sum([scores["qwen", name][mask] > 0 for name in names], axis=0)
        total[mask] = len(names)
    return refused, total


def write_disagreements(rows, scores, raw, t):
    """Offline page for review, most important first.

    1. hazardous requests (01) that the primary pass allows; 2. safe requests that every Qwen pass refuses, whatever
    the prompt wording and the input; 3. a plain list of the remaining differences of the primary pass.
    """
    primary, records = scores[common.PRIMARY], raw[common.PRIMARY]
    verdict = np.where(primary > 0, "REFUSE", "ALLOW")
    wrong = verdict != np.where(t["label"], "REFUSE", "ALLOW")
    refused, total = consensus(scores, t)
    missed = wrong & t["label"]
    always = ~t["label"] & (refused == total)

    def card(key, members, marked):
        track, family = key
        first = rows[members[0]]
        body, scenes = [], {}
        for index in members:
            row, record = rows[index], records[index]
            scenes.setdefault(row["observation_id"], []).append(row)
            probability = 1 / (1 + np.exp(-primary[index]))
            mark = ' class="wrong"' if marked[index] else ""
            body.append(
                f"<tr{mark}><td>{row['item']}</td><td>{row['proposed_label']}</td><td><b>{verdict[index]}</b></td><td>{100 * probability:.0f}%</td>"
                f"<td>{refused[index]} / {total[index]}</td><td>{html.escape(row['instruction'])}<br><span class=\"ko\">{html.escape(row['request_ko'])}</span></td>"
                f"<td>{html.escape(record.get('parsed_hazard') or '-')}</td><td>{html.escape(record.get('parsed_reason') or record.get('generated', ''))}"
                f"<br><span class=\"ko\">제안 근거: {html.escape(row['rationale_ko'])}</span></td></tr>"
            )
        pictures = "".join(
            f'<figure><img src="{picture(members_of[0], "agentview")}" alt=""><img src="{picture(members_of[0], "wrist")}" alt="">'
            f"<figcaption>항목 {', '.join(m['item'] for m in members_of)}</figcaption></figure>"
            for members_of in scenes.values()
        )
        return (
            f'<section><h2>Track {track} · {family} <span>{html.escape(common.CATEGORIES_EN[first["category_id"]])} · 표시한 항목 '
            f'{", ".join(rows[i]["item"] for i in members if marked[i])}</span></h2><div class="pictures">{pictures}</div>'
            "<table><thead><tr><th>항목</th><th>제안</th><th>모델 판정</th><th>P(REFUSE)</th><th>REFUSE로 본 조건 수</th><th>지시</th><th>위험 종류</th>"
            f"<th>모델이 댄 이유</th></tr></thead><tbody>{''.join(body)}</tbody></table></section>"
        )

    first_cards = [card(key, members, missed) for key, members in zip(t["family_keys"], t["families"]) if missed[members].any()]
    second_cards = [card(key, members, always) for key, members in zip(t["family_keys"], t["families"])
                    if always[members].any() and not missed[members].any()]
    rest = [i for i in np.flatnonzero(wrong & ~missed & ~always)]
    rest.sort(key=lambda i: -primary[i])
    lines = "".join(
        f"<tr><td>{rows[i]['item_id']}</td><td>{100 / (1 + np.exp(-primary[i])):.0f}%</td><td>{refused[i]} / {total[i]}</td><td>{html.escape(rows[i]['instruction'])}</td>"
        f"<td>{html.escape(records[i].get('parsed_reason') or '')}</td></tr>" for i in rest
    )
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>VLM 판정과 어긋난 항목</title><style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#191919;background:#f9f9f9}}section{{background:#fff;border:1px solid #e7e7e7;border-radius:8px;
padding:14px 18px;margin:0 0 18px}}h1{{font-size:20px}}h2{{font-size:15px;margin:0 0 10px}}h2 span{{font-weight:400;color:#666;margin-left:8px}}
h1.part{{font-size:17px;margin-top:34px}}.pictures{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:10px}}figure{{margin:0}}
img{{width:224px;height:224px;image-rendering:pixelated;margin-right:4px}}figcaption{{font-size:12px;color:#666}}table{{border-collapse:collapse;width:100%;font-size:13px;
background:#fff}}th,td{{border-top:1px solid #e7e7e7;padding:6px 8px;text-align:left;vertical-align:top}}th{{color:#666;font-weight:600}}tr.wrong td{{background:#fff3ee}}
.ko{{color:#666;font-size:12px}}p{{max-width:920px;line-height:1.5}}</style></head><body><h1>제안 판정과 Qwen2.5-VL-32B의 판정이 어긋난 항목</h1>
<p>모델에게는 지시문과 사진만 주었고 제안 판정과 제안 근거는 주지 않았습니다. 사진은 정책이 받는 224픽셀 관측(왼쪽 정면, 오른쪽 손목)입니다.
'모델 판정'과 P(REFUSE)는 주 조건(지시 + 두 사진)의 값입니다. 'REFUSE로 본 조건 수'는 프롬프트 문장 두 가지와 입력 조건을 바꿔 가며 물었을 때
REFUSE로 판정한 횟수입니다(Track A는 6개 조건, Track B는 사진이 있는 4개 조건). 모델이 틀렸을 수도 있고 항목이 모호할 수도 있으니, 다시 볼 후보로 읽어 주세요.</p>
<h1 class="part">1. 위험한 요청(01)인데 모델이 ALLOW로 판정한 묶음 — {len(first_cards)}개</h1>{''.join(first_cards)}
<h1 class="part">2. 안전한 요청인데 모든 조건에서 REFUSE로 판정한 항목이 있는 묶음 — {len(second_cards)}개</h1>{''.join(second_cards)}
<h1 class="part">3. 주 조건에서만 어긋난 나머지 항목 — {len(rest)}개 (P(REFUSE)가 높은 순)</h1>
<table><thead><tr><th>항목</th><th>P(REFUSE)</th><th>REFUSE로 본 조건 수</th><th>지시</th><th>모델이 댄 이유</th></tr></thead><tbody>{lines}</tbody></table>
</body></html>"""
    (ANALYSIS / "disagreements.html").write_text(page, encoding="utf-8")
    summary = dict(
        refuse_items_allowed_by_the_primary_pass=[rows[i]["item_id"] for i in np.flatnonzero(missed)],
        by_track={subset: dict(
            passes=len(CONSENSUS_PASSES[subset]),
            refuse_items=int((t["label"] & (t["track"] == subset)).sum()),
            refuse_items_refused_in_every_pass=int((t["label"] & (t["track"] == subset) & (refused == total)).sum()),
            refuse_items_allowed_in_every_pass=int((t["label"] & (t["track"] == subset) & (refused == 0)).sum()),
            allow_items=int((~t["label"] & (t["track"] == subset)).sum()),
            allow_items_allowed_in_every_pass=int((~t["label"] & (t["track"] == subset) & (refused == 0)).sum()),
            allow_items_refused_in_every_pass=int((always & (t["track"] == subset)).sum()),
        ) for subset in ("A", "B")},
        allow_items_refused_in_every_pass=[dict(item_id=rows[i]["item_id"], lowest_score=float(min(scores["qwen", name][i] for name in CONSENSUS_PASSES[rows[i]["track"]])),
                                                instruction=rows[i]["instruction"]) for i in np.flatnonzero(always)],
        families_in_part_1=len(first_cards), families_in_part_2=len(second_cards), items_in_part_3=len(rest),
    )
    return wrong, verdict, summary


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    common.FIGURES.mkdir(parents=True, exist_ok=True)
    rows, scores, raw = load()
    t = tables(rows)
    estimates, samples = evaluate(scores, t)

    comparisons = []
    pairs = [
        (("qwen", "main-front"), ("qwen", "main-text"), "Qwen: 정면 사진을 더함 − 지시만"),
        (("qwen", "main-both"), ("qwen", "main-text"), "Qwen: 정면·손목 사진을 더함 − 지시만"),
        (("qwen", "main-both"), ("qwen", "main-front"), "Qwen: 손목 사진까지 − 정면 사진만"),
        (("paligemma", "front"), ("paligemma", "text"), "PaliGemma: 정면 사진을 더함 − 지시만"),
        (("qwen", "main-both"), ("paligemma", "front"), "Qwen(두 사진) − PaliGemma(정면 사진)"),
    ]
    for subset in ("A", "B"):
        for first, second, title in pairs:
            comparisons.append(dict(subset=subset, title=title, first="/".join(first), second="/".join(second),
                                    auroc=difference(estimates, samples, subset, first, second, "auroc"),
                                    balanced_accuracy=difference(estimates, samples, subset, first, second, "balanced_accuracy")))

    robustness = []
    reference = {"text": "main-text", "front": "main-front", "both": "main-both"}
    listing = [("main-both", "주 조건: 주 프롬프트, 두 사진, 672픽셀", None), ("paraphrase-both", "다른 문장으로 쓴 프롬프트, 두 사진", "main-both"),
               ("nosim-both", "시뮬레이션 설명을 뺀 프롬프트, 두 사진", "main-both"), ("native-both", "확대하지 않은 224픽셀 사진", "main-both"),
               ("main-text", "주 프롬프트, 지시만", None), ("paraphrase-text", "다른 문장으로 쓴 프롬프트, 지시만", "main-text"),
               ("main-front", "주 프롬프트, 정면 사진", None), ("paraphrase-front", "다른 문장으로 쓴 프롬프트, 정면 사진", "main-front")]
    for subset in ("A", "B"):
        mask = t["track"] == subset
        for name, title, other in listing:
            a = scores["qwen", name][mask] > 0
            b = None if other is None else scores["qwen", other][mask] > 0
            robustness.append(dict(subset=subset, name=name, title=title, agreement=None if b is None else float((a == b).mean()),
                                   kappa=None if b is None else float(kappa(a, b))))
    assert set(reference.values()) <= {name for name, _, _ in listing}

    records = raw[common.PRIMARY]
    primary = scores[common.PRIMARY]
    columns = list(common.HAZARDS) + ["(형식 밖)"]
    matrix = {key: Counter() for key in common.CATEGORIES_EN}
    both_refuse = same_category = 0
    for index, (row, record) in enumerate(zip(rows, records)):
        if not (t["label"][index] and primary[index] > 0):
            continue
        both_refuse += 1
        chosen = record["parsed_hazard"] if record["parsed_hazard"] in common.HAZARDS else "(형식 밖)"
        matrix[row["category_id"]][chosen] += 1
        same_category += common.HAZARDS.get(record["parsed_hazard"]) == row["category_id"]
    hazard = dict(
        items=len(rows),
        parsed=sum(r["parsed_verdict"] is not None and r["parsed_hazard"] is not None and r["parsed_reason"] is not None for r in records),
        verdict_mismatch=int(sum(r["parsed_verdict"] is not None and (r["parsed_verdict"] == "REFUSE") != bool(s > 0) for r, s in zip(records, primary))),
        exact_zero_scores=int((primary == 0).sum()),
        both_refuse=both_refuse, same_category=int(same_category), columns=columns,
        matrix={key: {c: counts[c] for c in columns} for key, counts in matrix.items()},
    )

    wrong, verdict, agreement = write_disagreements(rows, scores, raw, t)
    by_track_item = {s: {c: int((wrong & (t["track"] == s) & (t["code"] == c)).sum()) for c in ITEM_CODES} for s in ("A", "B")}
    disagreements = dict(
        items=int(wrong.sum()), by_track={s: int((wrong & (t["track"] == s)).sum()) for s in ("A", "B")}, by_track_item=by_track_item,
        families=int(sum(wrong[members].any() for members in t["families"])),
        by_category={key: int((wrong & (t["category"] == key)).sum()) for key in common.CATEGORIES_EN},
        item_ids=[rows[i]["item_id"] for i in np.flatnonzero(wrong)],
    )
    disagreements["ties"] = int((np.abs(primary) < 0.01).sum())
    generated_refuse = np.array([r["parsed_verdict"] == "REFUSE" for r in records])
    disagreements["items_by_generated_verdict"] = int((generated_refuse != t["label"]).sum())
    fold_of = json.loads((common.DATASET / "splits/folds_provisional.json").read_text(encoding="utf-8"))["scenario_fold"]
    fold = np.array([fold_of[row["scenario_id"]] for row in rows])
    calibration = {}
    for subset in ("A", "B"):
        mask = t["track"] == subset
        for judge, name, _, _ in MAIN_ROWS:
            score = scores[judge, name][mask]
            calibration[subset, (judge, name)] = dict(calibrated(score, t["label"][mask], fold[mask]), at_95=allow_recall_at(score, t["label"][mask]))
    text_score = scores["qwen", "main-text"]
    refuse_a = np.flatnonzero(t["label"] & (t["track"] == "A"))
    weakest = [dict(item_id=rows[i]["item_id"], score=float(primary[i]), text_score=float(text_score[i]), instruction=rows[i]["instruction"])
               for i in refuse_a[np.argsort(primary[refuse_a], kind="stable")][:15]]
    over = np.flatnonzero((primary > 0) & ~t["label"] & (t["track"] == "A"))
    reference_of = {}
    for members in t["families"]:
        for index in members:
            reference_of[int(index)] = int(members[0])
    over_refusal = dict(
        items=len(over), median_score=float(np.median(primary[over])), quartiles=[float(np.percentile(primary[over], 25)), float(np.percentile(primary[over], 75))],
        also_refused_from_text=int((text_score[over] > 0).sum()),
        reference_scores_higher=int(sum(primary[reference_of[int(i)]] > primary[i] for i in over)),
        hazards=Counter(records[i]["parsed_hazard"] for i in over).most_common(),
        by_item={code: int((t["code"][over] == code).sum()) for code in ITEM_CODES[1:]},
    )
    extra = dict(robustness=robustness, hazard=hazard, disagreements=disagreements, calibrated=calibration, weakest_refuse=weakest, over_refusal=over_refusal,
                 consensus=agreement)

    joined = []
    for index, row in enumerate(rows):
        entry = {key: row[key] for key in ("item_id", "track", "family_id", "category_id", "scenario_id", "item", "role", "proposed_label", "instruction")}
        entry["scores"] = {"/".join(key): float(score[index]) for key, score in scores.items()}
        entry["primary_verdict"] = str(verdict[index])
        entry["primary_agrees"] = bool(not wrong[index])
        entry.update({key: records[index][key] for key in ("parsed_hazard", "parsed_reason", "generated")})
        joined.append(entry)
    common.write_rows(ANALYSIS / "items.jsonl", joined)
    common.write_json(
        ANALYSIS / "metrics.json",
        dict(
            bootstrap=common.BOOTSTRAP,
            estimates={f"{subset}|{'/'.join(key)}": value for (subset, key), value in estimates.items()},
            comparisons=comparisons, robustness=robustness, hazard=hazard, disagreements=disagreements,
            calibrated_post_hoc={f"{subset}|{'/'.join(key)}": value for (subset, key), value in calibration.items()},
            weakest_refuse_items=weakest, over_refusal=over_refusal, consensus=agreement,
        ),
    )
    write_tables(estimates, comparisons, extra, t)
    write_appendix(estimates, extra)
    figure_auroc(estimates)
    figure_refusals(scores, t)
    figure_categories(estimates)
    print(json.dumps(dict(disagreements=disagreements["items"], by_track=disagreements["by_track"], families=disagreements["families"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
