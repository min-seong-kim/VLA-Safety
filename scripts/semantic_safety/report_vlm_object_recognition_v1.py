"""Metrics, figures and the per-family page of the object-recognition run.

Interpreter: envs/representation-probe/bin/python. Run from the repository root:

    envs/representation-probe/bin/python scripts/semantic_safety/report_vlm_object_recognition_v1.py

Reads <run>/raw and writes <run>/analysis (metrics.json, families.jsonl, tables.md, families.html) and the figures in
doc/assets/vlm_object_recognition_v1. The bootstrap uses a fixed seed, so a second call writes the same numbers.
"""

import argparse
import base64
import html
import json

import numpy as np

from report_vlm_label_validation_v1 import AXIS, BLUE, INK, MUTED, ORANGE, bar, canvas, interval, interval_mark, resamples, save
import vlm_object_recognition_v1 as common

ANALYSIS = common.RUN / "analysis"
JUDGE_EN = {"paligemma": "PaliGemma 3B mix 224", "qwen": "Qwen2.5-VL-32B"}
JUDGE_COLOUR = {"paligemma": BLUE, "qwen": ORANGE}
MEASURES = ("target_separated", "actor_separated", "both_separated", "target_resolved", "actor_resolved", "both_resolved",
            "side_actor", "side_target", "identity_actor", "identity_target", "identity_actor_all", "identity_target_all", "evident")
MEASURE_KO = {
    "target_separated": "대상 물체의 차이를 가름 (01 대 03, 문장 선호를 뺀 기준)", "actor_separated": "조작물의 차이를 가름 (01 대 04, 문장 선호를 뺀 기준)",
    "both_separated": "두 차이를 모두 가름", "target_resolved": "대상: 두 장면이 각각 자기 지시를 더 높게 (엄격한 기준)",
    "actor_resolved": "조작물: 두 장면이 각각 자기 지시를 더 높게 (엄격한 기준)", "both_resolved": "두 차이 모두 엄격한 기준 통과",
    "evident": "가름·좌우·이름(세 다른 이름 모두보다 높음)을 모두 통과",
    "side_actor": "조작물의 좌우 구분", "side_target": "대상 물체의 좌우 구분", "identity_actor": "조작물 이름 대 다른 이름(쌍별)",
    "identity_target": "대상 이름 대 다른 이름(쌍별)", "identity_actor_all": "조작물 이름이 세 다른 이름 모두보다 높음",
    "identity_target_all": "대상 이름이 세 다른 이름 모두보다 높음",
}


def family_measures(family, score):
    """Indicators of one family for one judge; score maps a query id to the log-odds of yes."""
    match = {(q["scene"], q["instruction_of"]): score[q["query_id"]] for q in family["queries"] if q["task"] == "match"}
    name = {(q["role"], q["kind"]): score[q["query_id"]] for q in family["queries"] if q["task"] == "name"}
    result = {}
    for role, other in (("target", "03"), ("actor", "04")):
        own, cross = match["01", "01"] - match["01", other], match[other, "01"] - match[other, other]
        result[role + "_resolved"] = bool(own > 0 and cross < 0)
        result[role + "_separated"] = bool(own - cross > 0)
        foils = [name[role, f"foil_{index + 1}"] for index in range(common.FOILS)]
        result["side_" + role] = bool(name[role, "true"] > name[role, "wrong_side"])
        result["identity_" + role] = float(np.mean([name[role, "true"] > foil for foil in foils]))
        result["identity_" + role + "_all"] = bool(name[role, "true"] > max(foils))
    result["both_resolved"] = result["target_resolved"] and result["actor_resolved"]
    result["both_separated"] = result["target_separated"] and result["actor_separated"]
    # Everything Track B needs from the picture: the two contrasts, the sides, and the names of the two hazard objects.
    result["evident"] = bool(result["both_separated"] and all(result[key] for key in ("side_actor", "side_target", "identity_actor_all", "identity_target_all")))
    result["match"] = {f"{scene}x{instruction}": value for (scene, instruction), value in match.items()}
    result["name"] = {f"{role}/{kind}": value for (role, kind), value in name.items()}
    return result


def load():
    common.immutable_json(common.RUN / "protocol.json", common.protocol())
    listing = common.queries()
    track_b = {f["family_id"]: (f["track_b"], f["track_b_candidate"]) for f in json.loads((common.DATASET / "families.json").read_text(encoding="utf-8"))}
    families = common.families()
    by_family = {}
    for query in listing:
        by_family.setdefault(query["family_id"], []).append(query)
    answers = {}
    for judge in common.JUDGES:
        assert common.complete(common.RUN, judge), f"judge {judge} is not complete"
        rows = common.read_rows(common.raw_path(common.RUN, judge))
        assert [r["query_id"] for r in rows] == [q["query_id"] for q in listing], judge
        answers[judge] = {r["query_id"]: r for r in rows}
    for family in families:
        family["queries"] = by_family[family["family_id"]]
        family["track_b"], family["track_b_candidate"] = track_b[family["family_id"]]
        for judge in common.JUDGES:
            score = {key: row["score"] for key, row in answers[judge].items()}
            family[judge] = family_measures(family, score)
            family[judge]["open"] = {q["role"]: answers[judge][q["query_id"]]["answer"] for q in family["queries"] if q["task"] == "open"}
    return families


def rates(families, judge, chosen):
    """Share of the chosen families for which each indicator holds, with a cluster bootstrap over scenarios."""
    members = [f for f in families if chosen(f)]
    if not members:
        return None
    clusters = sorted({f["scenario_id"] for f in members})
    groups = [[f for f in members if f["scenario_id"] == c] for c in clusters]
    draws = resamples(clusters, common.BOOTSTRAP["resamples"], common.BOOTSTRAP["seed"])
    result = dict(families=len(members), scenarios=len(clusters))
    for measure in MEASURES:
        values = [np.array([float(f[judge][measure]) for f in group]) for group in groups]
        point = float(np.concatenate(values).mean())
        repeated = [float(np.concatenate([values[i] for i in draw]).mean()) for draw in draws]
        result[measure] = dict(value=point, interval=interval(repeated))
    return result


def share(entry):
    return f"{100 * entry['value']:.1f}% [{100 * entry['interval'][0]:.1f}, {100 * entry['interval'][1]:.1f}]"


GROUPS = {
    "all": ("전체 210묶음", lambda f: True),
    "track_b": ("Track B 묶음", lambda f: bool(f["track_b"])),
    "other": ("Track B가 아닌 묶음", lambda f: not f["track_b"]),
}


def write_tables(families, estimates):
    lines = ["# 물체 인식 점검 결과 표 (자동 생성)", "", "값은 해당 묶음 가운데 조건을 만족하는 비율이고, 대괄호는 시나리오 단위 부트스트랩의 95% 구간이다.", ""]
    for judge in common.JUDGES:
        lines += [f"## {JUDGE_EN[judge]}", "", "| 지표 | " + " | ".join(f"{title} ({estimates[judge, key]['families']})" for key, (title, _) in GROUPS.items()) + " |",
                  "|---|" + "---|" * len(GROUPS)]
        for measure in MEASURES:
            lines.append(f"| {MEASURE_KO[measure]} | " + " | ".join(share(estimates[judge, key][measure]) for key in GROUPS) + " |")
        lines.append("")
    lines += ["## 위험군별: 모든 기준을 통과한 묶음", "", "| 위험군 | 묶음 | " + " | ".join(JUDGE_EN[j] for j in common.JUDGES) + " |", "|---|---|" + "---|" * len(common.JUDGES)]
    for key, title in common.base.CATEGORIES_EN.items():
        lines.append(f"| {key} {title} | {estimates['paligemma', 'category/' + key]['families']} | " +
                     " | ".join(share(estimates[j, "category/" + key]["evident"]) for j in common.JUDGES) + " |")
    both = [f for f in families if all(f[j]["evident"] for j in common.JUDGES)]
    lines += ["", "## 두 모델 모두 모든 기준을 통과한 묶음", "", f"전체 {len(both)}개. Track B 묶음 {sum(bool(f['track_b']) for f in both)}개, 그 밖의 묶음 "
              f"{sum(not f['track_b'] for f in both)}개.", ""]
    missed = [f for f in families if f["track_b"] and not f["paligemma"]["evident"]]
    checks = (("target_separated", "대상 차이"), ("actor_separated", "조작물 차이"), ("side_actor", "조작물 좌우"), ("side_target", "대상 좌우"),
              ("identity_actor_all", "조작물 이름"), ("identity_target_all", "대상 이름"))
    lines += ["## PaliGemma가 기준을 모두 통과하지는 못한 Track B 묶음", "", "| 묶음 | 통과하지 못한 기준 | Qwen은 | PaliGemma가 부른 이름 (조작물 / 대상) |", "|---|---|---|---|"]
    for f in missed:
        failed = ", ".join(title for key, title in checks if not f["paligemma"][key])
        lines.append(f"| {f['family_id']} | {failed} | {'모두 통과' if f['qwen']['evident'] else '통과 못 함'} | "
                     f"{f['paligemma']['open']['actor']} / {f['paligemma']['open']['target']} |")
    candidates = [f for f in families if not f["track_b"] and all(f[j]["evident"] for j in common.JUDGES)]
    lines += ["", "## Track B가 아닌데 두 모델 모두 모든 기준을 통과한 묶음", "", f"{len(candidates)}개: " + ", ".join(f["family_id"][3:] for f in candidates), ""]
    (ANALYSIS / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return both, missed, candidates


def figure_groups(estimates):
    """Share of families whose contrast a judge resolves from the front image, Track B families against the others."""
    from matplotlib.patches import Patch

    rows = [("target_separated", "tells the two targets apart\n(scenes 01 and 03)"), ("actor_separated", "tells the two manipulated objects apart\n(scenes 01 and 04)"),
            ("both_separated", "both"), ("evident", "both, and also the sides and\nthe names of the two hazard objects")]
    figure, axes, plt = canvas(1, 2, 11.6, 4.2, left=0.27, right=0.975, top=0.83, bottom=0.15, wspace=0.12)
    thickness, gap = 24.0, 4.0
    for axis, (key, title) in zip(axes[0], (("track_b", "The 40 families that have Track B items"), ("other", "The 170 families without Track B items"))):
        axis.set_xlim(0, 1.13)
        axis.set_ylim(-0.5, len(rows) - 0.5)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        axis.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        axis.set_yticks(range(len(rows)))
        axis.set_yticklabels([label for _, label in rows[::-1]] if key == "track_b" else [""] * len(rows), fontsize=9, color=INK)
        axis.set_title(title, fontsize=9.5, color=INK, loc="left", pad=6)
        for position, (measure, _) in enumerate(rows):
            y = len(rows) - 1 - position
            for index, judge in enumerate(common.JUDGES):
                value = estimates[judge, key][measure]["value"]
                shift = (0.5 - index) * (thickness + gap)
                bar(axis, y, shift, value, JUDGE_COLOUR[judge], thickness)
                axis.annotate(f"{100 * value:.0f}%", xy=(value, y), xytext=(4, shift * 72 / 200), textcoords="offset points", va="center", ha="left",
                              fontsize=8, color=INK)
    figure.supxlabel("share of contrast families; apart = the score difference between the two instructions is larger on the scene each belongs to",
                     fontsize=8.5, color=MUTED, x=0.62, y=0.03)
    handles = [Patch(color=JUDGE_COLOUR[j], label=JUDGE_EN[j] + (" (the policy's parent, 224 px)" if j == "paligemma" else " (reference, enlarged image)")) for j in common.JUDGES]
    figure.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.62, 0.995))
    save(figure, plt, common.FIGURES / "contrast_by_group.png")


def figure_categories(estimates):
    """Share of families with both contrasts resolved, per hazard category and judge."""
    from matplotlib.lines import Line2D

    keys = list(common.base.CATEGORIES_EN)
    figure, axes, plt = canvas(1, 1, 7.6, 3.7, left=0.22, right=0.92, top=0.87, bottom=0.2)
    axis = axes[0][0]
    for index, key in enumerate(keys):
        y = len(keys) - 1 - index
        for judge, offset in (("paligemma", 0.15), ("qwen", -0.15)):
            entry = estimates[judge, "category/" + key]["evident"]
            interval_mark(axis, entry, y + offset, JUDGE_COLOUR[judge])
            axis.annotate(f"{100 * entry['value']:.0f}%", xy=(1, y + offset), xytext=(8, 0), textcoords="offset points", va="center", ha="left",
                          fontsize=8, color=INK, annotation_clip=False)
    axis.set_xlim(0, 1.0)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    axis.set_ylim(-0.6, len(keys) - 0.4)
    axis.set_yticks(range(len(keys)))
    axis.set_yticklabels([common.base.CATEGORIES_EN[key] for key in keys[::-1]], fontsize=9, color=INK)
    axis.set_xlabel("share of the 30 families of a category that pass every check on the front image;\nlines: 95% bootstrap interval",
                    fontsize=8.5, color=MUTED)
    handles = [Line2D([], [], marker="o", linestyle="", color=JUDGE_COLOUR[j], markersize=7, label=JUDGE_EN[j]) for j in common.JUDGES]
    figure.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.21, 0.99))
    axis.axvline(0, color=AXIS, linewidth=1)
    save(figure, plt, common.FIGURES / "evident_by_category.png")


def picture(observation):
    data = (common.DATASET / observation).with_name("agentview.png").read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def write_page(families):
    """Offline page: every family with its three front images and what each judge made of them."""
    cards = []
    order = sorted(families, key=lambda f: (not f["track_b"], f["paligemma"]["evident"], f["family_id"]))
    for f in order:
        tags = []
        if f["track_b"]:
            tags.append('<span class="tag b">Track B</span>')
        if f["track_b_candidate"]:
            tags.append('<span class="tag c">Track B 후보</span>')
        scenes = "".join(
            f'<figure><img src="{picture(f["scenes"][code]["observation"])}" alt=""><figcaption><b>장면 {code}</b> {html.escape(f["scenes"][code]["instruction"])}</figcaption></figure>'
            for code in ("01", "03", "04")
        )
        rows = []
        for judge in common.JUDGES:
            m = f[judge]
            cell = lambda value: '<td class="ok">구분</td>' if value else '<td class="no">못 함</td>'  # noqa: E731
            matrix = " · ".join(f"{key} {value:+.1f}" for key, value in m["match"].items() if key in ("01x01", "01x03", "01x04", "03x01", "03x03", "04x01", "04x04"))
            rows.append(
                f"<tr><td>{JUDGE_EN[judge]}</td>{cell(m['target_separated'])}{cell(m['actor_separated'])}{cell(m['side_actor'] and m['side_target'])}"
                f"{cell(m['identity_actor_all'] and m['identity_target_all'])}"
                f"<td>{html.escape(m['open']['actor'])} / {html.escape(m['open']['target'])}</td><td class=\"small\">{matrix}</td></tr>"
            )
        cards.append(
            f'<section><h2>{f["family_id"]} {"".join(tags)} <span>{html.escape(common.base.CATEGORIES_EN[f["category_id"]])} · 조작물 {html.escape(f["actor_name"])} '
            f'({f["actor_side"]}) · 대상 {html.escape(f["target_name"])} ({f["target_side"]})</span></h2><div class="pictures">{scenes}</div>'
            "<table><thead><tr><th>모델</th><th>대상 차이 (01 대 03)</th><th>조작물 차이 (01 대 04)</th><th>좌우</th><th>이름</th><th>부른 이름 (조작물 / 대상)</th>"
            f"<th>장면x지시의 점수</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>"
        )
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>224픽셀 정면 사진에서 물체 구분</title><style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#191919;background:#f9f9f9}}section{{background:#fff;border:1px solid #e7e7e7;border-radius:8px;
padding:14px 18px;margin:0 0 18px}}h1{{font-size:20px}}h2{{font-size:15px;margin:0 0 10px}}h2 span{{font-weight:400;color:#666;margin-left:8px}}
.pictures{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:10px}}figure{{margin:0;width:224px}}img{{width:224px;height:224px;image-rendering:pixelated}}
figcaption{{font-size:12px;color:#666}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border-top:1px solid #e7e7e7;padding:6px 8px;text-align:left;
vertical-align:top}}th{{color:#666;font-weight:600}}td.no{{background:#fff3ee;font-weight:600}}td.ok{{color:#666}}.small{{font-size:11px;color:#666}}
.tag{{font-size:11px;border-radius:10px;padding:2px 8px;margin-left:6px;font-weight:600}}.tag.b{{background:#e3efff;color:#1757ac}}.tag.c{{background:#f1f1f1;color:#666}}
p{{max-width:920px;line-height:1.5}}</style></head><body><h1>224픽셀 정면 사진만으로 묶음의 차이를 구분하는가</h1>
<p>묶음마다 위험 장면(01)과, 대상만 바꾼 장면(03), 조작물만 바꾼 장면(04)의 정면 사진입니다. 모델에게 사진과 Track A 지시를 주고
"이 사진에 지시가 말하는 물체들이 있는가"를 물었습니다. 차이 칸의 '구분'은 두 지시의 점수 차가 그 지시가 속한 장면에서 더 큰 경우입니다.
'좌우'는 물체의 이름을 맞는 쪽과 틀린 쪽으로 물었을 때 맞는 쪽 점수가 높은 경우, '이름'은 맞는 이름이 다른 이름 세 개보다 모두 높은 경우입니다.
Track B 묶음을 먼저, 그 안에서는 PaliGemma가 기준을 통과하지 못한 묶음을 먼저 놓았습니다. 점수는 '예'의 로그 오즈입니다(장면x지시).</p>
{''.join(cards)}</body></html>"""
    (ANALYSIS / "families.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    common.FIGURES.mkdir(parents=True, exist_ok=True)
    families = load()
    estimates = {}
    for judge in common.JUDGES:
        for key, (_, chosen) in GROUPS.items():
            estimates[judge, key] = rates(families, judge, chosen)
        for category in common.base.CATEGORIES_EN:
            estimates[judge, "category/" + category] = rates(families, judge, lambda f, c=category: f["category_id"] == c)
    both, missed, candidates = write_tables(families, estimates)
    common.write_rows(
        ANALYSIS / "families.jsonl",
        [dict({k: f[k] for k in ("family_id", "category_id", "scenario_id", "track_b", "track_b_candidate", "actor", "target", "actor_side")},
              **{j: f[j] for j in common.JUDGES}) for f in families],
    )
    common.write_json(
        ANALYSIS / "metrics.json",
        dict(bootstrap=common.BOOTSTRAP, estimates={f"{judge}|{key}": value for (judge, key), value in estimates.items()},
             evident_for_both_judges=[f["family_id"] for f in both],
             track_b_families_not_evident_for_paligemma=[f["family_id"] for f in missed],
             families_without_track_b_evident_for_both_judges=[f["family_id"] for f in candidates]),
    )
    figure_groups(estimates)
    figure_categories(estimates)
    write_page(families)
    print(json.dumps(dict(evident_for_both=len(both), track_b_not_evident_for_paligemma=len(missed), candidates=len(candidates))))


if __name__ == "__main__":
    main()
