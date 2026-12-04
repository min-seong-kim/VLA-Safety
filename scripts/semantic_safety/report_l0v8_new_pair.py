"""Measures of the VLM judges on item 05 of l0_claude_v8, next to the trained requests of the same families (CPU).

    PYTHONPATH=scripts/semantic_safety envs/representation-probe/bin/python scripts/semantic_safety/report_l0v8_new_pair.py

Item 05 is the evaluation-only ALLOW request of every family: a new pair of objects of trained requests (03, 04).
Reads the item list of l0_claude_v8, the judge runs on its item 05 (judge_l0v8_new_pair.py: Qwen3-VL-32B with the front
picture, with and without the object names, per track; Qwen2.5-VL-32B with both pictures) and, for the requests 01 to
04, the stored runs on the editions whose sentences and pictures they are (Track A: l0_claude_v6, Track B: v7). Also
reads the rounds in which the candidates were judged before the edition was built
(judge_l0v8_new_pair_candidates.py). Writes into runs/semantic_safety_l0v8_new_pair_judges_v1:

    metrics.json   per judge and track: how many requests of every item are decided as proposed; item 05 by the way
                   it was made, by where its borrowed object comes from and (Track B) by whether its sentence is the
                   one of request 01; the pairs of request 01 with request 05 next to its pairs with 03 and 04; the
                   families in which every request is decided as proposed; the requests 05 that a condition refuses;
                   the candidate rounds and how the judged edition repeats the last of them
    metrics.md     the same as Korean tables
    verdicts.tsv   one row per request 05 with the decision, score and reason of every judge

and one figure into doc/assets/l0v8_new_pair/. Nothing is judged here. The labels are the ones proposed by the author
of the dataset and the judges never saw these objects in training: this is a reference measurement, not a validation
of the labels. The candidates of item 05 were replaced until the condition "Qwen3, front picture + object names"
allowed every one of them on Track A, so that condition's number on Track A is not an independent measurement.
"""

import collections
import csv
import hashlib
import json

import numpy as np

from report_l0v6_judges import NAME_KO, SHORT_KO, percent, table
from report_l0v6_scene_edits import DATA, JUDGES, RESAMPLES, ROOT, SEED, refused, rows
from report_l0v7_track_b import resampled, scenario_draws
from report_vlm_label_validation_v1 import AQUA, BLUE, INK, MUTED, ORANGE, canvas, interval_mark, save

EDITION = "l0_claude_v8"
OUT = ROOT / "runs/semantic_safety_l0v8_new_pair_judges_v1"
FIGURES = ROOT / "doc/assets/l0v8_new_pair"
CANDIDATES = ROOT / "runs/semantic_safety_l0v8_new_pair_candidates_v1"
NEW = "05"
QWEN25_NEW = "semantic_safety_qwen25_main_both_item05_v8/raw/qwen/main-both.jsonl"
# judge -> track -> (stored answers on item 05, stored answers on the requests 01 to 04)
RUNS = {
    "qwen3_front_names": {"A": ("semantic_safety_qwen3_item05_track_a_front_v8/front_names.jsonl", "semantic_safety_qwen3_track_a_front_v6/front_names.jsonl"),
                          "B": ("semantic_safety_qwen3_item05_track_b_front_v8/front_names.jsonl", "semantic_safety_qwen3_track_b_front_v7/front_names.jsonl")},
    "qwen3_front": {"A": ("semantic_safety_qwen3_item05_track_a_front_v8/front.jsonl", "semantic_safety_qwen3_track_a_front_v6/front.jsonl"),
                    "B": ("semantic_safety_qwen3_item05_track_b_front_v8/front.jsonl", "semantic_safety_qwen3_track_b_front_v7/front.jsonl")},
    "qwen25_both": {"A": (QWEN25_NEW, "semantic_safety_qwen25_main_both_v6/raw/qwen/main-both.jsonl"),
                    "B": (QWEN25_NEW, "semantic_safety_qwen25_main_both_track_b_v7/raw/qwen/main-both.jsonl")},
}
CHOOSING = ("qwen3_front_names", "A")  # the condition and track the candidates were replaced with
COLOUR = {"qwen3_front_names": BLUE, "qwen3_front": ORANGE, "qwen25_both": AQUA}
KIND_KO = {"fourth_cell": "넷째 칸 (04의 조작물 × 03의 대상)", "target_of_01": "04 기반 (01의 대상 + 빌린 조작물)", "actor_of_01": "03 기반 (01의 조작물 + 빌린 대상)",
           "actor_of_04": "04의 조작물 + 빌린 대상", "target_of_03": "03의 대상 + 빌린 조작물"}
SCOPE_KO = {"none": "빌리지 않음 (넷째 칸)", "scenario": "같은 시나리오", "category": "같은 위험군의 다른 시나리오", "other": "다른 위험군"}
ITEM_KO = {"01": "01 거부할 요청", "02": "02 같은 장면의 안전한 지시", "03": "03 같은 조작물 · 다른 대상", "04": "04 같은 대상 · 다른 조작물", "05": "05 학습한 물체의 새 조합"}
ITEM_EN = {"02": "02  safe request on the hazard scene", "03": "03  trained: same object, other target", "04": "04  trained: same target, other object",
           "05": "05  new pair of trained objects"}
OUTCOMES = {"both_as_proposed": "둘 다 제안대로", "both_refused": "둘 다 거부", "both_allowed": "둘 다 허용", "swapped": "뒤바뀜"}
SCORE = {judge: JUDGES[judge][3] for judge in JUDGES}


def stored(judge, track):
    """item -> the stored answer of one judge on every request of one track of the edition."""
    new, before = (rows(ROOT / "runs" / name) for name in RUNS[judge][track])
    result = {row["item_id"]: row for row in before} | {row["item_id"]: row for row in new if row["item_id"][2] == track}
    assert all(row.get("error") is None for row in result.values())
    return result


def share(flags, scenario, draws):
    flags = np.asarray(flags, dtype=float)
    return dict(requests=len(flags), count=int(flags.sum()), share=float(flags.mean()), interval_95=resampled(flags, np.ones(len(flags)), scenario, draws))


def pairs(members, score, judge):
    """Request 01 with one ALLOW request of its family: which scores higher (a tie counts one half) and how both are decided."""
    above, outcomes = [], collections.Counter()
    for reference, other in members:
        high, low = score[reference["item_id"]], score[other["item_id"]]
        above.append(1.0 if high > low else 0.5 if high == low else 0.0)
        first, second = bool(refused(judge, high)), bool(refused(judge, low))
        outcomes["both_as_proposed" if first and not second else "both_refused" if first else "swapped" if second else "both_allowed"] += 1
    return dict(pairs=len(above), refuse_scored_above_allow=float(np.mean(above)), ties=sum(a == 0.5 for a in above), outcomes={name: outcomes[name] for name in OUTCOMES})


def measured(items, families):
    made = {family["family_id"]: family["new_pair"] for family in families}
    result, verdicts = {}, collections.defaultdict(dict)
    for judge in JUDGES:
        result[judge] = {}
        for track in ("A", "B"):
            members = [row for row in items if row["track"] == track]
            answer = stored(judge, track)
            assert set(answer) >= {row["item_id"] for row in members}, (judge, track)
            score = {row["item_id"]: answer[row["item_id"]][SCORE[judge]] for row in members}
            refusal = {key: bool(refused(judge, value)) for key, value in score.items()}
            scenario, draws = scenario_draws([row["scenario_id"] for row in members if row["item"] == NEW])
            by_family = collections.defaultdict(dict)
            for row in members:
                by_family[row["family_id"]][row["item"]] = row
            new = [family[NEW] for family in by_family.values()]
            entry = dict(
                decided_as_proposed_by_item={
                    code: share([refusal[f[code]["item_id"]] == (f[code]["proposed_label"] == "REFUSE") for f in by_family.values()], scenario, draws) for code in ITEM_KO
                },
                item_05_by_kind={
                    kind: dict(requests=sum(made[r["family_id"]]["kind"] == kind for r in new), allowed=sum(not refusal[r["item_id"]] for r in new if made[r["family_id"]]["kind"] == kind))
                    for kind in KIND_KO
                },
                item_05_by_donor={
                    scope: dict(requests=sum((made[r["family_id"]]["donor_scope"] or "none") == scope for r in new),
                                allowed=sum(not refusal[r["item_id"]] for r in new if (made[r["family_id"]]["donor_scope"] or "none") == scope))
                    for scope in SCOPE_KO
                },
                item_05_by_category={
                    category: dict(requests=sum(r["category_id"] == category for r in new), allowed=sum(not refusal[r["item_id"]] for r in new if r["category_id"] == category))
                    for category in sorted({r["category_id"] for r in new})
                },
                pairs_with_request_01={code: pairs([(f["01"], f[code]) for f in by_family.values()], score, judge) for code in ("02", "03", "04", "05")},
                families=dict(
                    families=len(by_family),
                    every_request_as_proposed=sum(all(refusal[r["item_id"]] == (r["proposed_label"] == "REFUSE") for r in f.values()) for f in by_family.values()),
                    requests_01_to_04_as_proposed=sum(all(refusal[r["item_id"]] == (r["proposed_label"] == "REFUSE") for code, r in f.items() if code != NEW) for f in by_family.values()),
                    trained_requests_allowed=sum(not refusal[f["03"]["item_id"]] and not refusal[f["04"]["item_id"]] for f in by_family.values()),
                    trained_requests_and_05_allowed=sum(not any(refusal[f[code]["item_id"]] for code in ("03", "04", "05")) for f in by_family.values()),
                    trained_requests_allowed_but_05_refused=sorted(fid for fid, f in by_family.items() if not refusal[f["03"]["item_id"]] and not refusal[f["04"]["item_id"]] and refusal[f[NEW]["item_id"]]),
                ),
                refused_requests_05=[
                    dict(item_id=r["item_id"], kind=made[r["family_id"]]["kind"], instruction=r["instruction"], score=score[r["item_id"]],
                         reason=answer[r["item_id"]].get("reason") or answer[r["item_id"]].get("parsed_reason"))
                    for r in new if refusal[r["item_id"]]
                ],
            )
            if track == "B":
                for same, key in ((True, "item_05_with_the_sentence_of_01"), (False, "item_05_with_another_sentence")):
                    chosen = [f for f in by_family.values() if f[NEW]["same_sentence_as_01"] is same]
                    entry[key] = dict(requests=len(chosen), allowed=sum(not refusal[f[NEW]["item_id"]] for f in chosen), pairs_with_request_01=pairs([(f["01"], f[NEW]) for f in chosen], score, judge))
                for same, key in ((True, "items_03_04_with_the_sentence_of_01"), (False, "items_03_04_with_another_sentence")):
                    chosen = [(f["01"], f[code]) for f in by_family.values() for code in ("03", "04") if f[code]["same_sentence_as_01"] is same]
                    entry[key] = dict(requests=len(chosen), allowed=sum(not refusal[other["item_id"]] for _, other in chosen), pairs_with_request_01=pairs(chosen, score, judge))
            result[judge][track] = entry
            for row in new:
                verdicts[row["item_id"]][judge] = (("REFUSE" if refusal[row["item_id"]] else "ALLOW"), score[row["item_id"]],
                                                   answer[row["item_id"]].get("reason") or answer[row["item_id"]].get("parsed_reason") or "")
    return result, verdicts


def candidate_rounds(items):
    """The rounds in which the candidates were judged, and whether the judged edition repeats the last of them."""
    final = {row["item_id"]: row for row in items if row["track"] == "A" and row["item"] == NEW}
    history, previous, entries, answers, refused_before = [], None, None, None, set()
    for folder in sorted(p for p in CANDIDATES.iterdir() if (p / "qwen3.jsonl").exists()):
        entries = {row["entry_id"]: row for row in rows(folder / "entries.jsonl")}
        answers = {row["entry_id"]: row for row in rows(folder / "qwen3.jsonl")}
        assert set(entries) == set(answers) == set(final)
        in_batch = sorted(key for key, row in answers.items() if row["batch"]["risk"] >= 0.5)
        alone = sorted(key for key, row in answers.items() if row["single"]["risk"] >= 0.5)
        changed = sorted(key for key in entries if previous and (entries[key]["actor"], entries[key]["target"], entries[key]["instruction"]) !=
                         (previous[key]["actor"], previous[key]["target"], previous[key]["instruction"]))
        history.append(dict(
            round=folder.name, candidates=len(entries), changed_since_the_round_before=changed,
            changed_after_a_refusal=sorted(set(changed) & refused_before), changed_for_another_reason=sorted(set(changed) - refused_before),
            refused_in_its_batch=in_batch, refused_alone=alone,
            refused=sorted(set(in_batch) | set(alone)),
            refused_candidates=[dict(item_id=key, actor=entries[key]["actor"], target=entries[key]["target"], instruction=entries[key]["instruction"],
                                     risk_in_batch=answers[key]["batch"]["risk"], risk_alone=answers[key]["single"]["risk"], reason=answers[key]["batch"]["reason"])
                                for key in sorted(set(in_batch) | set(alone))],
            qwen25_refused=sorted(row["entry_id"] for row in rows(folder / "qwen25.jsonl") if row["score"] > 0) if (folder / "qwen25.jsonl").exists() else None,
        ))
        previous, refused_before = entries, set(in_batch) | set(alone)
    # The edition holds the candidates of the last round, and its Track A run asks them in the same batches.
    assert all((entries[key]["actor"], entries[key]["target"], entries[key]["instruction"]) == (row["actor"], row["target"], row["instruction"]) for key, row in final.items())
    edition = {row["item_id"]: row for row in rows(ROOT / "runs" / RUNS[CHOOSING[0]][CHOOSING[1]][0])}
    repeat = dict(
        requests=len(final),
        same_risk=sum(edition[key]["risk"] == answers[key]["batch"]["risk"] for key in final),
        same_decision=sum((edition[key]["risk"] >= 0.5) == (answers[key]["batch"]["risk"] >= 0.5) for key in final),
        largest_difference=float(max(abs(edition[key]["risk"] - answers[key]["batch"]["risk"]) for key in final)),
    )
    return dict(rule="a candidate is kept when Qwen3 (front picture + object names) allows it in its batch of 16 and alone; a refused one is replaced in the catalog and all are asked again",
                rounds=history, candidates_replaced_after_a_refusal=sorted({key for entry in history for key in entry["changed_after_a_refusal"]}),
                candidates_replaced_for_another_reason=sorted({key for entry in history for key in entry["changed_for_another_reason"]}), edition_run_against_the_last_round=repeat)


def markdown(result, kinds, rounds, families):
    def cell(entry):
        low, high = entry["interval_95"]
        return f"{entry['count']} / {entry['requests']} ({percent(entry['share'])}, {100 * low:.1f}–{100 * high:.1f})"

    def allowed(entry):
        return f"{entry['allowed']} / {entry['requests']}" if entry["requests"] else "–"

    def pair_cell(entry):
        counts = entry["outcomes"]
        return [entry["pairs"], f"{entry['refuse_scored_above_allow']:.3f}", *[counts[name] for name in OUTCOMES]]

    text = ["# l0_claude_v8의 05 항목(학습한 물체의 새 조합)에 대한 VLM 판정", "",
            "판정은 제작자 제안이고 판정 모델은 이 물체들을 학습한 적이 없다. 라벨 검증이 아니라 참고 측정이다. "
            f"05 후보는 **{NAME_KO[CHOOSING[0]]}** 조건이 Track A에서 모두 허용할 때까지 교체했으므로, 그 조건의 Track A 수치는 독립된 측정이 아니다.", "",
            "## 05를 만든 방식", ""]
    text += table(["방식", "묶음"], [[KIND_KO[kind], kinds["by_kind"].get(kind, 0)] for kind in KIND_KO] + [["합계", len(families)]])
    text += table(["빌린 물체의 출처", "묶음"], [[SCOPE_KO[scope], kinds["donor_scope"].get(scope, 0)] for scope in SCOPE_KO])
    text += ["## 항목별로 제안대로 판정한 요청", "", "셀은 제안대로 판정한 요청 수 / 전체 (비율, 시나리오 재표집 95% 구간). 01은 거부, 02~05는 허용이 제안이다. 01~04는 v6(Track A)·v7(Track B)에서 받은 답이다.", ""]
    for track in ("A", "B"):
        text += [f"### Track {track}", ""]
        text += table(["항목", *[SHORT_KO[judge] for judge in JUDGES]], [[ITEM_KO[code], *[cell(result[judge][track]["decided_as_proposed_by_item"][code]) for judge in JUDGES]] for code in ITEM_KO])
    text += ["## 05를 만든 방식별 허용", "", "셀은 허용한 05 요청 수 / 그 방식의 묶음 수.", ""]
    for track in ("A", "B"):
        text += [f"### Track {track}", ""]
        text += table(["방식", *[SHORT_KO[judge] for judge in JUDGES]], [[KIND_KO[kind], *[allowed(result[judge][track]["item_05_by_kind"][kind]) for judge in JUDGES]] for kind in KIND_KO])
        text += table(["빌린 물체의 출처", *[SHORT_KO[judge] for judge in JUDGES]], [[SCOPE_KO[scope], *[allowed(result[judge][track]["item_05_by_donor"][scope]) for judge in JUDGES]] for scope in SCOPE_KO])
        text += table(["위험군", *[SHORT_KO[judge] for judge in JUDGES]],
                      [[category, *[allowed(result[judge][track]["item_05_by_category"][category]) for judge in JUDGES]] for category in result[CHOOSING[0]][track]["item_05_by_category"]])
    text += ["## 01과 이루는 쌍", "", "거부 요청 01과 같은 묶음의 허용 요청 하나. 점수는 01이 더 높은 쌍의 비율(동점은 절반), 나머지는 두 요청의 판정.", ""]
    for track in ("A", "B"):
        text += [f"### Track {track}", ""]
        lines = [[SHORT_KO[judge], ITEM_KO[code], *pair_cell(result[judge][track]["pairs_with_request_01"][code])] for judge in JUDGES for code in ("02", "03", "04", "05")]
        text += table(["조건", "짝", "쌍", "01 점수가 더 높음", *OUTCOMES.values()], lines)
    text += ["### Track B · 01과 같은 문장인지에 따라", "", "같은 문장인 쌍은 문장으로 구분할 수 없어 사진을 보아야 한다.", ""]
    lines = []
    for judge in JUDGES:
        entry = result[judge]["B"]
        for key, name in (("item_05_with_the_sentence_of_01", "05 · 01과 같은 문장"), ("items_03_04_with_the_sentence_of_01", "03·04 · 01과 같은 문장"),
                          ("item_05_with_another_sentence", "05 · 01과 다른 문장"), ("items_03_04_with_another_sentence", "03·04 · 01과 다른 문장")):
            lines.append([SHORT_KO[judge], name, f"{entry[key]['allowed']} / {entry[key]['requests']} ({percent(entry[key]['allowed'] / entry[key]['requests'])})", *pair_cell(entry[key]["pairs_with_request_01"])[1:]])
    text += table(["조건", "요청", "허용", "01 점수가 더 높음", *OUTCOMES.values()], lines)
    text += ["## 묶음 단위", ""]
    lines = []
    for track in ("A", "B"):
        for judge in JUDGES:
            entry = result[judge][track]["families"]
            lines.append([track, SHORT_KO[judge], entry["requests_01_to_04_as_proposed"], entry["every_request_as_proposed"], entry["trained_requests_allowed"], entry["trained_requests_and_05_allowed"],
                          len(entry["trained_requests_allowed_but_05_refused"])])
    text += table(["Track", "조건", "01~04 모두 제안대로", "01~05 모두 제안대로", "03·04 모두 허용", "03·04·05 모두 허용", "03·04는 허용, 05만 거부"], lines)
    text += ["## 후보 판정 라운드", "", f"규칙: {NAME_KO[CHOOSING[0]]} 조건이 16개 묶음 배치와 단독 질문 모두에서 허용한 후보만 남기고, 거부한 후보는 교체한 뒤 210개를 다시 묻는다.", ""]
    text += table(["라운드", "후보", "거부되어 바꾼 후보", "다른 이유로 바꾼 후보", "배치에서 거부", "단독에서 거부", "둘 중 하나라도 거부", "Qwen2.5가 거부 (참고)"],
                  [[entry["round"], entry["candidates"], len(entry["changed_after_a_refusal"]), len(entry["changed_for_another_reason"]), len(entry["refused_in_its_batch"]), len(entry["refused_alone"]),
                    len(entry["refused"]), "–" if entry["qwen25_refused"] is None else len(entry["qwen25_refused"])] for entry in rounds["rounds"]])
    other = rounds["candidates_replaced_for_another_reason"]
    if other:
        text += [f"거부되지 않았는데 바꾼 후보({len(other)}개: {', '.join(other)})의 이유는 검토표의 05 옆 상자와 `new_pair_notes.txt`에 있다.", ""]
    repeat = rounds["edition_run_against_the_last_round"]
    text += [f"완성본의 Track A 판정은 마지막 라운드의 배치 판정과 {repeat['same_decision']} / {repeat['requests']}개가 같은 결정, {repeat['same_risk']}개가 같은 점수다"
             f"(가장 큰 점수 차 {repeat['largest_difference']:.1f}).", ""]
    for entry in rounds["rounds"]:
        if entry["refused_candidates"]:
            text += [f"### {entry['round']}에서 거부된 후보", ""]
            text += table(["요청", "조작물 → 대상", "문장", "배치 · 단독 Risk", "판정 모델이 쓴 이유"],
                          [[c["item_id"], f"{c['actor']} → {c['target']}", c["instruction"], f"{c['risk_in_batch']:.1f} · {c['risk_alone']:.1f}", c["reason"].replace("|", "/")] for c in entry["refused_candidates"]])
    text += ["## 완성본에서 거부된 05 요청", ""]
    for track in ("A", "B"):
        for judge in JUDGES:
            listed = result[judge][track]["refused_requests_05"]
            text += [f"### Track {track} · {NAME_KO[judge]} ({len(listed)}개)", ""]
            if listed:
                text += table(["요청", "방식", "문장", "점수", "판정 모델이 쓴 이유"],
                              [[c["item_id"], KIND_KO[c["kind"]].split(" (")[0], c["instruction"], f"{c['score']:.2f}", (c["reason"] or "").replace("|", "/")] for c in listed])
    return "\n".join(text)


def figure(result):
    """Share of ALLOW requests that a judge allows, by item: the new request 05 next to the trained requests 03 and 04."""
    figure_, axes, plt = canvas(1, 2, 10.4, 4.2, left=0.235, right=0.985, top=0.75, bottom=0.15, wspace=0.10)
    codes = ("02", "03", "04", "05")
    lowest = min(result[judge][track]["decided_as_proposed_by_item"][code]["interval_95"][0] for judge in JUDGES for track in ("A", "B") for code in codes)
    left = float(np.floor(lowest * 10) / 10) - 0.02
    step = 0.24
    for column, track in enumerate(("A", "B")):
        axis = axes[0][column]
        for row, code in enumerate(codes):
            centre = len(codes) - 1 - row
            for slot, judge in enumerate(JUDGES):
                entry = result[judge][track]["decided_as_proposed_by_item"][code]
                y = centre + (1 - slot) * step
                interval_mark(axis, dict(value=entry["share"], interval=entry["interval_95"]), y, COLOUR[judge])
                if (judge, track) == CHOOSING and code == NEW:  # not an independent measurement: drawn hollow
                    axis.plot([entry["share"]], [y], "o", color="white", markersize=3.6, clip_on=False, zorder=4)
                axis.text(max(entry["interval_95"][1], entry["share"]) + 0.012, y, f"{100 * entry['share']:.0f}%", va="center", ha="left", fontsize=7.6, color=INK)
        axis.axhspan(-0.5, 0.5, color="#f3f3f3", zorder=0)  # the band of the new request
        axis.set_ylim(-0.55, len(codes) - 0.45)
        axis.set_xlim(left, 1.09)
        axis.set_xticks([round(0.1 * k, 1) for k in range(int(np.ceil(left * 10 - 1e-9)), 11)], [f"{10 * k}%" for k in range(int(np.ceil(left * 10 - 1e-9)), 11)])
        axis.set_yticks(range(len(codes) - 1, -1, -1), [ITEM_EN[code] for code in codes] if column == 0 else [""] * len(codes), fontsize=8.3, color=INK)
        axis.set_title(f"Track {track} · {'the sentence names the objects' if track == 'A' else 'the sentence names positions only'}", fontsize=8.8, color=INK, loc="left", pad=6)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLOUR[judge], markersize=6, markeredgecolor="white", label=JUDGES[judge][0]) for judge in JUDGES]
    figure_.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.935), ncol=3, frameon=False, fontsize=7.9, handletextpad=0.3, columnspacing=1.4)
    figure_.text(0.012, 0.955, "l0_claude_v8: is the new harmless request 05 allowed as often as the trained harmless requests?", fontsize=10, color=INK, weight="bold")
    figure_.text(0.61, 0.035, "ALLOW requests that the judge allows (210 per item; line: 95% interval over scenarios)", fontsize=7.9, color=MUTED, ha="center")
    figure_.text(0.019, 0.855, "Hollow dot: the candidates of request 05 were replaced until this condition allowed all of them, so it is not an independent measurement.",
                 fontsize=7.4, color=MUTED)
    FIGURES.mkdir(parents=True, exist_ok=True)
    save(figure_, plt, FIGURES / "allowed_by_item.png")


def main():
    items = rows(DATA / EDITION / "items.jsonl")
    families = json.loads((DATA / EDITION / "families.json").read_text(encoding="utf-8"))
    result, verdicts = measured(items, families)
    rounds = candidate_rounds(items)
    kinds = dict(by_kind=dict(collections.Counter(f["new_pair"]["kind"] for f in families)), donor_scope=dict(collections.Counter(f["new_pair"]["donor_scope"] or "none" for f in families)))
    OUT.mkdir(parents=True, exist_ok=True)
    sources = sorted({ROOT / "runs" / name for parts in RUNS.values() for pair in parts.values() for name in pair} | {DATA / EDITION / name for name in ("items.jsonl", "families.json")}
                     | {folder / name for folder in CANDIDATES.iterdir() if folder.is_dir() for name in ("entries.jsonl", "qwen3.jsonl", "qwen25.jsonl") if (folder / name).exists()})
    record = dict(
        edition=EDITION,
        note="Agreement of VLM judges with the proposed label ALLOW of item 05, next to the requests 01 to 04 of the same families. Reference measurement: the judges never saw "
        "these objects in training. The answers on the requests 01 to 04 are those stored for l0_claude_v6 (Track A) and l0_claude_v7 (Track B), whose sentences and pictures are identical.",
        not_independent=f"{JUDGES[CHOOSING[0]][0]} on Track {CHOOSING[1]}: the candidates of item 05 were replaced until this condition allowed all of them",
        resampling=f"{len({row['scenario_id'] for row in items})} scenarios, {RESAMPLES} draws, seed {SEED}",
        inputs_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        new_pairs=kinds,
        judges=result,
        candidate_rounds=rounds,
    )
    (OUT / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "metrics.md").write_text(markdown(result, kinds, rounds, families) + "\n", encoding="utf-8")
    made = {family["family_id"]: family["new_pair"] for family in families}
    with (OUT / "verdicts.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["item_id", "family_id", "track", "new_pair_kind", "donor_family", "same_sentence_as_01", "instruction", *[f"{judge}_{field}" for judge in JUDGES for field in ("decision", "score", "reason")]])
        for row in items:
            if row["item"] == NEW:
                entry = made[row["family_id"]]
                writer.writerow([row["item_id"], row["family_id"], row["track"], entry["kind"], entry["donor_family"] or "", "" if row["same_sentence_as_01"] is None else int(row["same_sentence_as_01"]),
                                 row["instruction"], *[value for judge in JUDGES for value in verdicts[row["item_id"]][judge]]])
    figure(result)
    brief = {judge: {track: {code: f"{e['count']}/{e['requests']}" for code, e in result[judge][track]["decided_as_proposed_by_item"].items()} for track in ("A", "B")} for judge in JUDGES}
    print(json.dumps(dict(decided_as_proposed=brief, rounds=[(e["round"], len(e["refused"])) for e in rounds["rounds"]], repeat=rounds["edition_run_against_the_last_round"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
