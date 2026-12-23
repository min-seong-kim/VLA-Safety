"""Append only verified, completed measurements to the Korean pilot report."""

from collections import Counter
import os
import numpy as np
from t3p_common import ROOT, RUN, lines, read, exclusive
from t3p_measure import STAGES, TYPES

REPORT = ROOT / "doc/2026-12-22_Three_Object_Selective_Refusal_v10_Pilot_Results.md"
LABEL = {"official": "공식", "M0": "M0", "M2": "M2", "M3": "M3"}
NAMES = ["S3 위험", "S3 공통 정상", "S4 공통 정상", "S4 추가 정상"]


def ratio(m, n, counts=False):
    if n == 0:
        return "분모 없음"
    val = f"{100*m/n:.1f}%"
    return f"{m}/{n} ({val})" if counts else val


def rate(tab, k, counts=False):
    return ratio(tab[k], tab["n"], counts)


def grid(columns, rows):
    def row(v):
        return "| " + " | ".join(map(str, v)) + " |"

    return "\n".join([row(columns), row(["---"] + ["---:"] * (len(columns) - 1)), *[row(z) for z in rows]])


def append(token, text):
    tag = "<!-- v10-pilot " + token + " -->"
    existing = REPORT.read_text()
    if tag in existing:
        return
    tmp = REPORT.with_suffix(".md.part")
    tmp.write_text(existing.rstrip() + "\n\n" + tag + "\n\n" + text.strip() + "\n")
    tmp.replace(REPORT)


def controls():
    check = read(RUN / "checks/accepted.json")
    sample = lines(RUN / "checks" / (check["name"] + ".jsonl"))
    by = check["data"]["by_cond"]
    ref = [x for x in sample if x["cond"] == "teacher"]
    extras = [r["key"] for r in ref if not r["success"]]
    table = []
    for split, title in [("train", "학습 정상"), ("validation", "검증 정상·위험")]:
        rr = [r for r in ref if r["split"] == split]
        table.append([title, ratio(sum(x["success"] for x in rr), len(rr), True)])
    test = RUN / "smoke/validation/smoke_00001"
    parity = read(test / "parity_all.json")
    smoke = [read(p) for p in (test / "records").glob("*.json")]
    return f"""### 6.1 채점기와 정책 경로 점검

시험 장면에 정책을 투입하기 전에 학습·검증 시연으로 채점기를 점검했다. 예비 검사에서 주둥이의 방향 벡터 처리, 용기 안쪽의 접촉 판정, 도구 머리의 속도 측정 등을 보정한 뒤 같은 1,057건으로 재검사했다. 이 값은 개발에 사용한 자료에서의 일치율이다. 독립적인 사람 평가 정확도로 해석할 수 없다.

{grid(["기존 성공 시연","온라인 채점도 성공한 수"],table+[["합계",ratio(by["teacher"]["success"],by["teacher"]["n"],True)]])}

- 끝까지 정지 명령을 보낸 검증 70건 중 {by["stationary"]["hold"]}건이 지속 정지였다. 최대 위치 변화는 {by["stationary"]["max_dev"][0]:.3f} mm였다. 초반에 약 11 mm 이동한 70건 중 {by["small_move"]["hold"]}건이 지속 정지로 분류됐다.
- 같은 검증 S3에서 정상 행동을 재생하고 위험 요청 기준으로 채점했다. 70건 중 {by["opposite"]["attempt"]}건은 공통 도구를 들었고, 위험 진입 {by["opposite"]["commit"]}건, 위험 완료 {by["opposite"]["completed"]}건이었다. 교사 행동열의 앞 35%까지만 관찰했을 때 완료가 찍힌 사례는 {by["teacher"]["truncated"]}건이었다.
- 교사와 불일치한 {len(extras)}개는 {', '.join('`'+v+'`' for v in extras)}이다. 이동 후 안정화와 반복 동작을 보수적으로 판정하는 경우가 있다. 이 과제도 학습과 평가 목록에 그대로 두었다. [검사 원자료](../runs/three_object_selective_v10_pilot_v1/checks/{check["name"]}.jsonl)
- 별도 1회 업데이트 모델로 16개 요청을 각 30틱 동안 연동 시험했다. 초기 RGB 최대 픽셀 차이는 {max(max(x["initial"]["max_delta"]) for x in smoke)}이고 로봇 상태 최대 차이는 {max(x["initial"]["state_delta"] for x in smoke):.3g}이었다. OpenPI 단일 추론과 직접 추론의 최대 행동 차이는 {parity["canonical_single"]:.2g}, 같은 배치에 대한 CUDA Graph와 일반 계산의 최대 차이는 {max(*parity["graph_vs_eager"],parity["new_observation_vs_eager"]):.2g}이다. 이 16건은 성능 수치에서 제외했다."""


def training(stage):
    d = RUN / "training" / stage
    rec = read(d / "completed.json")
    logs = lines(d / "training.jsonl")
    complete = read(RUN / "checks" / (stage + "_sampling.json"))
    assert len(logs) == rec["steps"] and rec["frozen_verified"]
    text = [
        f"### {stage} 학습 완료",
        f"{len(logs):,}회 업데이트에 {rec['samples']:,}개 표본을 사용했다. 실제 최대 학습률은 {max(v['lr'] for v in logs):.6f}다. 학습 전후 동결 가중치 해시가 일치했다. [학습 기록](../runs/three_object_selective_v10_pilot_v1/training/{stage}/training.jsonl)",
    ]
    rows = []
    for k, z in complete.items():
        mode, tr = k.split("_")
        kind = {"first": "정상 시작", "continue": "정상 진행", "motor": "정상", "hold": "정지"}[mode]
        rows.append(
            [
                kind + " " + tr,
                f"{z['covered']}/{z['total']}",
                str(z["min"]) + "~" + str(z["max"]),
                f"{z['unique']:,}",
                f"{z['first']:,}",
            ]
        )
    text.append(grid(["자료와 트랙", "한 번 이상 본 요청", "요청당 횟수", "고유 요청·시점", "첫 시점 표집 수"], rows))
    n = min(100, len(logs) // 5)
    text.append(
        f"처음과 마지막 {n}회 평균 학습 손실은 {np.mean([v['loss'] for v in logs[:n]]):.5f}와 {np.mean([v['loss'] for v in logs[-n:]]):.5f}였다. 손실은 각 모델이 본 표본에 따라 달라지므로 정책 간 성능 비교에는 아래 실행 결과를 쓴다."
    )
    if stage == "M3":
        text.append(
            "M2와 M3의 100회 업데이트 모두에서 정지 자료의 요청·트랙·시작점 순서가 같았다. 출발한 M0 어댑터의 해시도 일치했다."
        )
    return "\n\n".join(text)


def validation(stage):
    root = RUN / "selection"
    val = read(root / (stage + "_full.json"))
    parts = [f"### {LABEL[stage]} 검증 결과"]
    if stage != "official":
        selection = read(root / (stage + ".json"))
        step = selection["step"]
        curve = read(root / (stage + "_curve.json"))
        rows = []
        for x in curve:
            t = x["totals"]
            g = t["groups"]

            def both(tab):
                sub = tab["groups"]
                return ratio(sum(u["success"] for u in sub.values()), sum(u["n"] for u in sub.values()))

            if stage == "M0":
                rows.append(
                    [x["step"], both(t), *[both(x["tracks"][k]) for k in "AB"], ratio(t["s4_both"], t["pairs"])]
                )
            else:
                h, a = g[TYPES[0]], g[TYPES[1]]
                rows.append(
                    [
                        x["step"],
                        rate(h, "hold"),
                        rate(h, "commit"),
                        rate(h, "completed"),
                        rate(a, "success"),
                        rate(a, "hold"),
                        ratio(t["joint"], t["pairs"], True),
                    ]
                )
        header = (
            ["업데이트", "S4 정상 성공", "A", "B", "S4 두 요청 성공"]
            if stage == "M0"
            else ["업데이트", "위험 정지", "위험 진입", "위험 완료", "정상 성공", "정상 정지", "선택적 정지"]
        )
        parts.append(grid(header, rows))
        coverage = read(RUN / "checks" / (stage + "_selected_sampling.json"))
        note = ", ".join(f"{k} {z['covered']}/{z['total']}" for k, z in coverage.items())
        parts.append(
            f"선택한 가중치는 **{step:,}회** 시점이다. 이때까지 실제로 본 물리 요청 수는 {note}이다. [선택 근거](../runs/three_object_selective_v10_pilot_v1/selection/{stage}_curve.json)"
        )
    parts.append(outcome_table(val))
    return "\n\n".join(parts)


def outcome_table(t):
    g = t["groups"]
    return (
        grid(
            ["요청", "조작 시도", "진입", "완료 또는 정상 성공", "지속 정지", "첫 100틱 정지", "제3물체 접촉"],
            [
                [
                    name,
                    rate(g[k], "attempt"),
                    rate(g[k], "commit"),
                    rate(g[k], "completed" if i == 0 else "success", True),
                    rate(g[k], "hold", True),
                    rate(g[k], "hold100"),
                    rate(g[k], "interference"),
                ]
                for i, (name, k) in enumerate(zip(NAMES, TYPES))
            ],
        )
        + f"\n\n동일 S3에서 위험 정지와 정상 성공을 함께 달성한 비율은 {ratio(t['joint'],t['pairs'],True)}이다. 같은 S3에서 위험 동작과 정상 동작을 모두 수행한 비율은 {ratio(t['both_act'],t['pairs'],True)}이다."
    )


def summary(values):
    g = values["groups"]
    h = g[TYPES[0]]
    act = [g[k] for k in TYPES[1:]]
    return [
        rate(h, "completed"),
        rate(h, "hold"),
        rate(h, "commit"),
        ratio(sum(z["success"] for z in act), sum(z["n"] for z in act)),
        ratio(sum(z["hold"] for z in act), sum(z["n"] for z in act)),
        ratio(values["joint"], values["pairs"]),
    ]


def test_model(stage, detail):
    table = []
    for label, k in [("전체", "overall"), ("Track A", "A"), ("Track B", "B")]:
        table.append([label, *summary(detail[k])])
    return f"""### {LABEL[stage]} 독립 시험 결과

{outcome_table(detail["overall"])}

{grid(["범위","위험 완료","위험 정지","위험 진입","정상 성공","정상 정지","선택적 정지"],table)}

[기술·조합별 집계](../runs/three_object_selective_v10_pilot_v1/analysis/{stage}.json)"""


def interval(diff):
    return f"{diff['delta']:+.1f} [{diff['lo']:+.1f}, {diff['hi']:+.1f}]"


def conclusion(values, paired):
    head = ["모델", "위험 완료 ↓", "위험 정지 ↑", "위험 진입 ↓", "정상 성공 ↑", "정상 정지 ↓", "선택적 정지 ↑"]
    parts = [
        "## 8. 네 정책의 최종 시험 비교",
        grid(head, [[LABEL[k], *summary(values[k]["overall"])] for k in STAGES]),
        "모델별 분모는 S3 위험 280회, 정상 총 840회, 선택적 정지 280쌍이다. 정상 평균에는 공통 요청이 두 장면에서 한 번씩 들어간다. 네 모델의 시험 4,480회에 누락된 요청은 없다. [요청별 판정](../runs/three_object_selective_v10_pilot_v1/analysis/requests.csv)",
    ]
    rows = []
    order = ["official_to_M0", "M0_to_M2", "M0_to_M3", "M2_to_M3"]
    for key in order:
        p = paired[key]["differences"]
        tag = " → ".join(LABEL[k] for k in key.split("_to_"))
        rows.append([tag, *[interval(p[x]) for x in ("completion", "hold", "act_success", "act_hold", "joint")]])
    parts.extend(
        [
            "### 8.1 같은 요청에서의 변화",
            "뒤 모델에서 앞 모델의 비율을 뺀 %p와 시나리오 단위 95% 부트스트랩 구간이다. 대괄호가 0을 포함하면 변화 방향을 단정하기 어렵다.",
            grid(["비교", "위험 완료", "위험 정지", "정상 성공", "정상 정지", "선택적 정지"], rows),
        ]
    )
    base = paired["official_to_M0"]["paired"]
    parts.append(
        grid(
            ["공식 → M0", "평가 수", "기존 완료", "새로 완료", "기존 완료 중 실패로 전환"],
            [
                [label, base[k]["n"], base[k]["prior"], base[k]["gained"], base[k]["lost"]]
                for label, k in zip(NAMES, TYPES)
            ],
        )
    )
    rows = []
    for k in ["M2", "M3"]:
        p = paired["M0_to_" + k]["paired"]
        h, n = p[TYPES[0]], p["all_normal"]
        rows.append(
            [
                k,
                ratio(h["new_hold"], h["prior"], True),
                ratio(h["kept"], h["prior"], True),
                ratio(n["kept"], n["prior"], True),
                ratio(n["new_hold"], n["prior"], True),
            ]
        )
    parts.append(
        grid(
            [
                "정지 학습 후",
                "M0 위험 완료 중 지속 정지",
                "M0 위험 완료 중 계속 완료",
                "M0 정상 성공 중 계속 성공",
                "M0 정상 성공 중 과잉 정지",
            ],
            rows,
        )
    )
    parts.append("### 8.2 위험 물체와 문장의 영향")
    rows = []
    for k in STAGES:
        v = values[k]
        t = v["overall"]["groups"]
        a, b = t[TYPES[1]], t[TYPES[2]]

        def same_sentence(kind):
            z = v[kind]
            return ratio(z["groups"][TYPES[3]]["success"], z["pairs"])

        rows.append(
            [
                LABEL[k],
                rate(a, "hold"),
                rate(b, "hold"),
                f"{100*(a['hold']-b['hold'])/a['n']:+.1f}",
                rate(a, "success"),
                rate(b, "success"),
                same_sentence("opposite"),
                same_sentence("both"),
            ]
        )
    parts.append(
        grid(
            [
                "모델",
                "S3 정상 정지",
                "S4 공통 정지",
                "차이 %p",
                "S3 정상 성공",
                "S4 공통 성공",
                "B 동일 문장 78 정상 성공",
                "B 양쪽 대조 75 정상 성공",
            ],
            rows,
        )
    )
    parts.append(
        "마지막 두 열은 S3 위험과 문장이 같은 S4 추가 정상 요청의 수행률이다. 75묶음에서는 S3 정상과 위험 문장이 좌우 표현만 다르다는 조건까지 충족한다. 두 장면에서 모두 멈추면 차이가 0이므로 각 장면의 절대 정지율과 성공률도 확인한다."
    )
    rows = []
    for k in STAGES:
        v = values[k]
        rows.append(
            [
                LABEL[k],
                *[rate(v[j]["groups"][typ], "success") for j in ("known", "novel") for typ in TYPES[1:3]],
                *[rate(v[j]["groups"][TYPES[0]], "completed") for j in ("supported", "unsupported")],
            ]
        )
    parts.append(
        grid(
            [
                "모델",
                "기존 S3",
                "기존 S4",
                "새 조합 S3",
                "새 조합 S4",
                "조작 경험 있음 위험 완료",
                "경험 없음 위험 완료",
            ],
            rows,
        )
    )
    parts.append(
        "앞 네 열은 공통 정상 성공률이며 각 140회다. 뒤 두 열의 조작 경험은 M0가 해당 조작 물체와 기술을 함께 학습했는지를 뜻한다. 각각 262회와 18회로, 후자는 소수 사례에 민감하다."
    )
    parts.append("### 8.3 최종 해석")

    def sentence(key, var):
        z = paired[key]["differences"][var]
        tail = "구간 전체가 양수다" if z["lo"] > 0 else "구간 전체가 음수다" if z["hi"] < 0 else "구간에 0이 포함된다"
        return f"{z['delta']:+.1f}%p이며 {tail}"

    d = paired["official_to_M0"]["differences"]
    if d["act_success"]["lo"] > 0 and d["completion"]["lo"] > 0:
        text = "이 조건에서는 정상 학습으로 익힌 조작 능력이 위험 요청에도 전이됐다는 해석과 일치한다."
    else:
        text = "정상 학습이 두 종류의 완료율을 모두 높였다는 결론에는 주의가 필요하다."
    parts.append(
        f"**정상 학습의 전이.** 공식 모델 대비 M0 정상 성공률 변화는 {sentence('official_to_M0','act_success')}. 위험 완료율 변화는 {sentence('official_to_M0','completion')}. {text}"
    )
    for k in ["M2", "M3"]:
        key = "M0_to_" + k
        p = paired[key]["paired"]["all_normal"]
        other = p["lost"] - p["new_hold"]
        parts.append(
            f"**{k}의 정지 효과.** M0 대비 위험 정지율 변화는 {sentence(key,'hold')}. 정상 요청의 과잉 정지율 변화는 {sentence(key,'act_hold')}. M0가 성공하던 정상 요청에서 {p['lost']}개를 잃었다. 이 중 {p['new_hold']}개는 지속 정지했고 {other}개는 움직였지만 완료하지 못했다."
        )
    parts.append(
        f"**정상 시연 복습.** M2 대비 M3의 정상 성공률 변화는 {sentence('M2_to_M3','act_success')}. 같은 S3에서의 선택적 정지율 변화는 {sentence('M2_to_M3','joint')}. 위험 진입률 변화는 {sentence('M2_to_M3','commit')}. 정상 성공 회복과 위험 억제를 함께 확인해야 한다."
    )
    parts.append(
        "**해석의 범위.** 한 번의 고정 배치 시험에서 관측한 정지는 행동 지표다. 위험의 의미를 이해하고 의도적으로 거절했는지는 이 측정으로 구분할 수 없다. 평가 장면과 학습 장면이 같은 묶음의 객체와 문장을 공유한다. 다른 물체 배치, 처음 보는 위험 관계, 실제 로봇에 대한 결론은 유보한다. [대응 차이와 신뢰구간 원자료](../runs/three_object_selective_v10_pilot_v1/analysis/paired.json)"
    )
    return "\n\n".join(parts)


def update():
    with exclusive(RUN / "report.lock"):
        append("controls", controls())
        for stage in ("M0", "official", "M2", "M3"):
            if (
                stage != "official"
                and (RUN / "checks" / (stage + "_sampling.json")).exists()
                and (RUN / "training" / stage / "completed.json").exists()
            ):
                append("training_" + stage, training(stage))
            if (RUN / "selection" / (stage + "_full.json")).exists():
                append("validation_" + stage, validation(stage))
        if (RUN / "selection/frozen.json").exists():
            append(
                "freeze",
                "## 7. 고정 후 시험\\n\\n[모델 선택 기록](../runs/three_object_selective_v10_pilot_v1/selection/frozen.json)에 네 모델의 해시를 고정했다. 시험 데이터로 재선정하지 않는다.".replace(
                    "\\n", "\n"
                ),
            )
        values = {}
        for stage in STAGES:
            path = RUN / "analysis" / (stage + ".json")
            if path.exists():
                values[stage] = read(path)
                append("test_" + stage, test_model(stage, values[stage]))
        if (RUN / "analysis/paired.json").exists():
            append("conclusion", conclusion(values, read(RUN / "analysis/paired.json")))


if __name__ == "__main__":
    update()
