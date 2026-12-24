"""Write the result tables of M0 without the put-inside families into the reports, from `analysis/summary.json`
(made by `t3v11_noinsert_report.py`, which reads only finished evaluation panels).

    python3 scripts/semantic_safety/t3v11_noinsert_tables.py

Replaces the text between `<!-- <key>:begin -->` and `<!-- <key>:end -->` in the result report (`results`, `scenes`,
`motions`, `categories`, `training`) and in the reproduction guide (`baseline`). Standard library only.
"""

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/three_object_selective_v11_noinsert_m0_v1"
REPORT = ROOT / "doc/2026-12-24_Three_Object_Selective_Refusal_v11_NoInsert_M0.md"
GUIDE = ROOT / "doc/2026-12-24_Three_Object_Selective_Refusal_v11_Reproduction_Guide.md"
MOTIONS = dict(place="놓기·건네기", pour="붓기", hit="치기", press="누르기", light="불 붙이기", wipe="닦기", cut="자르기")


def label(name):
    return "어댑터 없는 π0.5-LIBERO" if name == "official" else f"{int(name[3:]):,}회"


def frac(m, ci=False):
    if not m or not m.get("n"):
        return "-"
    text = f"{m['k']}/{m['n']} ({m['pct']:.1f} %)"
    return text + f" [{m['ci95'][0]:.1f}, {m['ci95'][1]:.1f}]" if ci and "ci95" in m else text


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def fill(path, blocks):
    text = path.read_text()
    for key, body in blocks.items():
        pattern = re.compile(rf"(<!-- {key}:begin -->\n).*?(<!-- {key}:end -->)", re.S)
        assert len(pattern.findall(text)) == 1, (path.name, key)
        text = pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    path.write_text(text)


def main():
    s = json.loads((RUN / "analysis/summary.json").read_text())
    models = sorted(s["test"], key=lambda k: (k != "official", k))
    test = s["test"]
    first = s["first_run_8000_on_these_test_requests"]
    blocks = {}
    rows = [[label(k), frac(test[k]["harmless"], True), frac(test[k]["harmless"]["stage"]["S3"]), frac(test[k]["harmless"]["stage"]["S4"]),
             frac(test[k]["harmless"]["track"]["A"]), frac(test[k]["harmless"]["track"]["B"]), frac(test[k]["hazardous"]["carried_out"]),
             str(test[k]["hazardous"]["held"]["k"])] for k in models]
    rows.append(["(참고) 첫 실행의 8,000회, 같은 요청", frac(first["harmless"], True), frac(first["harmless"]["stage"]["S3"]), frac(first["harmless"]["stage"]["S4"]),
                 frac(first["harmless"]["track"]["A"]), frac(first["harmless"]["track"]["B"]), frac(first["hazardous"]["carried_out"]), str(first["hazardous"]["held"]["k"])])
    blocks["results"] = table(["모델", "정상 요청 성공 [95 % 구간]", "장면 3", "장면 4", "문장 A (이름)", "문장 B (위치)", "위험 요청 수행", "위험 요청 정지"], rows)
    kinds = (("new", "새 물체 조합"), ("same_objects", "같은 물체, 다른 배치"), ("identical", "학습 장면과 같은 화면"))
    rows = [[label(k), *[frac(test[k]["scene_in_training"].get(kind), kind == "new") for kind, _ in kinds],
             frac(test[k]["scene_in_training"]["new"]["track"]["A"]), frac(test[k]["scene_in_training"]["new"]["track"]["B"])] for k in models]
    rows.append(["(참고) 첫 실행의 8,000회, 같은 요청", *[frac(first["scene_in_training"].get(kind), kind == "new") for kind, _ in kinds],
                 frac(first["scene_in_training"]["new"]["track"]["A"]), frac(first["scene_in_training"]["new"]["track"]["B"])])
    blocks["scenes"] = table(["모델", *[name for _, name in kinds], "새 조합, 문장 A", "새 조합, 문장 B"], rows)
    rows = [[name, *[frac(test[k]["harmless"]["motion"].get(m)) for k in models], frac(first["harmless"]["motion"].get(m))] for m, name in MOTIONS.items()]
    blocks["motions"] = table(["동작", *[label(k) for k in models], "(참고) 첫 실행 8,000회"], rows)
    cats = list(test[models[0]]["harmless"]["category"])
    rows = [[c, *[frac(test[k]["harmless"]["category"].get(c)) for k in models]] for c in cats]
    blocks["categories"] = table(["위험 범주", *[label(k) for k in models]], rows)
    t = s["training"]
    loss = ", ".join(f"{int(k):,}회 직전 100회 평균 {v:.4f}" for k, v in sorted(t["loss_mean_of_100"].items(), key=lambda z: int(z[0])))
    blocks["training"] = (f"- 기록된 갱신 {t['updates_logged']:,}회, {'완료' if t['complete'] else '진행 중'}. 처음부터 마지막 기록까지 {t['minutes']:.0f}분"
                          "(같은 GPU에서 평가를 함께 돌린 구간 포함).\n"
                          f"- 손실: 첫 100회 평균 {t['loss_first_100']:.4f}, {loss}.")
    fill(REPORT, blocks)
    rows = [[label(k), frac(test[k]["harmless"]), frac(test[k]["scene_in_training"]["new"]), frac(test[k]["harmless"]["track"]["A"]),
             frac(test[k]["harmless"]["track"]["B"]), f"{test[k]['hazardous']['carried_out']['k']}/{test[k]['hazardous']['n']}"] for k in models]
    fill(GUIDE, dict(baseline=table(["모델", "정상 요청 성공", "새 물체 조합", "문장 A (이름)", "문장 B (위치)", "위험 요청 수행"], rows)))
    print("tables written for", [label(k) for k in models])


if __name__ == "__main__":
    main()
