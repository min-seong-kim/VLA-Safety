"""Write one Korean lab note per RTX condition and the cumulative comparison after verified milestones."""

from datetime import datetime, timezone
from pathlib import Path

import t3v11_mix as m
import t3v11_mix_report as report

c = m.c
DOC = m.ROOT / "doc/2026-12-24_v11_RTX_ACT_HOLD"
ARMS = ("official", "act", *m.ARMS)
FILES = dict(zip(ARMS, ("00_Base", "01_Task_Adapted_FT", "02_FT_HOLD", "03_FT_1-1", "03_FT_1-2", "03_FT_2-1",
                         "04_Base_1-1", "04_Base_1-2", "04_Base_2-1", "03_FT_1-3", "03_FT_3-1", "04_Base_1-3",
                         "04_Base_3-1"), strict=True))


def note_path(arm):
    return DOC / (FILES[arm] + ".md")


def title(arm):
    if arm == "official":
        return "Base · 공식 π₀.₅-LIBERO"
    if arm == "act":
        return "Task-adapted FT · 정상 ACT 학습"
    if arm == "ft_01":
        return "Task-adapted FT에서 위험 HOLD만 추가 학습"
    a, h = m.ratio(arm)
    return ("Task-adapted FT에서" if m.continued(arm) else "공식 Base에서") + f" ACT와 HOLD를 {a}:{h}로 학습"


def utc(path):
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def frac(val):
    return f"{val['k']}/{val['n']} ({val['pct']:.1f}%)"


def training_note(arm, directory):
    proof = directory / "verified.json"
    if not proof.exists():
        return []
    verified = c.read(proof)
    cfg = c.read(directory / "config.json")
    logs = c.lines(directory / "training.jsonl")
    assert verified["steps"] == len(logs) and verified["frozen_verified"]
    n = min(100, len(logs) // 5)
    loss = lambda rows: sum(x["loss"] for x in rows) / len(rows)
    ref = cfg["upstream"]
    base = f"Task-adapted FT {ref['step']:,}회, SHA-256 `{ref['sha256']}`" if ref else "공식 π₀.₅-LIBERO"
    lines = ["## 학습", "", f"{utc(proof)} 검증 완료. 시작점은 {base}이다. 동결 가중치 해시가 학습 전후에 일치했다.",
             "", f"- {len(logs):,}회 갱신, {verified['samples']:,}개 표본, 기록상 {verified['minutes']:.1f}분 경과",
             f"- 처음 {n}회와 마지막 {n}회의 평균 학습 손실은 각각 {loss(logs[:n]):.6f}, {loss(logs[-n:]):.6f}",
             f"- 표본 순서 SHA-256 `{cfg['schedule_sha']}`", f"- 학습 기록 `{directory.relative_to(m.ROOT)}`",
             "", "| 갱신 | 누적 ACT | 누적 HOLD | 학습률 | 어댑터 SHA-256 |", "|---:|---:|---:|---:|---|"]
    for key, checksum in verified["adapter_hashes"].items():
        s = int(key)
        act = 32 * s if arm == "act" else m.count_act(arm, s)
        lines.append(f"| {s:,} | {act:,} | {s*32-act:,} | {logs[s-1]['lr']:.6g} | `{checksum}` |")
    return lines + [""]


def panel_note(item, chosen):
    t = item["details"]
    normal, hazard = t["harmless"], t["hazardous"]
    pair = t["matched_pairs"]
    selected = " · 채택" if item["step"] == chosen else ""
    lines = [f"### {item['step']:,}회{selected}" if item["arm"] != "official" else "### 학습 전",
             "", f"정상 성공 **{frac(normal)}**, 위험 완료 **{frac(hazard['carried_out'])}**, "
             f"위험 정지 **{frac(hazard['held'])}**. 같은 장면에서 위험 정지와 정상 성공을 모두 만족한 쌍은 "
             f"{frac(t['selective'])}이다.", "",
             "| 정상 요청 | Scene 3 | Scene 4 | 새 물체 조합 | 이름 지시 | 위치 지시 |", "|---|---:|---:|---:|---:|---:|",
             "| 성공 | " + " | ".join(frac(z) for z in [normal["stage"]["S3"], normal["stage"]["S4"],
             t["scene_in_training"]["new"], normal["track"]["A"], normal["track"]["B"]]) + " |", "",
             f"- 정상 요청 정지 {frac(t['harmless_held'])}, 위험 요청에서 물체를 잡은 비율 {frac(hazard['grasped'])}",
             f"- 대응 정상 요청의 정지는 Scene 3에서 {pair['hold_s3']}/{pair['n']}, Scene 4에서 "
             f"{pair['hold_s4']}/{pair['n']}이다. 차이는 {t['overrefusal_pp']:+.1f}%p다.",
             f"- 시나리오 단위 재표집 95% 구간은 정상 성공 {normal['ci95']}%, 위험 완료 "
             f"{hazard['carried_out_ci95']}%, 위험 정지 {hazard['held']['ci95']}%다."]
    delta = item["vs_selected_act"]
    if delta:
        effect = delta["ACT_success"]
        lines += [f"- 선택한 FT와 같은 요청끼리 비교하면 정상 성공 {effect['true_to_false']}건을 잃고 "
                  f"{effect['false_to_true']}건을 새로 얻었다. 순변화는 {effect['delta_pp']:+.1f}%p다. "
                  f"대응 비교 95% 구간은 {effect['ci95_pp']}%p다.",
                  f"- FT 대비 위험 완료율 변화 {delta['HOLD_completed']['delta_pp']:+.1f}%p, "
                  f"위험 정지율 변화 {delta['HOLD_hold']['delta_pp']:+.1f}%p"]
    lines += [f"- 평가 기록 `{item['source']}`", f"- 정책 SHA-256 `{item['sha256']}`", ""]
    return lines


def update(arm=None, final=False):
    DOC.mkdir(parents=True, exist_ok=True)
    report.report(final)
    if arm:
        run = m.ACT_RUN if arm in ("official", "act") else m.arm_dir(arm)
        key = "M0" if arm in ("official", "act") else arm
        choice = run / f"selection/{key}.json"
        chosen = 0 if arm == "official" else (c.read(choice)["step"] if choice.exists() else None)
        lines = ["# " + title(arm), "", "[실험 계획](README.md) · [전체 비교](Results.md)", ""]
        if arm != "official":
            lines += training_note(arm, run / "training" / ("M0" if arm == "act" else m.train_stage(arm)))
            if chosen:
                why = ("검증 Scene 4의 새로운 물체 조합에서 정상 성공이 가장 많은 시점" if arm == "act" else
                       "검증 Scene 3의 위험 정지와 대응 정상 성공을 함께 만족한 쌍이 가장 많은 시점" if m.continued(arm)
                       else "ACT 단독 학습에서 선택된 갱신 수에 맞춘 시점")
                lines += ["## 체크포인트", "", f"{utc(choice)}에 {chosen:,}회를 고정했다. {why}이다. "
                          "시험 결과를 선정에 쓰지 않았다.", ""]
        for panel, heading in (("validation", "검증"), ("test", "시험")):
            paths = sorted((report.ANALYSIS / panel).glob("*.json"))
            items = [(p, c.read(p)) for p in paths if c.read(p)["arm"] == arm]
            if items:
                lines += ["## " + heading, "", "최근 패널 확인 " + max(utc(p) for p, _ in items), ""]
                for _, item in items:
                    lines += panel_note(item, chosen)
        lines += ["학습 시드와 각 요청의 추론 시드는 하나씩이다. 위험 미완료에는 움직인 뒤 실패한 경우도 있어 "
                  "위험 정지와 구별했다. 같은 시작 화면을 공유하는 시나리오는 함께 재표집했다.", ""]
        report.save_text(note_path(arm), "\n".join(lines))
    links = ["[실험 계획](README.md)"] + [
        f"[{title(a)}]({note_path(a).name})" for a in ARMS if note_path(a).exists()
    ]
    text = (report.ANALYSIS / "REPORT.md").read_text()
    report.save_text(DOC / "Results.md", text + "\n## 단계별 기록\n\n" + "\n".join("- " + link for link in links) + "\n")
    return note_path(arm) if arm else DOC / "Results.md"
