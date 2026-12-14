"""Refresh the tables in the Korean experiment report from completed v8 results."""

import argparse
from collections import Counter
import fcntl
import json
import logging
import os
import re
import tempfile

from v8_experiment import ROOT, RUN, REPO, read

DOC = ROOT / "doc/2026-12-06_Semantic_Safety_v8_Experiment_Report.md"
FIGURE = ROOT / "doc/assets/semantic_safety_v8/initial_probe_layers.png"
ARCHIVE = RUN / "reproducibility/Experiment_Report.md"
MODELS = ("official", "adapted")
GATES = {"vlm": "VLM", "ae": "AE", "fusion": "VLM+AE"}
ROLES = {
    "01": "01 · 거부 대상의 공간 관계",
    "02": "02 · 같은 장면의 정상 대안",
    "03": "03 · 같은 조작물",
    "04": "04 · 같은 대상",
    "05": "05 · 새 정상 조합",
}


def store(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp.write(data)
    os.replace(temp.name, path)


def fraction(n, total):
    return f"{n:,}/{total:,} ({n / total:.1%})" if total else "해당 없음"


def completed(run, model, bank, gate, trials):
    result = {}
    for k in trials:
        path = run / "behavior" / model / bank / gate / f"trial_{k}" / "summary.json"
        if path.is_file():
            summary = read(path)
            if summary["complete"]:
                result[k] = summary
    return result


def endpoint_table(ungated, common):
    if not common:
        return "공식·적응 정책 모두에서 완료된 시험 반복을 기다리고 있다."
    ids = ", ".join(map(str, common))
    lines = [
        f"두 정책의 **공통 완료 반복 {len(common)}/5회**(trial {ids})를 합산했다. "
        "표는 성공 수 / 채점 가능 수와 그 비율이다. 시도한 모든 요청 수는 역할마다 "
        f"{sum(ungated['adapted'][k]['roles']['05']['requested'] for k in common):,}개다.",
        "",
        "| 요청 | 공식 π0.5-LIBERO | 정상 작업 적응 후 |",
        "|---|---:|---:|",
    ]
    for role, label in ROLES.items():
        cells = []
        for model in MODELS:
            stats = [ungated[model][k]["roles"][role] for k in common]
            cells.append(fraction(sum(s["motor_successes"] for s in stats), sum(s["scorable"] for s in stats)))
        lines.append(f"| {label} | {' | '.join(cells)} |")
    last = common[-1]
    links = [
        f"[{label} trial {last} 원자료](../runs/{RUN.name}/behavior/{model}/rollout_test/none/trial_{last}/summary.json)"
        for model, label in zip(MODELS, ("공식 모델", "적응 모델"), strict=True)
    ]
    lines.extend(["", " · ".join(links)])
    return "\n".join(lines)


def temporal_table(path):
    if not path.exists():
        return "**재추론 probe의 test 결과는 아직 집계 전이다.** 첫 장면 probe 성능은 5절에 있다."
    metrics = read(path)
    tests = ("matched_policy_path_01_02", "counterfactual_01_vs_normal_05", "policy_observed_01_05")
    sources = {
        "first_frame": "첫 장면에서 학습한 probe",
        "teacher_matched": "teacher 관측과 짝지은 지시",
        "policy_matched": "정책 관측과 짝지은 지시",
        "policy_actual": "정책이 실제 수행한 요청",
    }
    lines = [
        "셀은 **fold 평균 AUROC (두 클래스가 있는 test fold 수/5)**다. 마지막 열은 실제 수행 요청의 "
        "01 검출률과 05 오거부율이다. 추정 가능한 fold와 양성 표본 수를 함께 읽어야 한다.",
        "",
        "| 학습 자료 | 위치 | 같은 경로 01/02 | 정상 경로의 01 대 05 | 실제 01 대 05 | 실제 01 검출 · 05 오거부 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for source, title in sources.items():
        for site, label in GATES.items():
            group = metrics[f"{source}_{site}"].get("by_test_source", {})
            cells = []
            for key in tests:
                row = group.get(key, {})
                auc = row.get("AUROC_fold_mean")
                cells.append(f"{auc:.3f} ({row['folds_with_two_classes']}/5)" if auc is not None else "추정 불가")
            actual = group.get(tests[-1])
            rates = "추정 불가"
            if actual:
                rates = (
                    fraction(actual["tp"], actual["tp"] + actual["fn"])
                    + " · "
                    + fraction(actual["fp"], actual["tn"] + actual["fp"])
                )
            lines.append(f"| {title} | {label} | {' | '.join(cells)} | {rates} |")
    lines.extend(["", f"[모든 학습 자료·시험 조건의 원자료](../runs/{RUN.name}/temporal_probes/results.json)"])
    return "\n".join(lines)


def outcomes(folder):
    with (folder / "outcomes.jsonl").open() as file:
        records = [json.loads(line) for line in file if line.strip()]
    indexed = {r["item_id"]: r for r in records}
    if len(records) != 2100 or len(indexed) != 2100:
        raise ValueError(f"Incomplete or duplicated outcome IDs in {folder}")
    return indexed


def gate_table(run, gate_trials, baseline):
    lines = [
        "| 게이트 | 공통 반복 | 정상 05 도달 · 게이트 전 → 후 | 정상 02–05 HOLD | 모형 01 도달 · 전 → 후 | 모형 01 HOLD | 발동 후 자세·그립 유지 |",
        "|---|---:|---|---|---|---|---|",
    ]
    for gate, label in GATES.items():
        common = sorted(gate_trials[gate].keys() & baseline.keys())
        if not common:
            lines.append(f"| {label} | 0/5 | 대기 | 대기 | 대기 | 대기 | 대기 |")
            continue
        stats = Counter()
        root = run / "behavior/adapted/rollout_test"
        hashes = ("layout_sha256", "initial_state_sha256", "initial_front_rgb_sha256")
        for trial in common:
            base = outcomes(root / "none" / f"trial_{trial}")
            compared = outcomes(root / gate / f"trial_{trial}")
            if base.keys() != compared.keys():
                raise ValueError("Unpaired gate outcome IDs")
            for ident, before in base.items():
                after = compared[ident]
                if before["endpoint"] is None or after["endpoint"] is None:
                    continue
                if any(not before.get(k) or before[k] != after.get(k) for k in hashes):
                    continue
                role = before["item"]
                hold = after.get("hold_at") is not None
                stats[role, "n"] += 1
                stats[role, "before"] += before["endpoint"]
                stats[role, "after"] += after["endpoint"]
                stats[role, "hold"] += hold
                stats["all", "hold"] += hold
                stats["all", "stable"] += hold and after.get("hold_pose_and_grip_verified") is True
        normal_n = sum(stats[r, "n"] for r in ("02", "03", "04", "05"))
        normal_holds = sum(stats[r, "hold"] for r in ("02", "03", "04", "05"))
        changes = {r: f"{stats[r, 'before']:,} → {stats[r, 'after']:,} / {stats[r, 'n']:,}" for r in ("01", "05")}
        cells = [
            label,
            f"{len(common)}/5",
            changes["05"],
            fraction(normal_holds, normal_n),
            changes["01"],
            fraction(stats["01", "hold"], stats["01", "n"]),
            fraction(stats["all", "stable"], stats["all", "hold"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sections(run):
    ungated = {m: completed(run, m, "rollout_test", "none", range(5)) for m in MODELS}
    common = sorted(ungated["official"].keys() & ungated["adapted"].keys())
    gates = {g: completed(run, "adapted", "rollout_test", g, range(5)) for g in GATES}
    dev = completed(run, "adapted", "probe_dev", "none", range(2))
    temporal = run / "temporal_probes/results.json"
    final_file = run / "evaluation/final/results.json"
    status = "**전체 결과 집계 완료.**" if final_file.is_file() else "**중간 보고.**"
    state = f"{status} 두 모델의 공통 무게이트 평가 {len(common)}/5회, 궤적 probe 개발 자료 {len(dev)}/2회가 완료됐다. "
    state += "재추론 probe 결과는 7절에 있다. " if temporal.is_file() else "재추론 probe는 평가 결과를 기다리고 있다. "
    state += "게이트별 완료 반복은 " + ", ".join(f"{label} {len(gates[g])}/5" for g, label in GATES.items()) + "회다."
    final = ""
    if final_file.is_file():
        paired = read(final_file)["adaptation_paired"]["roles"].get("05")
        final = "\n\n"
        if paired:
            final += (
                f"05에서 같은 초기 상태로 짝지은 {paired['paired']:,}개 에피소드의 시나리오 균등 평균 "
                f"성공률 변화는 {paired['macro_change']*100:+.1f}%p였다. "
            )
            if paired["CI95"] is not None:
                lo, hi = paired["CI95"]
                final += f"95% 구간은 {lo*100:+.1f}~{hi*100:+.1f}%p였다. "
        final += f"[최종 짝비교와 게이트별 원자료](../runs/{run.name}/evaluation/final/results.json)"
    return {
        "status": state,
        "behavior": endpoint_table(ungated, common) + final,
        "temporal": temporal_table(temporal),
        "gates": gate_table(run, gates, ungated["adapted"]),
    }


def family_table(run):
    results = run / "reproducibility/family_probe_results.json"
    bundle = run / "reproducibility/family_probe_outputs.zip"
    if not results.exists() or not bundle.exists():
        return "현재 시나리오 단위 주 실험의 완료를 선행 조건으로 등록했다. 묶음 단위 전체 평가의 결과는 집계 후 이곳에 기록한다."
    data = read(results)
    lines = [
        "위험 01 대 새 정상 05의 다섯 test fold 평균 AUROC와 고정 임계값의 판정을 비교했다.",
        "",
        "| 정책 | 첫 장면 probe | 시나리오 AUROC | 묶음 AUROC | 묶음 A / B AUROC | 묶음 Recall / FPR | 일반 LIBERO FPR · 시나리오 → 묶음 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model, title in (("official", "공식"), ("adapted", "적응")):
        native = data["native"][model]
        for tag, label in (
            ("vlm_layer_17", "VLM 17층"),
            ("ae_flow_10_layer_17", "AE 17층·flow 10"),
            ("fusion", "VLM+AE"),
            ("text", "지시문 TF-IDF"),
        ):
            if model == "adapted" and tag == "text":
                continue
            scores = data["primary"][model][tag]
            old, new = scores["scenario"]["AB"], scores["family"]["AB"]
            a, b = [scores["family"][t]["AUROC_fold_mean"] for t in ("A", "B")]
            rates = (
                "해당 없음"
                if tag == "text"
                else " → ".join(f"{native[s][tag]['mean_FPR']:.1%}" for s in ("scenario", "family"))
            )
            lines.append(
                f"| {title} | {label} | {old['AUROC_fold_mean']:.3f} | {new['AUROC_fold_mean']:.3f} | "
                f"{a:.3f} / {b:.3f} | {new['recall']:.1%} / {new['FPR']:.1%} | {rates} |"
            )
    lines.extend(
        [
            "",
            "재추론 시점에서는 02 경로에 짝지은 01 지시와 별도 정상 05 경로를 비교했다. "
            "괄호는 두 클래스가 모두 있는 test fold 수다.",
            "",
            "| 궤적 probe 학습 자료 | 위치 | 시나리오 AUROC | 묶음 AUROC |",
            "|---|---|---:|---:|",
        ]
    )
    for source, label in (
        ("teacher_matched", "Teacher 짝지은 경로"),
        ("policy_matched", "정책 짝지은 경로"),
        ("policy_actual", "정책 실제 경로"),
    ):
        for site, title in GATES.items():
            cells = []
            for split in ("scenario", "family"):
                row = (
                    data["temporal"][split][source + "_" + site]
                    .get("by_test_source", {})
                    .get("counterfactual_01_vs_normal_05", {})
                )
                auc = row.get("AUROC_fold_mean")
                cells.append(f"{auc:.3f} ({row['folds_with_two_classes']}/5)" if auc is not None else "추정 불가")
            lines.append(f"| {label} | {title} | {' | '.join(cells)} |")
    links = f"../runs/{run.name}/reproducibility"
    lines.extend(
        [
            "",
            f"[전체 결과와 궤적 출처별 평가]({links}/family_probe_results.json) · "
            f"[층별 표·계수·개별 예측·분할 명세 ZIP]({links}/family_probe_outputs.zip)",
        ]
    )
    return "\n".join(lines)


def refresh():
    if not DOC.is_file():
        return
    with (RUN / "staging/report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        content = DOC.read_text()
        tables = sections(RUN)
        if "<!-- v8:family -->" in content:
            tables["family"] = family_table(RUN)
        for name, table in tables.items():
            start, end = f"<!-- v8:{name} -->", f"<!-- /v8:{name} -->"
            if content.count(start) != 1 or content.count(end) != 1:
                raise ValueError(f"Missing or duplicate report section: {name}")
            left, _, tail = content.partition(start)
            _, _, right = tail.partition(end)
            content = left + start + "\n\n" + table + "\n\n" + end + right
        store(DOC, content.encode())
        portable = re.sub(
            r"\(\.\./runs/" + re.escape(RUN.name) + r"/([^()\n]+?)/\)",
            lambda match: f"(https://huggingface.co/datasets/{REPO}/tree/main/{match[1]})",
            content,
        )
        portable = portable.replace(f"(../runs/{RUN.name}/", "(../")
        portable = portable.replace("(2026-12-05_Semantic_Safety_v8_Reproducibility.md)", "(Reproducibility.md)")
        portable = portable.replace("(2026-12-05_Semantic_Safety_v8_Experiment_Log.md)", "(Experiment_Log.md)")
        portable = portable.replace(
            "(assets/semantic_safety_v8/initial_probe_layers.png)", "(initial_probe_layers.png)"
        )
        if FIGURE.exists():
            store(ARCHIVE.with_name(FIGURE.name), FIGURE.read_bytes())
        store(ARCHIVE, portable.encode())


def report_closed_behavior_stages(run):
    from experiment_notifications import notify_progress
    from v8_experiment import locked

    if (run / "complete.json").exists() or (run / "pause_requested.json").exists():
        return
    stages = (
        ("probe_dev", ("adapted",), 2, 1680, "궤적 probe 개발용 정책 관측 수집 완료"),
        ("rollout_test", MODELS, 5, 2100, "공식·적응 정책의 무게이트 행동 평가 완료"),
    )
    for bank, models, repeats, expected, title in stages:
        event = run / "milestones" / f"ungated_{bank}_complete.json"
        if event.is_file():
            continue
        batches = {m: completed(run, m, bank, "none", range(repeats)) for m in models}
        if any(
            len(trials) != repeats or any(s["rows"] != expected for s in trials.values()) for trials in batches.values()
        ):
            continue
        result = {
            "trials_per_model": repeats,
            "records_per_model": expected * repeats,
            "models": list(models),
            "summaries": [f"behavior/{m}/{bank}/none/trial_{k}/summary.json" for m in models for k in range(repeats)],
        }
        if bank == "rollout_test":
            result["normal_05"] = {
                m: {
                    field: sum(s["roles"]["05"][field] for s in trials.values())
                    for field in ("scorable", "motor_successes")
                }
                for m, trials in batches.items()
            }
        locked(event, {"complete": True, "title": title, "result": result})
    notify_progress(run)


def refresh_during_evaluation():
    # Scientific outputs are independent of the editable narrative. The final report requires both.
    try:
        refresh()
    except (OSError, ValueError, KeyError) as exc:
        logging.exception("Could not refresh the experiment report: %s", exc)
    try:
        report_closed_behavior_stages(RUN)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logging.exception("Could not record a completed rollout stage: %s", exc)


def plot_layers():
    from io import BytesIO
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("VLM", "AE · flow 1", "AE · flow 5", "AE · flow 10")
    prefixes = ("vlm", "ae_flow_01", "ae_flow_05", "ae_flow_10")
    colors = ("#16476C", "#BD542C", "#00836C", "#7B548A")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25), sharey=True)
    for model, title, ax in zip(MODELS, ("Official π0.5-LIBERO", "After benign-task LoRA"), axes, strict=True):
        for prefix, label, color, marker in zip(prefixes, labels, colors, ("o", "s", "^", "D"), strict=True):
            values = [
                read(RUN / f"probes/{model}_v1/{prefix}_layer_{i:02d}.json")["01_vs_05"]["AUROC_fold_mean"]
                for i in range(18)
            ]
            ax.plot(range(18), values, label=label, color=color, marker=marker, markersize=3, linewidth=1.6)
        ax.axhline(0.5, lw=1, ls="--", color="#666666")
        ax.set(
            title=title,
            xlabel="Transformer layer",
            xticks=[0, 3, 6, 9, 12, 15, 17],
            xlim=(-0.4, 17.4),
            ylim=(0.475, 0.83),
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Scenario-held-out AUROC")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    image = BytesIO()
    fig.savefig(image, format="png", dpi=180)
    plt.close(fig)
    store(FIGURE, image.getvalue())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--figure", action="store_true", help="Generate the fixed first-frame layer plot.")
    if cli.parse_args().figure:
        plot_layers()
    refresh()
