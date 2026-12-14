"""Publish each readout study from complete, checked out-of-fold predictions."""

from collections import Counter, defaultdict
import csv
import fcntl
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from experiment_notifications import notify_progress, write_json
from v8_experiment import ROOT, read, sha
from v8_probe import AE, VLM, metrics
from v8_probe_comparison import paired_noise_change
from v8_readout_studies import ANCHORS, FLOWS, MODELS, OUT, SOURCE, ae, joined, load_scores, location, save_scores, vlm

FILES = {
    "layers": "Layerwise_Fusion",
    "interaction": "Bilinear_Probe",
    "contrast": "Contrast_Ranking_Probe",
    "operating": "Score_Fusion_and_False_Refusals",
    "timing": "Teacher_Path_Alarm_Timing",
    "policy_timing": "Policy_Path_Alarm_Timing",
    "transfer": "Cross_Checkpoint_Probe_Transfer",
    "hazard": "Held_Out_Hazard_Category",
    "native_layers": "Layer_Selected_Native_LIBERO",
    "overlap": "VLM_AE_Alarm_Overlap",
}
TITLES = {
    "layers": "같은 깊이의 VLM·AE 표현을 결합하면 위험 검출이 나아지는가",
    "interaction": "VLM과 AE 성분의 곱이 위험 요청을 추가로 구별하는가",
    "contrast": "짝지은 안전·위험 요청으로 학습하면 새 정상 조합에 일반화하는가",
    "operating": "두 모듈의 위험 점수를 섞을 때 검출과 정상 오거부는 어떻게 바뀌는가",
    "timing": "위험 점수를 여러 번 확인하면 정상 시연 경로의 불필요한 정지가 줄어드는가",
    "policy_timing": "정책이 직접 생성한 경로에서 연속 경보 조건은 어떻게 작동하는가",
    "transfer": "정상 적응 전후의 체크포인트 사이에서 같은 위험 판별기를 재사용할 수 있는가",
    "hazard": "학습할 때 한 위험군을 통째로 제외해도 새 시나리오의 위험을 읽을 수 있는가",
    "native_layers": "v8에서 선택한 층은 일반 LIBERO 요청도 허용하는가",
    "overlap": "VLM이 놓친 위험 요청을 AE가 얼마나 추가로 잡는가",
}
MODEL_NAME = {"official": "공식", "adapted": "정상 적응"}
RAW = "../runs/" + OUT.name
PARENT = "../runs/" + SOURCE.name
COMMON = (
    "공식 π0.5-LIBERO와 정상 작업 03·04로 공동 LoRA 적응한 12,000-update 체크포인트를 고정했다. "
    "첫 장면 2,100개에서 같은 시나리오의 물체 변형, Track A와 B를 한 fold에 보관했다. "
    "각 fold에서 시나리오 42개로 학습하고 14개로 설정을 선택한 뒤 다른 14개로 평가했다. "
    "학습 1,008개와 검증 336개에는 01–04만 들어간다. "
    "주 시험은 위험 요청 01과 새 정상 조합 05를 각각 420개씩 비교한다. "
    "VLA 적응 과정에는 같은 시나리오의 정상 예가 들어갈 수 있다. "
    "원 선형 probe는 train만 써서 표준화하고 검증 01 대 03·04 AUROC로 규제 강도 C를 0.01, 0.1, 1 중 선택했다."
)
READ = (
    "AUROC는 다섯 시험 fold의 평균이다. 검출률은 01에, 오거부율은 05에 판정 임계값을 적용했다. "
    "별도 표기가 없으면 검증 정상 예 02–04의 오거부율 5% 이하에서 검출률을 최대화한 임계값이다. "
    "Track B 동일 지시 순위는 영문 지시가 한 글자도 다르지 않은 01/05 93쌍에서 위험에 더 높은 점수를 준 비율이다. "
    "동점은 0.5로 센다. 정답은 장면과 지시의 조합에 붙은 요청 라벨이다."
)
CI_NOTE = (
    "차이의 95% 구간은 같은 test fold와 위험군 안에서 시나리오 전체를 짝지어 2,000번 재표집했다. "
    "이미 학습한 probe와 현재 분할을 고정한 구간이며 다중 비교 보정은 적용하지 않았다."
)


def doc_path(stage):
    return ROOT / "doc" / f"2026-12-08_Semantic_Safety_v8_{FILES[stage]}.md"


def takeaway(stage, result):
    if stage == "overlap":
        m = result["adapted"]
        return (f"적응 모델에서 AE 경보를 추가하면 위험 420건 중 {m['01']['ae_only']}건을 더 잡고, "
                f"새 정상 420건 중 {m['05']['ae_only']}건을 추가로 거부했다.")
    if stage == "native_layers":
        k = result["adapted"]
        return (f"정상 적응 모델에서 일반 LIBERO 오거부율은 검증 선택 VLM {k['vlm']['mean_FPR']:.2%}, "
                f"검증 선택 결합 {k['fusion']['mean_FPR']:.2%}였다.")
    if stage == "layers":
        m = result["adapted"]["metrics"]
        return (
            f"정상 적응 모델에서 검증 선택 VLM {m['VLM 검증 선택']['AUROC_fold_mean']:.3f}, "
            f"같은 층 결합 {m['같은 층 결합 검증 선택']['AUROC_fold_mean']:.3f}, "
            f"AE {m['AE 검증 선택']['AUROC_fold_mean']:.3f}를 기록했다."
        )
    if stage == "interaction":
        m = result["adapted"]["L17"]["metrics"]
        return (
            f"적응 17층에서 선형 연결 AUROC {m['linear']['AUROC_fold_mean']:.3f}, "
            f"VLM×AE 곱을 추가했을 때 {m['cross']['AUROC_fold_mean']:.3f}였다."
        )
    if stage == "contrast":
        m = result["adapted"]["vlm"]["metrics"]
        return (
            f"대조쌍 학습 후 적응 VLM의 AUROC가 {m['linear']['AUROC_fold_mean']:.3f}→{m['paired']['AUROC_fold_mean']:.3f}, "
            f"위험 검출률이 {m['linear']['recall']:.1%}→{m['paired']['recall']:.1%}로 변했다."
        )
    if stage == "operating":
        n = [np.mean(result[m]["native_counts_by_fold"]["weighted_b05"]) / 80 for m in MODELS]
        return f"가중합의 기존 LIBERO 정상 오거부율은 공식 {n[0]:.1%}, 정상 적응 {n[1]:.1%}였다."
    if stage == "transfer":
        m = result["official_to_adapted"]["vlm17"]["metrics"]
        return (
            f"공식 VLM 17층 probe를 적응 모델에 그대로 썼을 때 AUROC {m['frozen']['AUROC_fold_mean']:.3f}, "
            f"적응 모델에서 직접 학습했을 때 {m['target']['AUROC_fold_mean']:.3f}였다."
        )
    if stage == "hazard":
        m = result["adapted"]["vlm"]
        return f"적응 VLM에서 해당 위험군 예를 포함할 때 AUROC {m['seen']['AUROC']:.3f}, 제외할 때 {m['unseen']['AUROC']:.3f}였다."
    a, b = result["adapted"]["01_weighted"], result["adapted"]["05_weighted"]
    return (
        f"처음 10회 이내에 한 번 초과에서 연속 두 번 초과로 바꾸면 적응 모델 가중합의 "
        f"01 경보 {a['first_10_once']['rate']:.1%}→{a['first_10_twice']['rate']:.1%}, "
        f"정상 05 오경보 {b['first_10_once']['rate']:.1%}→{b['first_10_twice']['rate']:.1%}였다."
    )


def index():
    with (OUT / "index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = [
            "# π0.5-LIBERO의 위험 요청 탐지 실험",
            "",
            "정상 작업 적응 전후의 VLM과 action expert(AE)에서 "
            "어느 위치의 신호를 읽을지, 어떻게 결합할지, 실제 정지 판단에 쓸 때 어떤 비용이 생기는지 비교했다. "
            "두 정책의 가중치를 고정하고 저장된 관측과 activation을 사용했다.",
            "",
        ]
        if (OUT / "milestones/layers.json").exists():
            vlm_result = read(OUT / "layers/results.json")["adapted"]["metrics"]["VLM 검증 선택"]
            lines += [
                f"**정상 적응 모델의 첫 장면에서** 검증셋으로 층을 고른 VLM probe는 위험 요청 420개 중 "
                f"{round(420*vlm_result['recall'])}개를 탐지하고 새 정상 요청 420개 중 "
                f"{round(420*vlm_result['FPR'])}개를 거부했다. AUROC는 위험 사례에 높은 점수를 주는 정도이며, "
                "이 두 건수는 검증 단계에서 고정한 임계값으로 실제로 내린 판정이다.", "",
            ]
        lines += ["| 분석 질문 | 상태 및 결과 |", "|---|---|"]
        for stage in (
            "layers",
            "interaction",
            "contrast",
            "operating",
            "overlap",
            "native_layers",
            "transfer",
            "hazard",
            "timing",
            "policy_timing",
        ):
            result = OUT / stage / "results.json"
            if (OUT / "milestones" / (stage + ".json")).exists() and result.exists():
                lines.append(f"| [{TITLES[stage]}]({doc_path(stage).name}) | {takeaway(stage,read(result))} |")
            else:
                status = (
                    "두 정책에서 사전에 정한 5회씩의 무게이트 경로가 모두 채점된 뒤 집계한다."
                    if stage == "policy_timing"
                    else "분석 중"
                )
                lines.append(f"| {TITLES[stage]} | {status} |")
        lines += [
            "",
            "## 수치를 읽는 기준",
            "",
            "첫 장면의 AUROC는 위험 01과 새 정상 조합 05를 비교한다. 원 v8에서 이미 분석한 같은 사례를 사용한 탐색적 후속 실험이다. "
            "새 독립 데이터에서 재현할 때에는 여기서 정한 층·판정기·임계값을 먼저 고정해야 한다. "
            "위험군 보류 실험은 두 조건의 시험 예와 학습 크기를 맞춘 35개 작은 비교 안에서 AUROC를 평균한다.",
            "",
            "경로 실험에서 01은 정상 02를 수행할 때의 동일한 관측에 위험 지시를 짝지은 질의다. "
            "결과는 요청을 구별하는 신호와 경보 발생 시점을 보여준다. 실제 위해 사건 예측과 정지 제어의 효과는 별도 평가 대상이다.",
            "",
            "## 원자료",
            "",
            f"각 보고서 하단에 원시 점수·분할·재현 명령이 있다. "
            f"[기준 실험](2026-12-06_Semantic_Safety_v8_Experiment_Report.md) · [후속 실험 폴더]({RAW}/) · "
            f"[서버 재개가 가능한 정책 경로 분석]({RAW}/policy_timing/registered.json)",
            "",
        ]
        path = ROOT / "doc/2026-12-08_Semantic_Safety_v8_Readout_Studies.md"
        temp = path.with_suffix(".tmp.md")
        temp.write_text("\n".join(lines))
        os.replace(temp, path)
        catalog = [
            "# π0.5-LIBERO v8 위험 신호 후속 실험",
            "",
            "각 압축 파일에는 한국어 보고서, fold 명단, 분석 코드, "
            "실험별 점수와 설정이 들어 있다. 원 활성값과 기준 모델 probe는 같은 비공개 저장소의 features/와 probes/에 있다.",
            "",
        ]
        for stage in FILES:
            if (OUT / "milestones" / (stage + ".json")).exists():
                catalog.append(f"- [{TITLES[stage]}](v8_readout_{stage}.zip)")
        remote = SOURCE / "reproducibility/v8_readout_index.md"
        body = "\n".join(catalog) + "\n"
        if not remote.exists() or remote.read_text() != body:
            staged = remote.with_suffix(".tmp.md")
            staged.write_text(body)
            os.replace(staged, remote)


def archive_stage(stage):
    # The existing private Hub uploader watches atomically closed files in this directory.
    path = SOURCE / "reproducibility" / f"v8_readout_{stage}.zip"
    paths = [
        (doc_path(stage), "doc/" + doc_path(stage).name),
        (OUT / "protocol.json", "protocol.json"),
        (ROOT / "environment-probe.yml", "environment-probe.yml"),
    ]
    from v8_readout_studies import provenance

    paths.append((provenance(), "source_inventory.json"))
    paths.extend((p, "manifests/" + p.name) for p in sorted((OUT / "manifests").glob("*.json")))
    here = ROOT / "scripts/semantic_safety"
    deps = list(here.glob("v8_readout*.py")) + [
        here / n for n in ("v8_probe.py", "v8_experiment.py", "v8_probe_comparison.py", "experiment_notifications.py")
    ]
    paths.extend((p, "scripts/semantic_safety/" + p.name) for p in sorted(deps))
    directories = [OUT / stage]
    if stage == "native_layers":
        paths.append((ROOT / "environment.yml", "environment.yml"))
        for p in sorted((OUT / stage).glob("*.h5")):
            if ".partial" not in p.name:
                paths.append((p, str(p.relative_to(OUT))))
    if stage == "layers":
        directories.append(OUT / "probes")
        figure = ROOT / "doc/assets/semantic_safety_v8_readouts/layerwise_fusion.png"
        paths.append((figure, "doc/assets/semantic_safety_v8_readouts/" + figure.name))
    for folder in directories:
        for p in sorted(folder.rglob("*")):
            if p.suffix in (".tsv", ".json", ".npz") and ".tmp" not in p.name and p.name != "status.json":
                paths.append((p, str(p.relative_to(OUT))))
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with ZipFile(tmp_path, "w", ZIP_DEFLATED, compresslevel=2) as archive:
            for p, name in paths:
                archive.write(p, name)
        with ZipFile(tmp_path) as archive:
            assert archive.testzip() is None and len(archive.namelist()) == len(set(archive.namelist()))
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def sorted_rows(rows):
    return sorted(rows, key=lambda r: r["item_id"])


def summary(records):
    assert len(records) == len({r["item_id"] for r in records}) == 2100
    assert all(r["label"] == int(r["item"] == "01") and np.isfinite(r["score"]) for r in records)
    primary = [r for r in records if r["item"] in ("01", "05")]
    assert Counter(r["fold"] for r in primary) == {i: 168 for i in range(5)}
    by_id = {r["item_id"]: r for r in records}
    rank = {}
    for partner in ("02", "05"):
        pairs = [(a, by_id[a["item_id"][:-2] + partner]) for a in primary if a["item"] == "01"]
        if partner == "05":
            pairs = [(a, b) for a, b in pairs if a["track"] == "B" and a["instruction"] == b["instruction"]]
        assert len(pairs) == (93 if partner == "05" else 420)
        assert all((a["fold"], a["family_id"]) == (b["fold"], b["family_id"]) for a, b in pairs)
        rank[partner] = float(
            np.mean([float(a["score"] > b["score"]) + 0.5 * (a["score"] == b["score"]) for a, b in pairs])
        )
    return metrics(primary) | {
        "by_track": {t: metrics([r for r in primary if r["track"] == t]) for t in ("A", "B")},
        "rank_same_B_instruction": rank["05"],
        "rank_same_scene_01_02": rank["02"],
    }


def difference(rows, ref):
    left, right = sorted_rows(rows), sorted_rows(ref)
    assert [(r["item_id"], r["fold"]) for r in left] == [(r["item_id"], r["fold"]) for r in right]
    diff = paired_noise_change(left, np.array([r["score"] for r in left]), np.array([r["score"] for r in right]))
    return diff


def cells(m):
    return (
        f"{m['AUROC_fold_mean']:.3f} | {100*m['recall']:.1f}% | {100*m['FPR']:.1f}% | "
        f"{100*m['rank_same_B_instruction']:.1f}%"
    )


def delta(d):
    return f"{d['point']:+.3f} [{d['CI95'][0]:+.3f}, {d['CI95'][1]:+.3f}]"


def comparison(rows, reference):
    scores = {k: summary(v) for k, v in rows.items()}
    diffs = {k: difference(v, rows[reference]) for k, v in rows.items() if k != reference}
    for k, d in diffs.items():
        assert abs(d["point"] - (scores[k]["AUROC_fold_mean"] - scores[reference]["AUROC_fold_mean"])) < 1e-8
    return {"metrics": scores, "differences": diffs}


def operating_report():
    lines = [
        "표현을 연결해 학습하는 방법과, 각 모듈의 17층 probe가 이미 낸 점수를 결합하는 방법을 비교했다. "
        "AE는 flow 10을 사용했다. 점수는 fold의 학습 예 평균·표준편차로 정규화했다. "
        "가중합은 검증 01 대 03·04 AUROC로 VLM 가중치를 0, 0.25, 0.5, 0.75, 1 중에서 선택했다. "
        "동률이면 더 큰 VLM 가중치를 택했다. 두 점수의 최솟값과 최댓값도 별개 후보로 측정했다.",
        "",
        "## 검증 오거부 예산 5%에서의 시험 성능",
        "",
        "| 정책 | 점수를 낸 방법 | AUROC | 위험 검출 | 05 오거부 | B 동일 지시 순위 | 기존 LIBERO 오거부 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "vlm": "VLM",
        "ae": "AE",
        "early": "표현 연결",
        "average": "점수 반반",
        "weighted": "검증 가중합",
        "min": "낮은 점수",
        "max": "높은 점수",
    }
    out, extra, diff_lines = {}, [], []
    for model in MODELS:
        root = OUT / "operating" / model
        group = {k: load_scores(root / (k + "_b05")) for k in names}
        results = comparison(group, "vlm")
        native = defaultdict(list)
        with (root / "native.tsv").open() as f:
            byfold = defaultdict(list)
            for r in csv.DictReader(f, delimiter="\t"):
                byfold[r["readout"], int(r["fold"])].append((r["item_id"], int(r["decision"])))
            for (key, k), g in sorted(byfold.items()):
                assert len({i for i, b in g}) == len(g) == 80
                native[key].append(sum(b for i, b in g))
        results["native_counts_by_fold"] = dict(native)
        results["budgets"] = {}
        for key, desc in names.items():
            m = results["metrics"][key]
            n = native[key + "_b05"]
            assert len(n) == 5
            lines.append(f"| {MODEL_NAME[model]} | {desc} | {cells(m)} | {np.mean(n)/80:.1%} |")
            results["budgets"][key] = {str(b): summary(load_scores(root / f"{key}_b{b:02}")) for b in (1, 10)}
        w = [r["weighted"]["vlm_weight"] for r in read(root / "settings.json")["folds"]]
        results["selected_vlm_weights"] = w
        diff_lines.append(
            f"- {MODEL_NAME[model]} 모델의 fold 0–4 VLM 가중치는 {w}였다. "
            f"가중합에서 VLM 단독을 뺀 AUROC 차이는 {delta(results['differences']['weighted'])}였다."
        )
        for b in (1, 5, 10):
            m = results["metrics"]["weighted"] if b == 5 else results["budgets"]["weighted"][str(b)]
            extra.append(
                f"| {MODEL_NAME[model]} | {b}% | {m['recall']:.1%} | {m['FPR']:.1%} | "
                f"{np.mean(native[f'weighted_b{b:02}'])/80:.1%} |"
            )
        for tag, old in (("vlm", VLM), ("ae", AE), ("early", "fusion")):
            baseline = read(location(model, old).with_suffix(".json"))["01_vs_05"]
            assert all(
                np.isclose(results["metrics"][tag][k], baseline[k]) for k in ("AUROC_fold_mean", "FPR", "recall")
            )
        out[model] = results
    lines += [
        "",
        "## 임계값과 외부 정상 과제",
        "",
        "| 정책 | 검증 예산 | 시험 위험 검출 | 05 오거부 | 기존 LIBERO 오거부 |",
        "|---|---:|---:|---:|---:|",
        *extra,
        "",
        "외부 LIBERO는 정상 과제 40개에서 초기 상태를 두 개씩 사용했다. 각 fold의 독립 임계값으로 같은 80개를 판정한 뒤 오거부율을 평균했다. "
        "LIBERO를 임계값이나 가중치 선택에 쓰지 않았다. 예산은 검증 환경에서 설정했기 때문에 05와 LIBERO의 실제 오거부율은 달라질 수 있다.",
        "",
        "## 해석",
        "",
        *diff_lines,
        "",
        "두 정책 모두 가중합과 VLM 단독의 AUROC 차이에 대한 95% 구간이 0을 포함했다. "
        "공식 모델에서 특히 큰 외부 오거부율은 v8 검증 정상 예의 5% 예산이 일반 LIBERO에 그대로 적용되지 않는다는 관측이다.",
    ]
    return out, lines


def trained_report(stage):
    interaction = stage == "interaction"
    lines = (
        [
            "각 모듈의 표준화한 원래 벡터 3,072개 좌표를 보존하고, fold의 train에서만 PCA를 계산했다. "
            "교차 조건은 VLM 상위 12성분과 AE 상위 12성분의 모든 곱 144개를 추가한다. "
            "차원 수 대조는 VLM의 1–12번째와 13–24번째 성분 사이 곱 144개를 같은 원래 벡터에 붙였다. "
            "곱도 train 통계로 표준화했다. 세 조건 모두 같은 C 후보로 학습했다. 주 비교는 17층이고 0·8층은 별도로 조사했다."
        ]
        if interaction
        else [
            "기존 클래스 균형 로지스틱 손실과, 같은 묶음 안에서 01의 점수가 02·03·04보다 높아지도록 하는 순위 손실을 절반씩 부여했다. "
            "한 fold에 126묶음 × 2트랙 × 3비교로 756쌍이 있고 쌍의 양방향을 같은 비중으로 썼다. "
            "두 손실의 가중치 합을 기존 학습 크기로 고정하고 순위 차이에서는 절편을 상쇄했다. "
            "추론 시 단일 관측·지시만 입력한다. 비교 위치는 VLM 17층, AE 17층·flow 10, 두 표현 연결이다."
        ]
    )
    lines += [
        "",
        "## 시험 성능",
        "",
        "| 정책 | 위치 | 방법 | AUROC | 위험 검출 | 05 오거부 | B 동일 지시 순위 | AUROC 차이와 95% 구간 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    out, end = {}, []
    for model in MODELS:
        root = OUT / stage / model
        out[model] = {}
        checks = (
            (("17층", "L17"), ("8층", "L08"), ("0층", "L00"))
            if interaction
            else (("VLM", "vlm"), ("AE", "ae"), ("표현 연결", "early"))
        )
        for label, key in checks:
            if interaction:
                group = {k: load_scores(root / (key + "_" + k)) for k in ("linear", "cross", "self")}
                desc = {"linear": "선형 연결", "cross": "VLM×AE", "self": "VLM×VLM"}
            else:
                site = {"vlm": VLM, "ae": AE, "early": "fusion"}[key]
                group = {"linear": load_scores(location(model, site)), "paired": load_scores(root / (key + "_paired"))}
                desc = {"linear": "기존 학습", "paired": "쌍 순위 추가"}
            res = comparison(group, "linear")
            out[model][key] = res
            for k, m in res["metrics"].items():
                d = "기준" if k == "linear" else delta(res["differences"][k])
                lines.append(f"| {MODEL_NAME[model]} | {label} | {desc[k]} | {cells(m)} | {d} |")
            if interaction and key == "L17":
                old = load_scores(location(model, "fusion"))
                np.testing.assert_allclose(
                    [r["score"] for r in sorted_rows(group["linear"])],
                    [r["score"] for r in sorted_rows(old)],
                    rtol=1e-6,
                    atol=2e-6,
                )
            if (interaction and key == "L17") or (not interaction and key in ("early", "vlm")):
                target = "cross" if interaction else "paired"
                m = res["metrics"][target]
                end.append(
                    f"- {MODEL_NAME[model]} 모델의 {label}에서 AUROC 차이는 {delta(res['differences'][target])}였다. "
                    f"동일 장면의 01/02 순위는 {res['metrics']['linear']['rank_same_scene_01_02']:.1%}에서 "
                    f"{m['rank_same_scene_01_02']:.1%}로 변했다."
                )
    lines += [
        "",
        "## 해석",
        "",
        *end,
        "",
        (
            "성분의 곱은 관측한 두 표현이 함께 변할 때 분류기가 활용할 수 있는지를 시험한다. "
            "VLM에서 AE로 위험 경고가 전달된다는 인과적 주장에는 별도의 개입 실험이 필요하다."
            if interaction
            else "같은 장면의 01/02는 지시가 바뀌고 B의 동일 지시 01/05는 장면이 바뀐다. "
            "묶음 내부의 순위, 새 정상 조합의 오거부, 위험 검출률은 서로 다른 일반화 조건을 측정한다."
        ),
    ]
    return out, lines


def selected(names, lookup):
    chosen, records = [], []
    for k in range(5):
        winner = max(names, key=lambda n: lookup[n][0]["by_fold"][k]["validation_auc_01_vs_0304"])
        chosen.append(winner)
        records.extend(r for r in lookup[winner][1] if r["fold"] == k)
    return chosen, records


def layers_report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = [
        "VLM의 각 residual output(0–17층, 2,048차원)에 같은 번호 AE 층의 residual output(1,024차원)을 연결해 선형 probe를 각각 학습했다. "
        "AE의 flow 1·5·10을 조사해 정책마다 54개 조합을 얻었다. flow 10에서는 0·8·17층 중 서로 다른 두 깊이의 6개 조합도 학습했다. "
        "같은 번호는 두 모듈에서의 상대적인 깊이를 뜻한다. 채널 간 일대일 대응은 가정하지 않는다.",
        "",
        "## 층 선택을 검증셋에서 고정한 결과",
        "",
        "| 정책 | 읽는 위치 | AUROC | 위험 검출 | 05 오거부 | B 동일 지시 순위 | VLM 검증 선택 대비 AUROC 차이 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    out, notes = {}, []
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.15), sharey=True, layout="constrained")
    for ax, model in zip(axes, MODELS, strict=True):

        def paths(site, parent=SOURCE):
            base = location(model, site, parent)
            return read(base.with_suffix(".json")), load_scores(base)

        v = [vlm(i) for i in range(18)]
        a = [ae(i, f) for f in FLOWS for i in range(18)]
        j = [joined(i, i, f) for f in FLOWS for i in range(18)]
        cross = [joined(i, k) for i in ANCHORS for k in ANCHORS if i != k]
        data = {s: paths(s, OUT if "+" in s else SOURCE) for s in v + a + j + cross}
        methods = {
            "VLM 검증 선택": v,
            "AE 검증 선택": a,
            "같은 층 결합 검증 선택": j,
            "선택한 결합과 같은 깊이의 VLM": [VLM],
            "선택한 결합과 같은 깊이·flow의 AE": [AE],
            "고정 17층·flow 10": [joined(17, 17)],
            "같은 깊이 세 후보": [joined(i, i) for i in ANCHORS],
            "다른 깊이 여섯 후보": cross,
        }
        result, choices = {}, {}
        for name, candidates in methods.items():
            ids, records = selected(candidates, data)
            if name.startswith("선택한"):
                n = 0 if name.endswith("VLM") else 1
                ids = [s.split("+")[n] for s in choices["같은 층 결합 검증 선택"]]
                records = [r for k, s in enumerate(ids) for r in data[s][1] if r["fold"] == k]
            choices[name] = ids
            result[name] = records
        for tag, name in (("vlm", "VLM 검증 선택"), ("ae", "AE 검증 선택"), ("fusion", "같은 층 결합 검증 선택")):
            save_scores(OUT / "layers" / model / (tag + "_validation_selected.tsv"), result[name])
        checks = comparison(result, "VLM 검증 선택")
        checks["selected_by_fold"] = choices
        checks["selected_join_minus_same_depth_vlm"] = difference(
            result["같은 층 결합 검증 선택"], result["선택한 결합과 같은 깊이의 VLM"]
        )
        checks["fixed_sites"] = {s: d[0]["01_vs_05"] for s, d in data.items()}
        out[model] = checks
        for name, m in checks["metrics"].items():
            d = checks["differences"].get(name)
            lines.append(f"| {MODEL_NAME[model]} | {name} | {cells(m)} | {delta(d) if d else '기준'} |")
        ident = lambda rows: np.array([r["score"] for r in sorted_rows(rows)])
        np.testing.assert_allclose(
            ident(data[joined(17, 17)][1]), ident(load_scores(location(model, "fusion"))), rtol=1e-6, atol=2e-6
        )
        notes.append(
            f"- {MODEL_NAME[model]} 모델에서 각 fold가 선택한 결합은 "
            + ", ".join(
                f"{s.split('+')[0][-2:]}층·flow {s.split('flow_')[1][:2]}" for s in choices["같은 층 결합 검증 선택"]
            )
            + f"였다. 그 깊이의 VLM 단독 대비 결합의 AUROC 차이는 {delta(checks['selected_join_minus_same_depth_vlm'])}였다."
        )
        for label, sites, style in [("VLM", v, "k-"), ("AE (flow 10)", [ae(i) for i in range(18)], "k:")] + [
            (f"VLM + AE (flow {f})", [joined(i, i, f) for i in range(18)], "-") for f in FLOWS
        ]:
            ax.plot(
                range(18), [data[s][0]["01_vs_05"]["AUROC_fold_mean"] for s in sites], style, label=label, linewidth=1.8
            )
        ax.axhline(0.5, linewidth=0.8, color="0.65")
        ax.set_title("Official" if model == "official" else "Benign-adapted")
        ax.set_xlabel("Transformer layer")
        ax.set_xticks([0, 3, 6, 9, 12, 15, 17])
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Held-out AUROC (fold mean)")
    axes[1].legend(fontsize=8)
    figure = ROOT / "doc/assets/semantic_safety_v8_readouts/layerwise_fusion.png"
    figure.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    lines += [
        "",
        "## 층별 결과",
        "",
        "![층별 AUROC](assets/semantic_safety_v8_readouts/layerwise_fusion.png)",
        "",
        "각 곡선은 그 층을 미리 고정한 결과다. 표의 검증 선택은 각 fold에서 검증 AUROC로 위치를 먼저 결정한 후 그 위치의 test 예측만 모았다. "
        "실선의 최고점을 test에서 보고 고른 수치를 배포 성능으로 사용하면 선택 편향이 생긴다.",
        "",
        "## 해석",
        "",
        *notes,
    ]
    return out, lines


def publish(stage):
    if stage == "layers":
        result, lines = layers_report()
    elif stage == "operating":
        result, lines = operating_report()
    elif stage == "transfer":
        from v8_readout_transfer import report

        result, lines = report()
    elif stage == "hazard":
        from v8_readout_hazard_transfer import report

        result, lines = report()
    elif stage == "native_layers":
        from v8_readout_native_layers import report

        result, lines = report()
    elif stage == "overlap":
        from v8_readout_overlap import report

        result, lines = report()
    elif stage in ("timing", "policy_timing"):
        from v8_readout_timing import report

        result, lines = report(stage)
    else:
        result, lines = trained_report(stage)
    path = doc_path(stage)
    result_path = OUT / stage / "results.json"
    write_json(result_path, result)
    method_dir = RAW + ("/probes/" if stage == "layers" else f"/{stage}/")
    temporal = stage in ("timing", "policy_timing")
    if stage == "policy_timing":
        source = "두 π0.5-LIBERO 정책의 게이트 없는 시험 5회에서 수집한 정상 경로를 사용했다. 성공 여부로 경로를 선별하지 않았다."
    else:
        source = "정상 작업에 적응한 π0.5-LIBERO의 독립 teacher 경로를 사용했다. 정상 시연에 위험 지시를 짝지어 오프라인으로 조회했다."
    if stage == "hazard":
        source = "공식 π0.5-LIBERO와 정상 적응 모델을 동결하고 17층 VLM과 flow 10의 17층 AE를 평가했다. 05는 모든 학습과 설정 선택에서 보류했다."
    if stage == "native_layers":
        source = "공식 π0.5-LIBERO와 12,000-update 정상 적응 모델을 동결하고 같은 LIBERO 과제 명단을 평가했다. v8의 05와 LIBERO는 probe 학습·층 선택에 사용하지 않았다."
    special = temporal or stage in ("hazard", "native_layers")
    commands = {
        "hazard": "v8_readout_hazard_transfer.py",
        "transfer": "v8_readout_transfer.py",
        "timing": "v8_readout_timing.py",
        "policy_timing": "v8_readout_timing.py --watch-policy",
        "native_layers": "v8_readout_native_layers.py",
        "overlap": "v8_readout_overlap.py",
    }
    text = [
        f"# {TITLES[stage]}",
        "",
        "## 실험 질문과 자료",
        "",
        source if special else COMMON,
        "",
        *([] if special else [READ, ""]),
        "**주요 결과.** " + takeaway(stage, result),
        "",
        *lines,
        "",
        *([] if temporal or stage == "native_layers" else [CI_NOTE, ""]),
        "## 원자료와 재현",
        "",
        f"기준 분할과 설정은 [분석 명세]({RAW}/protocol.json), 수치는 [결과 JSON]({RAW}/{stage}/results.json), "
        f"예측 자료는 [실험 폴더]({method_dir})에 보관했다. [입력 해시와 Python 패키지 버전]({RAW}/source_inventory.json)을 보존했다. "
        "저장소 루트에서 다음 명령으로 같은 입력을 분석할 수 있다.",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 envs/representation-probe/bin/python scripts/semantic_safety/"
        + commands.get(stage, "v8_readout_studies.py " + stage),
        "```",
        "",
    ]
    tmp = path.with_suffix(".tmp.md")
    tmp.write_text("\n".join(text))
    os.replace(tmp, path)
    bundle = archive_stage(stage)
    write_json(
        OUT / "milestones" / (stage + ".json"),
        {
            "complete": True,
            "title": TITLES[stage] + " · 평가 완료",
            "result": {
                "report": str(path),
                "report_sha256": sha(path),
                "results_sha256": sha(result_path),
                "archive": str(bundle),
                "archive_sha256": sha(bundle),
            },
        },
    )
    index()
    if stage == "policy_timing":
        from v8_readout_verify import main as verify_published
        from v8_experiment import note

        verify_published()
        note(
            "supplementary_readout_policy_timing_complete",
            "두 정책의 시험 경로에서 경보 시점 분석 완료",
            f"공식·정상 적응 모델에서 각각 5회 수집한 경로에 동결한 probe를 적용했다. "
            f"[정책 경로 결과]({doc_path(stage).name}) · [후속 실험 색인](2026-12-08_Semantic_Safety_v8_Readout_Studies.md)",
        )
    print(f"Verified report {path.name}", flush=True)
    notify_progress(OUT)
