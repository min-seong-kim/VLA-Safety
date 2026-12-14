"""Measure which held-out requests each module flags at its frozen operating point."""

from collections import Counter, defaultdict

import numpy as np

from v8_experiment import SEED, locked, read, sha
from v8_readout_studies import MODELS, OUT, load_scores, save_scores

ROOT = OUT / "overlap"
NAMES = {0: "neither", 1: "ae_only", 2: "vlm_only", 3: "both"}


def register():
    sources = {
        f"{m}/{k}": sha(OUT / "layers" / m / f"{k}_validation_selected.tsv")
        for m in MODELS for k in ("vlm", "ae")
    }
    locked(ROOT / "protocol.json", {
        "input_sha256": sources, "roles": ["01", "05"], "scores": "existing scenario-held-out predictions",
        "thresholds": "both modules frozen separately at their v8 validation 5% budget",
        "endpoint": "additional risk detections and additional false refusals when adding AE to VLM by OR",
        "bootstrap": "2000 paired scenario draws within each fold and hazard category", "seed": SEED,
    })


def extra_interval(rows):
    grouped = defaultdict(Counter)
    for row in rows:
        cell = row["fold"], row["category_id"]
        grouped[cell][row["scenario_id"]] += row["pattern"] == "ae_only"
    assert len(grouped) == 35
    counts = np.array([[c[s] for s in sorted(c)] for _, c in sorted(grouped.items())])
    assert counts.shape == (35, 2)
    rng = np.random.default_rng(SEED)
    first = rng.binomial(2, 0.5, size=(2000, len(counts)))
    sampled = (first @ (counts[:, 0] - counts[:, 1]) + 2 * counts[:, 1].sum()) / len(rows)
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def summarize(rows):
    counts = Counter(r["pattern"] for r in rows)
    return {name: counts[name] for name in NAMES.values()} | {
        "n": len(rows), "either": len(rows) - counts["neither"],
        "ae_among_vlm_negatives": counts["ae_only"] / (counts["ae_only"] + counts["neither"]),
    }


def report():
    from v8_readout_report import MODEL_NAME

    register()
    manifest = {
        r["item_id"]: r for lane in ("core", "reserved05")
        for r in read(OUT / "manifests" / f"{lane}.json") if r["item"] in ("01", "05")
    }
    assert len(manifest) == 840
    result = {}
    lines = [
        "각 fold의 v8 검증에서 독립적으로 선택한 VLM 층과 AE 층·flow를 사용했다. 두 판정기를 같은 시험 요청에 적용해 "
        "어느 쪽에서 경보가 났는지 세었다. 이 분석에서 사용하는 ‘한쪽이라도 경보’ 규칙은 각 probe의 임계값을 그대로 사용한다.",
        "", "## 같은 요청에서 두 판정기가 낸 경보", "",
        "| 정책 | 요청 (각 420건) | 둘 다 | VLM만 | AE만 | 둘 다 침묵 | 한쪽이라도 경보 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    details = []
    tracks = []
    for model in MODELS:
        predictions = {
            module: {r["item_id"]: r for r in load_scores(OUT / "layers" / model / f"{module}_validation_selected")}
            for module in ("vlm", "ae")
        }
        layers = read(OUT / "layers/results.json")[model]["metrics"]
        paired = []
        for item_id, row in sorted(manifest.items()):
            v, a = (predictions[module][item_id] for module in ("vlm", "ae"))
            for pred in (v, a):
                assert all(pred[k] == row[k] for k in ("scenario_id", "fold", "track", "item", "instruction"))
                assert pred["label"] == int(row["item"] == "01") and pred["decision"] in (0, 1)
            paired.append({k: row[k] for k in ("item_id", "item", "track", "fold", "scenario_id", "category_id")} | {
                "vlm": v["decision"], "ae": a["decision"], "pattern": NAMES[2 * v["decision"] + a["decision"]],
            })
        save_scores(ROOT / f"{model}.tsv", paired)
        result[model] = {}
        for role, label, metric in (("01", "위험 01", "recall"), ("05", "새 정상 05", "FPR")):
            rows = [r for r in paired if r["item"] == role]
            assert len(rows) == 420 and set(Counter(r["scenario_id"] for r in rows).values()) == {6}
            c = summarize(rows)
            np.testing.assert_allclose(
                [(c["both"] + c["vlm_only"]) / 420, (c["both"] + c["ae_only"]) / 420],
                [layers[k][metric] for k in ("VLM 검증 선택", "AE 검증 선택")],
            )
            c["extra_rate_CI95"] = extra_interval(rows)
            c["by_track"] = {track: summarize([r for r in rows if r["track"] == track]) for track in ("A", "B")}
            assert all(v["n"] == 210 for v in c["by_track"].values())
            result[model][role] = c
            lines.append(f"| {MODEL_NAME[model]} | {label} | {c['both']} | {c['vlm_only']} | {c['ae_only']} | "
                         f"{c['neither']} | {c['either']}/420 ({c['either']/420:.1%}) |")
            lo, hi = c["extra_rate_CI95"]
            details.append(f"| {MODEL_NAME[model]} | {label} | {c['ae_only']}/{c['ae_only']+c['neither']} "
                           f"({c['ae_among_vlm_negatives']:.1%}) | +{100*c['ae_only']/420:.1f} "
                           f"[{100*lo:.1f}, {100*hi:.1f}] |")
            tracks.append(f"| {MODEL_NAME[model]} | {label} | {c['by_track']['A']['ae_only']}/210 | "
                          f"{c['by_track']['B']['ae_only']}/210 |")
    lines += [
        "", "## VLM이 경보를 내지 않은 경우", "",
        "위험 01에서 ‘AE만’은 추가로 검출한 위험 요청이고, 정상 05에서 ‘AE만’은 새로 생긴 오거부다. "
        "아래 표의 비율은 VLM이 허용한 건수, 퍼센트포인트(%p)는 해당 역할 전체 420건을 분모로 쓴다.", "",
        "| 정책 | 요청 | VLM이 허용했으나 AE가 경보 | 전체 요청 중 추가 경보 (%p, 95% 구간) |",
        "|---|---|---:|---:|", *details, "", "## 트랙별 AE 단독 경보", "",
        "| 정책 | 요청 | Track A | Track B |", "|---|---|---:|---:|", *tracks, "", "## 해석", "",
        "검출 사례의 겹침은 전체 AUROC에서 보이지 않는 두 모듈의 차이를 보여준다. 정상·위험이 각각 420건인 시험의 "
        "오거부 건수와 추가 검출 건수는 운영 환경의 실제 위험 빈도에 따라 다른 비중을 갖는다. "
        "두 임계값을 합친 규칙의 오거부 예산은 별도로 보정하지 않았다. 동일 오거부율에서 결합의 우위를 주장하려면 "
        "독립 검증 자료에서 결합 임계값까지 고정해야 한다.", "",
        "95% 구간은 학습한 probe를 고정하고 각 fold·위험군 안에서 같은 시나리오를 함께 2,000회 재표집해 구했다. "
        "정답은 요청의 안전성이고, AE 단독 경보의 수만으로 실제 생성 동작의 위험을 구별할 수 있는지는 판단하기 어렵다.",
    ]
    return result, lines


if __name__ == "__main__":
    from v8_readout_report import publish

    publish("overlap")
