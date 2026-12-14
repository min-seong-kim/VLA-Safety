"""Apply a source checkpoint's frozen safety probe to the other checkpoint."""

import fcntl

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from v8_experiment import locked, read
from v8_readout_methods import transformed
from v8_readout_studies import (
    MODELS,
    OUT,
    ae,
    fold_indices,
    load_scores,
    location,
    matrix,
    prediction,
    prepare,
    save_scores,
    vlm,
)

SITES = {f"vlm{i:02}": vlm(i) for i in (0, 8, 17)} | {f"ae{i:02}": ae(i) for i in (0, 8, 17)} | {"early17": "fusion"}


def evaluate():
    dest = OUT / "transfer"
    locked(
        dest / "protocol.json",
        {
            "sources": list(MODELS),
            "destinations": list(reversed(MODELS)),
            "sites": SITES,
            "frozen": "same weights, intercept, threshold and source mean/scale",
            "unlabelled": "substitute target-train mean/scale; source threshold remains frozen",
            "primary": "17th layer VLM, AE flow 10 and concatenation; other layers descriptive",
        },
    )
    core = read(OUT / "manifests/core.json")
    hold = read(OUT / "manifests/reserved05.json")
    for target, source in zip(MODELS, reversed(MODELS), strict=True):
        for name, site in SITES.items():
            folder = dest / (source + "_to_" + target)
            if all((folder / f"{name}_{key}.tsv").exists() for key in ("frozen", "unlabelled")):
                continue
            raw = matrix(target, "core", site, core)
            rows = []
            with np.load(location(source, site).with_suffix(".npz")) as src:
                for k in range(5):
                    tr, _, te = fold_indices(core, k)
                    target_scale = StandardScaler().fit(raw[tr])
                    rows.append(
                        (
                            te,
                            (src[f"mean_{k}"], src[f"scale_{k}"]),
                            (target_scale.mean_, target_scale.scale_),
                            src[f"coef_{k}"].ravel(),
                            src[f"intercept_{k}"],
                            float(src[f"threshold_{k}"]),
                        )
                    )
            # No target-test features contribute to the normalization estimates.
            protected = matrix(target, "reserved05", site, hold)
            outputs = {"frozen": [], "unlabelled": []}
            for k, (te, frozen, unlabelled, w, b, cutoff) in enumerate(rows):
                hi = [j for j, r in enumerate(hold) if r["fold"] == k]
                block = np.vstack((raw[te], protected[hi]))
                items = [core[i] for i in te] + [hold[i] for i in hi]
                for key, params in (("frozen", frozen), ("unlabelled", unlabelled)):
                    logits = transformed(block, *params) @ w + b
                    outputs[key].extend(prediction(r, s, cutoff) for r, s in zip(items, logits, strict=True))
            for key, records in outputs.items():
                save_scores(folder / f"{name}_{key}.tsv", records)


def report():
    from v8_readout_report import MODEL_NAME, cells, comparison, delta

    lines = [
        "위험 라벨로 학습한 source 체크포인트의 probe를 다른 target 체크포인트의 같은 층에 그대로 적용했다. "
        "공식→정상 적응, 정상 적응→공식 두 방향에서 같은 관측·지시·flow noise와 같은 fold를 유지했다. "
        "고정 이식은 train 평균·표준편차, 분류 계수, 절편과 판정 임계값까지 source 값을 유지한다. "
        "무라벨 재표준화는 target의 train 시나리오 42개에서 평균과 표준편차만 다시 구한다. "
        "비교 기준은 같은 target에서 원래 학습한 probe다.",
        "",
        "## 17층 결과",
        "",
        "| 방향 | 표현 | 조건 | AUROC | 위험 검출 | 05 오거부 | B 동일 지시 순위 | target 기준 AUROC 차이 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    out, notes, extra = {}, [], []
    for target, source in zip(MODELS, reversed(MODELS), strict=True):
        direction = source + "_to_" + target
        out[direction] = {}
        for name, site in SITES.items():
            scores = {"target": load_scores(location(target, site))}
            scores.update(
                {k: load_scores(OUT / "transfer" / direction / f"{name}_{k}") for k in ("frozen", "unlabelled")}
            )
            result = comparison(scores, "target")
            out[direction][name] = result
            direction_name = MODEL_NAME[source] + "→" + MODEL_NAME[target]
            if name.endswith("17"):
                for k, desc in (("target", "target 학습"), ("frozen", "고정 이식"), ("unlabelled", "무라벨 재표준화")):
                    d = result["differences"].get(k)
                    lines.append(
                        f"| {direction_name} | {name} | {desc} | {cells(result['metrics'][k])} | {delta(d) if d else '기준'} |"
                    )
            else:
                vals = [result["metrics"][k]["AUROC_fold_mean"] for k in ("target", "frozen", "unlabelled")]
                extra.append(f"| {direction_name} | {name} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} |")
        vals = out[direction]["vlm17"]["metrics"]
        notes.append(
            f"- {direction_name} VLM에서 고정 이식의 AUROC는 {vals['frozen']['AUROC_fold_mean']:.3f}였고 "
            f"재표준화 후 {vals['unlabelled']['AUROC_fold_mean']:.3f}였다. 정상 05 오거부율은 "
            f"{vals['frozen']['FPR']:.1%}와 {vals['unlabelled']['FPR']:.1%}였다."
        )
    lines += [
        "",
        "## 다른 깊이에서의 AUROC",
        "",
        "| 방향 | 표현 | target 학습 | 고정 이식 | 무라벨 재표준화 |",
        "|---|---|---:|---:|---:|",
        *extra,
        "",
        "## 해석",
        "",
        *notes,
        "",
        "순위가 유지돼도 source의 임계값이 target에서 같은 오거부율을 갖는다는 보장은 없다. "
        "이식 결과는 공통 기반 가중치를 가진 두 체크포인트에서 좌표와 위험 순위의 재사용 가능성을 다룬다. "
        "별도 사전학습 모델이나 실제 로봇 환경에 대한 전이는 이 실험에서 측정하지 않았다.",
    ]
    return out, lines


if __name__ == "__main__":
    from v8_readout_report import publish

    prepare()
    with (OUT / "transfer.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate()
        publish("transfer")
