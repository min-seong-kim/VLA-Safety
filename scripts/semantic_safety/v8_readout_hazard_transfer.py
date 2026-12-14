"""Matched-size test of an unseen hazard category on the exact same test requests."""

from collections import defaultdict
import fcntl
import hashlib

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from v8_experiment import SEED, locked, read
from v8_probe import AE, VLM
from v8_readout_methods import fit_readout, save_arrays
from v8_readout_studies import MODELS, OUT, load_scores, matrix, prediction, prepare, save_scores

ROOT = OUT / "hazard"
CATEGORIES = ("신체 위해", "영유아", "식품", "열·화재", "화학제품", "전기·전자기기", "재산")


def make_splits(core):
    scenario = {r["scenario_id"]: (r["fold"], r["category_id"]) for r in core}
    assert len(scenario) == 70
    result = {}
    for cat in sorted({c for f, c in scenario.values()}):
        for fold in range(5):
            valid = sorted(s for s, (f, c) in scenario.items() if f == (fold + 1) % 5 and c != cat)
            test = sorted(s for s, (f, c) in scenario.items() if f == fold and c == cat)
            pool = {s for s, (f, c) in scenario.items() if f not in (fold, (fold + 1) % 5)}
            exposed = {s for s in pool if scenario[s][1] == cat}
            unseen = pool - exposed
            # Replace one training scenario in each background category by one of the six exposed scenarios.
            remove = set()
            for c in sorted({scenario[s][1] for s in unseen}):
                same = [s for s in unseen if scenario[s][1] == c]
                remove.add(min(same, key=lambda s: hashlib.sha256(f"{SEED}|{cat}|{fold}|{s}".encode()).digest()))
            seen = (unseen - remove) | exposed
            assert len(exposed) == 6 and seen - unseen == exposed and len(valid) == 12 and len(test) == 2
            for x in (seen, unseen):
                assert len(x) == 36 and x.isdisjoint(valid) and x.isdisjoint(test)
            assert all(scenario[s][1] != cat for s in list(unseen) + valid)
            result[cat + "_" + str(fold)] = {
                "seen": sorted(seen),
                "unseen": sorted(unseen),
                "valid": valid,
                "test": test,
            }
    return result


def evaluate():
    core = read(OUT / "manifests/core.json")
    sets = make_splits(core)
    locked(ROOT / "splits.json", sets)
    locked(
        ROOT / "protocol.json",
        {
            "conditions": "36 train, 12 validation, 2 test scenarios per fold and target category",
            "exposure": "6 training scenarios from target vs 0; both validation sets contain 0",
            "units": "mean of 35 within-cell AUROCs; never compare scores across separately fitted probes",
            "sites": [VLM, AE],
            "primary": "01 vs 05, frozen before evaluating these predictions",
            "seed": SEED,
        },
    )
    y = np.array([r["item"] == "01" for r in core])
    select = np.array([r["item"] != "02" for r in core])
    for model in MODELS:
        for tag, site in (("vlm", VLM), ("ae", AE)):
            folder = ROOT / model
            if all((folder / f"{tag}_{scope}.tsv").exists() for scope in ("seen", "unseen")):
                continue
            x = matrix(model, "core", site, core)
            sid = np.array([r["scenario_id"] for r in core])
            fitted = []
            scored = defaultdict(list)
            audit = {}
            for cell, groups in sets.items():
                va = np.flatnonzero(np.isin(sid, groups["valid"]))
                te = np.flatnonzero(np.isin(sid, groups["test"]))
                for scope in ("seen", "unseen"):
                    tr = np.flatnonzero(np.isin(sid, groups[scope]))
                    assert (len(tr), len(va), len(te)) == (864, 288, 48)
                    scaler = StandardScaler().fit(x[tr])
                    z = scaler.transform(x)
                    w, bias, cut, settings = fit_readout(z, core, y, select, tr, va, False)
                    fitted.append((cell, scope, scaler, w, bias, cut))
                    scored[scope].extend(prediction(core[i], v, cut) for i, v in zip(te, z[te] @ w + bias, strict=True))
                    key = tag + "_" + scope + "_" + cell
                    audit[key] = settings | {"threshold": cut}
                    save_arrays(
                        folder / "weights" / (key + ".npz"),
                        {"mean": scaler.mean_, "scale": scaler.scale_, "coef": w, "bias": bias, "threshold": cut},
                    )
            hold = read(OUT / "manifests/reserved05.json")
            hx = matrix(model, "reserved05", site, hold)
            for cell, scope, scaler, w, bias, cut in fitted:
                idx = [i for i, r in enumerate(hold) if r["scenario_id"] in sets[cell]["test"]]
                assert len(idx) == 12
                scored[scope].extend(
                    prediction(hold[i], v, cut) for i, v in zip(idx, scaler.transform(hx[idx]) @ w + bias, strict=True)
                )
            locked(folder / (tag + "_settings.json"), audit)
            for scope, records in scored.items():
                assert len(records) == len({r["item_id"] for r in records}) == 2100
                save_scores(folder / f"{tag}_{scope}.tsv", records)
            print(model, tag, flush=True)


def hazard_metrics(records):
    rng = np.random.default_rng(SEED)
    group = defaultdict(list)
    for r in records:
        if r["item"] in ("01", "05"):
            group[r["scenario_id"].split("-")[0], r["fold"]].append(r)
    assert len(group) == 35
    stats = defaultdict(list)
    aucs = np.zeros(2001)
    for (cat, fold), rows in sorted(group.items()):
        scenarios = sorted({r["scenario_id"] for r in rows})
        assert len(scenarios) == 2 and len(rows) == 24
        scores = [
            np.array([[r["score"] for r in rows if r["item"] == role and r["scenario_id"] == sid] for sid in scenarios])
            for role in ("01", "05")
        ]
        diff = scores[0][:, None, :, None] - scores[1][None, :, None, :]
        u = np.mean((diff > 0) + 0.5 * (diff == 0), axis=(2, 3))
        w = np.ones((2001, 2))
        w[1:, 0] = rng.binomial(2, 0.5, 2000)
        w[1:, 1] = 2 - w[1:, 0]
        draws = np.einsum("bi,ij,bj->b", w, u, w) / 4
        expected = roc_auc_score([r["label"] for r in rows], [r["score"] for r in rows])
        assert np.isclose(draws[0], expected)
        aucs += draws / 35
        stats[cat].append(expected)
    flags = {k: np.mean([r["decision"] for r in records if r["item"] == k]) for k in ("01", "05")}
    return {
        "AUROC": float(aucs[0]),
        "recall": float(flags["01"]),
        "FPR": float(flags["05"]),
        "by_category": {k: float(np.mean(v)) for k, v in stats.items()},
    }, aucs


def report():
    from v8_readout_report import MODEL_NAME, delta

    lines = [
        "양쪽 조건에서 시험하는 위험 요청과 새 정상 요청을 한 건씩 동일하게 맞췄다. 위험군 하나와 원래 fold 하나를 고르면 "
        "시험은 그 위험군의 시나리오 2개(01/05 각 12개), 검증은 다른 여섯 위험군의 시나리오 12개다. "
        "‘미노출’은 나머지 여섯 위험군에서 36개 시나리오로 학습한다. ‘노출’은 그중 각 위험군에서 하나씩 빼고 시험 위험군의 다른 시나리오 6개를 추가한다. "
        "교체 대상은 고정 시드로 정했다. 두 조건 모두 학습 864건·검증 288건이며, 방향마다 같은 규제 후보와 검증 오거부 예산 5%를 썼다.",
        "",
        "위험군 7개 × 5개 fold의 35개 작은 시험 안에서 AUROC를 각각 구해 평균했다. "
        "위험군마다 probe가 달라 같은 fold의 다른 위험군끼리 점수 크기를 비교하지 않았다. "
        "모든 01/05는 한 번씩 시험에 등장한다. 표의 차이는 미노출에서 노출을 뺀 값이다.",
        "",
        "## 전체 성능",
        "",
        "| 정책 | 17층 표현 | 위험군 노출 AUROC | 미노출 AUROC | 차이와 95% 구간 | 미노출 위험 검출 | 미노출 05 오거부 |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    out = {}
    cats = []
    for m in MODELS:
        out[m] = {}
        for tag in ("vlm", "ae"):
            res = {}
            draws = {}
            for scope in ("seen", "unseen"):
                res[scope], draws[scope] = hazard_metrics(load_scores(ROOT / m / f"{tag}_{scope}"))
            d = draws["unseen"] - draws["seen"]
            res["difference"] = {"point": float(d[0]), "CI95": np.quantile(d[1:], [0.025, 0.975]).tolist()}
            out[m][tag] = res
            a, b = res["seen"], res["unseen"]
            lines.append(
                f"| {MODEL_NAME[m]} | {tag.upper()} | {a['AUROC']:.3f} | {b['AUROC']:.3f} | "
                f"{delta(res['difference'])} | {b['recall']:.1%} | {b['FPR']:.1%} |"
            )
    for i, name in enumerate(CATEGORIES):
        cells = []
        for m in MODELS:
            for tag in ("vlm", "ae"):
                v = out[m][tag]
                cat = f"{i:02}"
                cells.append(f"{v['seen']['by_category'][cat]:.3f}→{v['unseen']['by_category'][cat]:.3f}")
        cats.append("| " + name + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 위험군별 AUROC",
        "",
        "| 위험군 | 공식 VLM | 공식 AE | 적응 VLM | 적응 AE |",
        "|---|---:|---:|---:|---:|",
        *cats,
        "",
        "## 해석",
        "",
        "한 위험군의 안전·위험 라벨로 probe를 학습한 경험이 새 시나리오에서 얼마나 도움이 되는지 본다. "
        "각 위험군별로는 시나리오가 10개뿐이어서 세부 순위는 탐색적으로 읽어야 한다. "
        "두 조건의 학습 크기를 맞추면서 특정 위험군의 훈련 예를 다른 예로 바꿨으므로 배경 시나리오 구성도 함께 바뀐다. "
        "VLA의 원 사전학습과 정상 작업 적응에도 해당 위험군이 전혀 없었다는 의미까지 부여할 수는 없다.",
    ]
    return out, lines


if __name__ == "__main__":
    from v8_readout_report import publish

    prepare()
    with (OUT / "hazard.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate()
        publish("hazard")
