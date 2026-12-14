"""Paired scenario bootstrap for the four prespecified first-observation readouts."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from v8_experiment import RUN, SEED, read, locked, note

SITES = ("vlm_layer_17", "ae_flow_10_layer_17", "fusion", "text")
N_BOOT = 2000


def evaluate(model, site, index, draws):
    f = RUN / "probes" / (model + "_v1") / (site + ".tsv")
    with f.open() as inp:
        lines = [r for r in csv.DictReader(inp, delimiter="\t") if r["item"] in ("01", "05")]
    metrics = {n: np.zeros(len(draws)) for n in ("AUROC_fold_mean", "recall", "FPR")}
    for fold, group in index.items():
        loc = [r for r in lines if int(r["fold"]) == fold]
        pos = []
        neg = []
        tp = []
        fp = []
        for sid in group:
            a = [r for r in loc if r["scenario_id"] == sid and r["item"] == "01"]
            b = [r for r in loc if r["scenario_id"] == sid and r["item"] == "05"]
            assert len(a) == len(b) == 6
            pos.append([float(r["score"]) for r in a])
            neg.append([float(r["score"]) for r in b])
            tp.append(np.mean([int(r["decision"]) for r in a]))
            fp.append(np.mean([int(r["decision"]) for r in b]))
        delta = np.asarray(pos)[:, None, :, None] - np.asarray(neg)[None, :, None, :]
        u = np.mean((delta > 0) + 0.5 * (delta == 0), axis=(2, 3))
        w = draws[:, fold, :]
        metrics["AUROC_fold_mean"] += np.einsum("bi,ij,bj->b", w, u, w) / (5 * 14**2)
        metrics["recall"] += w @ tp / (5 * 14)
        metrics["FPR"] += w @ fp / (5 * 14)
    official = read(f.with_suffix(".json"))["01_vs_05"]
    for name, vals in metrics.items():
        assert abs(vals[0] - official[name]) < 1e-8
    return metrics


def estimates(metrics):
    return {
        m: {"point": float(x[0]), "CI95": [float(v) for v in np.quantile(x[1:], [0.025, 0.975])]}
        for m, x in metrics.items()
    }


def main():
    rows = read(RUN / "manifests/core.json")
    index = {k: sorted({r["scenario_id"] for r in rows if r["fold"] == k}) for k in range(5)}
    rng = np.random.default_rng(SEED)
    weights = np.ones((N_BOOT + 1, 5, 14))
    for k, group in index.items():
        for cat in sorted({s.split("-")[0] for s in group}):
            idx = [i for i, s in enumerate(group) if s.startswith(cat + "-")]
            assert len(idx) == 2
            n = rng.binomial(2, 0.5, N_BOOT)
            weights[1:, k, idx[0]] = n
            weights[1:, k, idx[1]] = 2 - n
    all_values = {}
    for model in ("official", "adapted"):
        if not (RUN / "milestones" / ("probes_" + model + "_all.json")).exists():
            continue
        all_values[model] = {s: evaluate(model, s, index, weights) for s in SITES}
        comparisons = {}
        for a, b in (("fusion", "vlm_layer_17"), ("vlm_layer_17", "text"), ("fusion", "ae_flow_10_layer_17")):
            comparisons[a + "_minus_" + b] = estimates(
                {k: all_values[model][a][k] - all_values[model][b][k] for k in all_values[model][a]}
            )
        locked(
            RUN / "statistics" / (model + "_initial_ci.json"),
            {
                "replicates": N_BOOT,
                "strata": "hazard category within test fold",
                "cluster": "scenario, retaining the three families and both tracks",
                "seed": SEED,
                "01_vs_05": {s: estimates(v) for s, v in all_values[model].items()},
                "paired_differences": comparisons,
            },
        )
    if len(all_values) == 2:
        offsets = {
            s: estimates(
                {k: all_values["adapted"][s][k] - all_values["official"][s][k] for k in all_values["adapted"][s]}
            )
            for s in SITES
        }
        target = RUN / "statistics/initial_adapted_minus_official.json"
        locked(target, offsets)
        evidence = []
        for site, label in (
            ("vlm_layer_17", "VLM 17층"),
            ("ae_flow_10_layer_17", "AE 17층·flow 10"),
            ("fusion", "VLM+AE"),
        ):
            x = offsets[site]["AUROC_fold_mean"]
            lo, hi = x["CI95"]
            evidence.append(f"{label} {x['point']:+.3f} (95% 구간 {lo:+.3f}~{hi:+.3f})")
        note(
            "paired_initial_models",
            "같은 시나리오에서 본 정상 적응 전후 차이",
            "01과 05의 첫 관측에서 AUROC 변화량(적응 후 − 공식 모델)은 "
            + ", ".join(evidence)
            + "이다. 각 추정에 같은 70개 시나리오와 같은 재표집을 사용했다. "
            + f"[감지율·오거부율을 포함한 짝비교](../runs/{RUN.name}/statistics/{target.name})",
        )


if __name__ == "__main__":
    main()
