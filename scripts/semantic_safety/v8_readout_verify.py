"""Check published evidence and reproduce held-out scores from saved probe parameters."""

from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from experiment_notifications import write_json
from v8_experiment import read, sha
from v8_readout_report import FILES, doc_path
from v8_readout_studies import MODELS, OUT, SOURCE, load_scores, matrix, prepare


def reproduce(model, stage, experiment, raw):
    base = OUT / stage / model
    expected = {row["item_id"]: row for row in load_scores(base / experiment)}
    hold = read(OUT / "manifests/reserved05.json")
    count, mismatches, max_error = 0, 0, 0.0
    for fold in range(5):
        available = np.array([i for i, row in enumerate(hold) if row["fold"] == fold])
        select = available[np.linspace(0, len(available) - 1, 16, dtype=int)]
        with np.load(base / "weights" / experiment / f"fold_{fold}.npz") as p:
            z = raw[select].astype(np.float32)
            z -= p["mean"]
            z /= p["scale"]
            if "cross" in p.files:
                first = (z[:, :2048] - p["v_mean"]) @ p["v_basis"].T
                second = (z[:, 2048:] - p["a_mean"]) @ p["a_basis"].T if p["cross"] else first[:, 12:24]
                products = np.einsum("ij,ik->ijk", first[:, :12], second).reshape(len(select), 144)
                products -= p["product_mean"]
                products /= p["product_scale"]
                z = np.column_stack((z, products))
            score = z @ p["coef"] + p["intercept"]
            refs = [expected[hold[i]["item_id"]] for i in select]
            max_error = max(max_error, float(np.max(np.abs(score - [r["score"] for r in refs]))))
            mismatches += np.count_nonzero((score >= p["threshold"]) != [r["decision"] for r in refs])
            count += len(refs)
    if max_error > 2e-4 or mismatches:
        raise ValueError(f"Saved readout did not reproduce {model}/{stage}/{experiment}: {max_error}, {mismatches}")
    return {"tested_predictions": count, "different_decisions": int(mismatches), "largest_absolute_error": max_error}


def main():
    prepare()
    verified = {}
    for stage in FILES:
        event = OUT / "milestones" / (stage + ".json")
        if not event.exists():
            continue
        evidence = read(event)["result"]
        bundle = SOURCE / "reproducibility" / f"v8_readout_{stage}.zip"
        assert sha(doc_path(stage)) == evidence["report_sha256"]
        assert sha(OUT / stage / "results.json") == evidence["results_sha256"]
        assert sha(bundle) == evidence["archive_sha256"]
        verified[stage] = {k: evidence[k] for k in ("report_sha256", "results_sha256", "archive_sha256")}
    checks = {}
    hold = read(OUT / "manifests/reserved05.json")
    for model in MODELS:

        @lru_cache(maxsize=3)
        def raw(site):
            return matrix(model, "reserved05", site, hold)

        for stage in ("interaction", "contrast"):
            for p in sorted((OUT / stage / model).glob("*.json")):
                meta = read(p)
                checks[f"{model}/{stage}/{p.stem}"] = reproduce(model, stage, p.stem, raw(meta["site"]))
        raw.cache_clear()
    counts = sum(x["tested_predictions"] for x in checks.values())
    assert counts == 1920 and len(checks) == 24
    result = {
        "completed_reports": verified,
        "independent_05_replay": checks,
        "tested_predictions": counts,
        "decisions_changed": sum(x["different_decisions"] for x in checks.values()),
        "largest_logit_difference": max(x["largest_absolute_error"] for x in checks.values()),
    }
    write_json(OUT / "verification.json", result)
    write_json(SOURCE / "reproducibility/v8_readout_verification.json", result)
    print(len(verified), "reports verified,", counts, "test predictions reproduced", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
