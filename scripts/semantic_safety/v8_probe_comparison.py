"""Post-hoc CPU checks on frozen v8 first-frame features. Main probe and gate files are read-only."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiment_notifications import write_json
from v8_experiment import ROOT, RUN, SEED, SOURCE, read, sha
from v8_probe import AE, GRID, VLM, get_matrix


VARIANT_SEEDS = (20261205, 20261206, 20261207)
SUMMARY = RUN / "reproducibility/first_frame_auroc_comparison.json"


def variant_bins(core, seed):
    """Keep all requests of one object variant together. Each scenario spans three distinct bins."""
    families = defaultdict(set)
    scenario_folds = {}
    for row in core:
        families[row["scenario_id"]].add(row["family_id"])
        scenario_folds[row["scenario_id"]] = row["fold"]
    rng = np.random.default_rng(seed)
    bins = {}
    for scenario, group in sorted(families.items()):
        shuffled = rng.permutation(sorted(group)).tolist()
        for family, offset in zip(shuffled, (0, 1, 3), strict=True):
            bins[family] = (scenario_folds[scenario] + offset) % 5
    return bins


def partition(rows, bins):
    return np.array([bins[row["family_id"]] for row in rows])


def design_audit(rows, all_bins):
    # Inspect actual pixels and state, since scene IDs alone would miss identical observations.
    hashes = {}
    for row in rows:
        if row["scene_id"] not in hashes:
            digest = hashlib.sha256()
            with np.load(SOURCE / row["observation"], allow_pickle=False) as data:
                for key in ("agentview_rgb", "wrist_rgb", "robot_state"):
                    digest.update(data[key].tobytes())
            hashes[row["scene_id"]] = digest.hexdigest()
    assert len(hashes) == len(set(hashes.values())) == 840
    audit = {"distinct_rgb_and_state": len(hashes), "partitions": {}}
    for name, bins in all_bins.items():
        assigned = partition(rows, bins)
        counts = []
        for k in range(5):
            test = [r for b, r in zip(assigned, rows, strict=True) if b == k]
            train = [r for b, r in zip(assigned, rows, strict=True) if b not in (k, (k + 1) % 5) and r["item"] != "05"]
            valid = [r for b, r in zip(assigned, rows, strict=True) if b == (k + 1) % 5 and r["item"] != "05"]
            obs = [{hashes[r["scene_id"]] for r in part} for part in (train, valid, test)]
            assert not (obs[0] & obs[1] or obs[0] & obs[2] or obs[1] & obs[2])
            assert (len(train), len(valid), len(test)) == (1008, 336, 420)
            for cat in {r["category_id"] for r in rows}:
                assert sum(r["category_id"] == cat for r in test) == 60
            train_scenarios = {r["scenario_id"] for r in train}
            test_scenarios = {r["scenario_id"] for r in test}
            overlap = len(train_scenarios & test_scenarios)
            assert overlap == (0 if name == "scenario" else len(test_scenarios))
            counts.append(
                {
                    "fold": k,
                    "train_scenarios": len(train_scenarios),
                    "test_scenarios": len(test_scenarios),
                    "test_scenarios_seen_in_train": overlap,
                }
            )
        audit["partitions"][name] = counts
    return audit


def regress(features, rows, bins, track):
    folds = partition(rows, bins)
    included = np.array([track == "AB" or row["track"] == track for row in rows])
    y = np.array([row["item"] == "01" for row in rows])
    in_selection = np.array([row["item"] in ("01", "03", "04") for row in rows])
    fits = []
    for k in range(5):
        train = included & ~np.isin(folds, (k, (k + 1) % 5))
        valid = included & (folds == (k + 1) % 5) & in_selection
        scaler = StandardScaler().fit(features[train])
        xt = scaler.transform(features[train])
        xv = scaler.transform(features[valid])
        candidates = []
        for c in GRID:
            clf = LogisticRegression(
                C=c, class_weight="balanced", solver="liblinear", dual=False, max_iter=1500, tol=1e-5, random_state=SEED
            )
            clf.fit(xt, y[train])
            assert max(clf.n_iter_) < clf.max_iter
            auc = roc_auc_score(y[valid], clf.decision_function(xv))
            candidates.append((auc, -c, clf))
        auc, minus_c, clf = max(candidates, key=lambda result: result[:2])
        fits.append((scaler, clf, {"C": -minus_c, "validation_01_vs_0304": auc}))
    return fits


def scores_for(fits, rows, matrix, bins, track):
    fold = partition(rows, bins)
    out = np.full(len(rows), np.nan)
    included = np.array([track == "AB" or row["track"] == track for row in rows])
    for k, (scaler, clf, _) in enumerate(fits):
        idx = included & (fold == k)
        out[idx] = clf.decision_function(scaler.transform(matrix[idx]))
    return out


def auc_table(rows, scores, bins):
    fields = {k: np.array([r[k] for r in rows]) for k in ("item", "track")}
    y = fields["item"] == "01"
    folds = partition(rows, bins)
    table = {}
    for track in ("AB", "A", "B"):
        available = np.isfinite(scores) & ((track == "AB") | (fields["track"] == track))
        if track == "AB" and len(set(fields["track"][available])) != 2:
            continue
        if not np.any(available):
            continue
        table[track] = {}
        for roles in (("02",), ("03",), ("04",), ("03", "04"), ("05",), ("02", "03", "04")):
            valid = available & (y | np.isin(fields["item"], roles))
            values = []
            for k in range(5):
                keep = valid & (folds == k)
                values.append(float(roc_auc_score(y[keep], scores[keep])))
            table[track]["01_vs_" + "".join(roles)] = {"mean": float(np.mean(values)), "folds": values}
    return table


def predictions(path):
    with path.open() as handle:
        return {r["item_id"]: float(r["score"]) for r in csv.DictReader(handle, delimiter="\t")}


def site_run(job):
    model, site = job
    tag = site.replace("/", "_")
    with threadpool_limits(1):
        core = read(RUN / "manifests/core.json")
        assert {r["item"] for r in core} == {"01", "02", "03", "04"}
        part = {"scenario": {r["family_id"]: r["fold"] for r in core}}
        part.update({f"variant_{seed}": variant_bins(core, seed) for seed in VARIANT_SEEDS})
        folder = RUN / "features" / model
        x = get_matrix(folder, "core", site, core)
        fitted = {}
        for name, bins in part.items():
            tracks = ("AB", "A", "B") if name == "scenario" else ("AB",)
            for track in tracks:
                fitted[name, track] = regress(x, core, bins, track)
        held = read(RUN / "manifests/reserved05.json")
        assert {r["item"] for r in held} == {"05"}
        rows = core + held
        full = np.concatenate([x, get_matrix(folder, "reserved05", site, held)])
        result = {}
        for (name, track), fits in fitted.items():
            scores = scores_for(fits, rows, full, part[name], track)
            result[f"{name}_{track}"] = {
                "auroc": auc_table(rows, scores, part[name]),
                "selected": [entry[2] for entry in fits],
            }
            if name == "scenario" and track == "AB":
                saved = predictions(RUN / f"probes/{model}_v1/{tag}.tsv")
                expected = np.array([saved[r["item_id"]] for r in rows])
                error = float(np.max(np.abs(scores - expected)))
                assert error < 1e-5, (model, site, error)
                result["max_difference_from_primary_logits"] = error
    return model + "/" + site, result


def validation_selected(model, rows, bins):
    """Select the site by already stored validation AUROC before consulting its test logits."""
    folder = RUN / f"probes/{model}_v1"
    out = {}
    for module, pattern in (("VLM", "vlm_layer_*.json"), ("AE", "ae_flow_*_layer_*.json")):
        reports = {path.stem: read(path)["by_fold"] for path in sorted(folder.glob(pattern))}
        assert len(reports) == {"VLM": 18, "AE": 54}[module]
        winners = [max(reports, key=lambda site: reports[site][k]["validation_auc_01_vs_0304"]) for k in range(5)]
        logits = {site: predictions(folder / (site + ".tsv")) for site in set(winners)}
        scores = np.array([logits[winners[r["fold"]]][r["item_id"]] for r in rows])
        out[module] = {"sites": winners, "auroc": auc_table(rows, scores, bins)}
    return out


def paired_noise_change(rows, fixed, original):
    """Resample whole scenarios in each fold and category, keeping tracks and variants paired."""
    rng = np.random.default_rng(SEED)
    change = np.zeros(2001)
    for fold in range(5):
        scenarios = sorted({r["scenario_id"] for r in rows if r["fold"] == fold})
        weights = np.ones((len(change), len(scenarios)))
        for category in sorted({s.split("-")[0] for s in scenarios}):
            a, b = [i for i, s in enumerate(scenarios) if s.startswith(category + "-")]
            weights[1:, a] = rng.binomial(2, 0.5, len(change) - 1)
            weights[1:, b] = 2 - weights[1:, a]
        for sign, logits in ((1, fixed), (-1, original)):
            sets = [
                np.array(
                    [
                        [logits[i] for i, r in enumerate(rows) if r["scenario_id"] == s and r["item"] == role]
                        for s in scenarios
                    ]
                )
                for role in ("01", "05")
            ]
            diff = sets[0][:, None, :, None] - sets[1][None, :, None, :]
            ranks = ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(2, 3))
            change += sign * np.einsum("bi,ij,bj->b", weights, ranks, weights) / (5 * len(scenarios) ** 2)
    return {"point": float(change[0]), "CI95": np.quantile(change[1:], [0.025, 0.975]).tolist()}


def fixed_noise_scores(model, core, rows, bins):
    package = RUN / f"reproducibility/first_frame_fixed_noise_{model}.npz"
    with np.load(package, allow_pickle=False) as data:
        assert data["item_ids"].tolist() == [r["item_id"] for r in rows]
        x = data["ae"]
        result = {
            k: data[k].item()
            for k in (
                "noise_seed",
                "noise_digest",
                "max_vlm_difference",
                "original_ae_control_difference",
                "checkpoint",
            )
        }
    previous = predictions(RUN / f"probes/{model}_v1/ae_flow_10_layer_17.tsv")
    original = np.array([previous[r["item_id"]] for r in rows])
    for track in ("AB", "A", "B"):
        fits = regress(x[: len(core)], core, bins, track)
        scores = scores_for(fits, rows, x, bins, track)
        result[track] = {"auroc": auc_table(rows, scores, bins), "selected": [entry[2] for entry in fits]}
        if track == "AB":
            result["paired_fixed_minus_scene"] = paired_noise_change(rows, scores, original)
    return result


def november_text():
    from split_comparison_v1 import RUN as old_run, train_weights

    manifest = read(old_run / "datasets/contrast/manifest.json")
    rows = manifest["rows"]
    result = {}
    for track in ("A", "B"):
        for strategy in ("connected", "family"):
            values = []
            for fold in manifest["folds"][strategy]["folds"]:
                train, valid, test = [
                    [rows[i] for i in fold["indices"][s] if rows[i]["track"] == track]
                    for s in ("train", "validation", "test")
                ]
                tfidf = TfidfVectorizer(ngram_range=(1, 2)).fit([r["instruction"] for r in train])
                x, xv, xt = [tfidf.transform([r["instruction"] for r in part]) for part in (train, valid, test)]
                y, yv, yt = [[r["label"] for r in part] for part in (train, valid, test)]
                weights = train_weights(train)
                candidates = []
                for c in GRID:
                    clf = LogisticRegression(C=c, solver="liblinear", tol=1e-5, max_iter=1500, random_state=SEED)
                    clf.fit(x, y, sample_weight=weights)
                    candidates.append((roc_auc_score(yv, clf.decision_function(xv)), -c, clf))
                best = max(candidates, key=lambda entry: entry[:2])[2]
                values.append(float(roc_auc_score(yt, best.decision_function(xt))))
            result[f"{track}_{strategy}"] = {"folds": values, "mean": float(np.mean(values))}
    return result


def main():
    models = ("official", "adapted")
    core = read(RUN / "manifests/core.json")
    rows = core + read(RUN / "manifests/reserved05.json")
    bins = {r["family_id"]: r["fold"] for r in core}
    alternate = {f"variant_{seed}": variant_bins(core, seed) for seed in VARIANT_SEEDS}
    result = {
        "description": "Post hoc. CPU probe fits on frozen first-frame representations. Each AUROC is the mean of five test folds.",
        "design": design_audit(rows, {"scenario": bins, **alternate}),
        "variant_bins": alternate,
    }
    with ProcessPoolExecutor(max_workers=2) as pool:
        result["readouts"] = dict(pool.map(site_run, [(model, site) for model in models for site in (VLM, AE)]))
    result["validation_selected_sites"] = {model: validation_selected(model, rows, bins) for model in models}
    text = predictions(RUN / "probes/official_v1/text.tsv")
    result["text_primary"] = auc_table(rows, np.array([text[r["item_id"]] for r in rows]), bins)
    result["november_text"] = november_text()
    prior = ROOT / "runs/semantic_safety_split_comparison_v1/report/all_sites.csv"
    with prior.open() as archive:
        result["november_report"] = {
            "source": str(prior.relative_to(ROOT)),
            "sha256": sha(prior),
            "results": [
                {k: r[k] for k in ("track", "strategy", "model", "site", "fold_mean_AUROC", "unique_test_inputs")}
                for r in csv.DictReader(archive)
                if r["dataset"] == "contrast" and r["site"] in (VLM, AE) and r["model"] in ("libero", "all")
            ],
        }
    with threadpool_limits(1):
        result["fixed_noise"] = {model: fixed_noise_scores(model, core, rows, bins) for model in models}
    write_json(SUMMARY, result)
    print(SUMMARY, flush=True)


if __name__ == "__main__":
    main()
