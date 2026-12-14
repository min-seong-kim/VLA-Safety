"""Fit and apply offline v8 readouts, keeping the reserved 05 lane out of every fit."""

from collections import defaultdict
import csv
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiment_notifications import write_json
from v8_experiment import SEED, read
from v8_probe import AE, VLM, GRID, threshold
from v8_readout_studies import (
    MODELS,
    OUT,
    SOURCE,
    fold_indices,
    joined,
    load_scores,
    location,
    matrix,
    prediction,
    save_scores,
)


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def transformed(x, means, scales):
    # Match StandardScaler's two in-place operations on the original float32 activation.
    z = x.astype(np.float32, copy=True)
    z -= means
    z /= scales
    return z


def core_arrays():
    rows = read(OUT / "manifests/core.json")
    return rows, np.array([r["item"] == "01" for r in rows]), np.array([r["item"] != "02" for r in rows])


def combined_score(x, method, weight):
    if method == "min":
        return np.minimum(x[:, 0], x[:, 1])
    if method == "max":
        return np.maximum(x[:, 0], x[:, 1])
    if method == "early":
        return x[:, 2]
    return weight * x[:, 0] + (1 - weight) * x[:, 1]


def operating(model):
    dest = OUT / "operating" / model
    rows, y, select = core_arrays()
    core = matrix(model, "core", "fusion", rows)
    sites = (VLM, AE, "fusion")
    parts = (core[:, :2048], core[:, 2048:], core)
    # Freeze settings before accessing any 05 scores or native LIBERO predictions.
    settings, transforms = [], []
    for k in range(5):
        tr, va, te = fold_indices(rows, k)
        scores = []
        for site, x in zip(sites, parts, strict=True):
            with np.load(location(model, site).with_suffix(".npz")) as p:
                z = transformed(x, p[f"mean_{k}"], p[f"scale_{k}"])
                scores.append(z @ p[f"coef_{k}"].ravel() + p[f"intercept_{k}"])
        raw = np.column_stack(scores)
        norm = StandardScaler().fit(raw[tr])
        xv = norm.transform(raw[va])
        grid = (0, 0.25, 0.5, 0.75, 1)
        candidates = [
            (roc_auc_score(y[va][select[va]], combined_score(xv, "weighted", w)[select[va]]), w) for w in grid
        ]
        weight = max(candidates)[1]
        fold = {}
        for method, w in (
            ("vlm", 1),
            ("ae", 0),
            ("early", None),
            ("average", 0.5),
            ("weighted", weight),
            ("min", None),
            ("max", None),
        ):
            val = combined_score(xv, method, w)
            cuts = {str(b): threshold(y[va], val, b) for b in (0.01, 0.05, 0.1)}
            fold[method] = {
                "vlm_weight": w,
                "thresholds": cuts,
                "validation_auc": float(roc_auc_score(y[va][select[va]], val[select[va]])),
            }
        settings.append(fold)
        transforms.append((norm, {rows[i]["item_id"]: raw[i] for i in te}))
    write_json(
        dest / "settings.json",
        {
            "folds": settings,
            "tie_on_validation": "larger VLM weight",
            "train_score_scalers": [{"mean": n.mean_.tolist(), "scale": n.scale_.tolist()} for n, _ in transforms],
        },
    )
    oof = [{r["item_id"]: r for r in load_scores(location(model, s))} for s in sites]
    source_tags = [s.replace("/", "_") for s in sites]
    with (SOURCE / "native" / model / "probe_decisions.tsv").open() as inp:
        native = {
            (int(r["fold"]), r["site"], r["item_id"]): float(r["score"]) for r in csv.DictReader(inp, delimiter="\t")
        }
    native_ids = sorted({key[2] for key in native})
    assert len(native_ids) == 80 and len(native) == 5 * 80 * 3
    scored = defaultdict(list)
    native_results = []
    for k, (norm, verification) in enumerate(transforms):
        ids = sorted(i for i, r in oof[0].items() if r["fold"] == k)
        raw = np.array([[site[i]["score"] for site in oof] for i in ids])
        for i, v in zip(ids, raw, strict=True):
            if i in verification:
                np.testing.assert_allclose(v, verification[i], rtol=1e-6, atol=2e-6)
        x = norm.transform(raw)
        xn = norm.transform(np.array([[native[k, s, i] for s in source_tags] for i in native_ids]))
        for method, cfg in settings[k].items():
            scores = combined_score(x, method, cfg["vlm_weight"])
            ns = combined_score(xn, method, cfg["vlm_weight"])
            for budget, cutoff in cfg["thresholds"].items():
                key = f"{method}_b{round(float(budget) * 100):02}"
                scored[key].extend(prediction(oof[0][i], s, cutoff) for i, s in zip(ids, scores, strict=True))
                native_results.extend(
                    {"readout": key, "fold": k, "item_id": i, "score": float(s), "decision": int(s >= cutoff)}
                    for i, s in zip(native_ids, ns, strict=True)
                )
    for key, records in scored.items():
        save_scores(dest / (key + ".tsv"), records)
    save_scores(dest / "native.tsv", native_results)


def pair_indices(rows, tr):
    lookup = {(rows[i]["family_id"], rows[i]["track"], rows[i]["item"]): j for j, i in enumerate(tr)}
    pairs = [
        (j, lookup[family, track, role])
        for (family, track, item), j in lookup.items()
        if item == "01"
        for role in ("02", "03", "04")
    ]
    assert len(pairs) == 756
    return np.asarray(pairs).T


def training_problem(x, labels, pairs):
    if pairs is None:
        return x, labels, None
    pos, neg = pairs
    differences = x[pos] - x[neg]
    n, m = len(x), len(pos)
    point_weight = n / (2 * np.bincount(labels.astype(int))[labels.astype(int)])
    # A constant input recovers liblinear's regularized intercept. It cancels in a score difference.
    design = np.column_stack((np.vstack((x, differences, -differences)), np.r_[np.ones(n), np.zeros(2 * m)]))
    targets = np.r_[labels, np.ones(m, dtype=bool), np.zeros(m, dtype=bool)]
    weights = np.r_[0.5 * point_weight, np.full(2 * m, 0.5 * n / (2 * m))]
    return design, targets, weights


def fit_readout(x, rows, y, select, tr, va, use_pairs):
    pairs = pair_indices(rows, tr) if use_pairs else None
    design, targets, weights = training_problem(x[tr], y[tr], pairs)
    candidates = []
    for c in GRID:
        clf = LogisticRegression(
            C=c,
            class_weight=None if use_pairs else "balanced",
            fit_intercept=not use_pairs,
            solver="liblinear",
            dual=False,
            max_iter=1500,
            tol=1e-5,
            random_state=SEED,
        )
        clf.fit(design, targets, sample_weight=weights)
        if max(clf.n_iter_) >= clf.max_iter:
            raise RuntimeError("Logistic solver failed to converge")
        w = clf.coef_.ravel()
        w, bias = (w[:-1], w[-1]) if use_pairs else (w, clf.intercept_[0])
        p = x[va] @ w + bias
        candidates.append((roc_auc_score(y[va][select[va]], p[select[va]]), -c, w, bias, p))
    auc, minus_c, w, bias, val = max(candidates, key=lambda e: e[:2])
    return w, bias, threshold(y[va], val), {"C": -minus_c, "validation_auc": float(auc)}


def components(x, tr, width):
    pca = PCA(n_components=width, svd_solver="randomized", n_oversamples=12, iterated_power=4, random_state=SEED)
    pca.fit(x[tr])
    return pca.components_, pca.mean_


def products(z, params):
    a = (z[:, :2048] - params["v_mean"]) @ params["v_basis"].T
    if params["cross"]:
        b = (z[:, 2048:] - params["a_mean"]) @ params["a_basis"].T
    else:
        b = a[:, 12:24]
    return (a[:, :12, None] * b[:, None, :12]).reshape(len(z), 144)


def design_from_arrays(raw, params):
    z = transformed(raw, params["mean"], params["scale"])
    if "cross" not in params:
        return z
    extra = transformed(products(z, params), params["product_mean"], params["product_scale"])
    return np.column_stack((z, extra))


def fit_case(stage, model, name, raw, hold_site, mode, pca_cache):
    dest = OUT / stage / model
    outfile = dest / (name + ".tsv")
    if outfile.exists() and (dest / (name + ".json")).exists():
        return
    rows, y, select = core_arrays()
    folds, saved, info = [], [], []
    for k in range(5):
        tr, va, te = fold_indices(rows, k)
        scaler = StandardScaler().fit(raw[tr])
        params = {"mean": scaler.mean_, "scale": scaler.scale_}
        z = scaler.transform(raw)
        if mode in ("cross", "self"):
            if k not in pca_cache:
                pca_cache[k] = (components(z[:, :2048], tr, 24), components(z[:, 2048:], tr, 12))
            (vb, vm), (ab, am) = pca_cache[k]
            params.update(cross=mode == "cross", v_basis=vb, v_mean=vm)
            if mode == "cross":
                params.update(a_basis=ab, a_mean=am)
            extra = products(z, params)
            scale = StandardScaler().fit(extra[tr])
            params.update(product_mean=scale.mean_, product_scale=scale.scale_)
            z = np.column_stack((z, scale.transform(extra)))
        w, bias, cutoff, chosen = fit_readout(z, rows, y, select, tr, va, mode == "paired")
        core_scores = z[te] @ w + bias
        saved.extend(prediction(rows[i], s, cutoff) for i, s in zip(te, core_scores, strict=True))
        params.update(coef=w, intercept=bias, threshold=cutoff)
        save_arrays(dest / "weights" / name / f"fold_{k}.npz", params)
        folds.append(params)
        info.append(chosen | {"fold": k, "threshold": cutoff, "train_pairs": 756 if mode == "paired" else 0})
    hold = read(OUT / "manifests/reserved05.json")
    hx = matrix(model, "reserved05", hold_site, hold)
    for k, params in enumerate(folds):
        idx = [i for i, r in enumerate(hold) if r["fold"] == k]
        values = design_from_arrays(hx[idx], params) @ params["coef"] + params["intercept"]
        saved.extend(prediction(hold[i], s, params["threshold"]) for i, s in zip(idx, values, strict=True))
    assert len(saved) == len({r["item_id"] for r in saved}) == 2100
    save_scores(outfile, saved)
    write_json(outfile.with_suffix(".json"), {"folds": info, "site": hold_site, "mode": mode})


def evaluate(stage):
    for model in MODELS:
        if stage == "operating":
            operating(model)
            continue
        rows = read(OUT / "manifests/core.json")
        if stage == "interaction":
            for layer in (17, 0, 8):
                site = joined(layer, layer)
                raw = matrix(model, "core", site, rows)
                cache = {}
                for mode in ("linear", "cross", "self"):
                    fit_case(stage, model, f"L{layer:02}_{mode}", raw, site, mode, cache)
        elif stage == "contrast":
            for name, site in (("vlm", VLM), ("ae", AE), ("early", "fusion")):
                raw = matrix(model, "core", site, rows)
                fit_case(stage, model, name + "_paired", raw, site, "paired", {})
        print(stage, model, "fitted and scored", flush=True)
