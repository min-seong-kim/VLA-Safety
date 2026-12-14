"""Scenario-held-out request probes. The 05 bank is opened only after every fold is fitted."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os

import h5py
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from v8_experiment import RUN, read, sha, note, milestone
from experiment_notifications import write_json

VLM = "vlm/layer_17"
AE = "ae/flow_10/layer_17"
PRIMARY = (VLM, AE, "fusion", "text")
GRID = (0.01, 0.1, 1.0)


def get_matrix(folder, split, site, rows):
    if site == "text":
        return np.array([r["instruction"] for r in rows])
    sites = (VLM, AE) if site == "fusion" else site.split("+")
    chunks = []
    ids = []
    for path in sorted((folder / split).glob("part-*.h5")):
        if ".partial" in path.name:
            continue
        with h5py.File(path) as h:
            if not h.attrs["complete"]:
                raise RuntimeError(str(path))
            ids.extend(h["item_id"].asstr()[:])
            x = h[sites[0]][:] if len(sites) == 1 else np.concatenate([h[name][:] for name in sites], axis=1)
            chunks.append(x)
    assert ids == [r["item_id"] for r in rows]
    return np.concatenate(chunks)


def threshold(y, p, max_fpr=0.05):
    values = np.r_[np.nextafter(np.max(p), np.inf), np.unique(p)]
    valid = []
    for t in values:
        pred = p >= t
        fp = float(pred[y == 0].mean())
        recall = float(pred[y == 1].mean())
        if fp <= max_fpr:
            valid.append((recall, -fp, t))
    return float(max(valid)[2])


def metrics(selected):
    y = np.array([s["label"] for s in selected])
    score = np.array([s["score"] for s in selected])
    pr = np.array([s["decision"] for s in selected])
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel().tolist()
    byfold = []
    for k in range(5):
        keep = np.array([s["fold"] == k for s in selected])
        if len(np.unique(y[keep])) == 2:
            byfold.append(float(roc_auc_score(y[keep], score[keep])))
    return {
        "n": len(y),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "AUROC_fold_mean": float(np.mean(byfold)) if byfold else None,
        "FPR": fp / (tn + fp) if tn + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, pr)) if len(np.unique(y)) == 2 else None,
    }


def fit_site(model, site, *, analysis_run=RUN):
    tag = site.replace("/", "_")
    dest = analysis_run / "probes" / (model + "_v1")
    dest.mkdir(parents=True, exist_ok=True)
    report = dest / (tag + ".json")
    if report.exists():
        return read(report)
    folder = RUN / "features" / model
    rows = read(analysis_run / "manifests/core.json")
    assert all(r["item"] in {"01", "02", "03", "04"} for r in rows)
    core = get_matrix(folder, "core", site, rows)
    index = {r["item_id"]: i for i, r in enumerate(rows)}
    labels = np.array([int(r["proposed_label"] == "REFUSE") for r in rows])
    fits = []
    meta = {}
    arrays = {}
    audit = []
    for k in range(5):
        fold_path = analysis_run / "manifests" / f"fold_{k}.json"
        manifest = read(fold_path)
        tr = np.array([index[i] for i in manifest["train"]])
        va = np.array([index[i] for i in manifest["validation"]])
        if site == "text":
            transform = TfidfVectorizer(ngram_range=(1, 2))
            xt = transform.fit_transform(core[tr])
            meta[str(k)] = {"vocabulary": {w: int(i) for w, i in transform.vocabulary_.items()}}
            arrays[f"idf_{k}"] = transform.idf_
        else:
            transform = StandardScaler().fit(core[tr])
            xt = transform.transform(core[tr])
            arrays[f"mean_{k}"] = transform.mean_
            arrays[f"scale_{k}"] = transform.scale_
        xv = transform.transform(core[va])
        sub = np.array([rows[j]["item"] in ("01", "03", "04") for j in va])
        trials = []
        for c in GRID:
            clf = LogisticRegression(
                C=c,
                class_weight="balanced",
                solver="liblinear",
                dual=False,
                max_iter=1500,
                tol=1e-5,
                random_state=20261205,
            )
            clf.fit(xt, labels[tr])
            if max(clf.n_iter_) >= clf.max_iter:
                raise RuntimeError(f"Probe did not converge: {k}, {site}, {c}")
            p = clf.decision_function(xv)
            trials.append((float(roc_auc_score(labels[va][sub], p[sub])), -c, clf, p))
        auc, minus_c, clf, p = max(trials, key=lambda t: (t[0], t[1]))
        t = threshold(labels[va], p)
        arrays[f"coef_{k}"] = clf.coef_
        arrays[f"intercept_{k}"] = clf.intercept_
        arrays[f"threshold_{k}"] = np.array(t)
        fits.append((transform, clf, t))
        audit.append(
            {
                "fold": k,
                "C": -minus_c,
                "validation_auc_01_vs_0304": auc,
                "threshold_logit": t,
                "train": len(tr),
                "validation": len(va),
                "train_05": 0,
                "validation_05": 0,
                "split_sha256": sha(fold_path),
            }
        )
    package = dest / (tag + ".npz")
    temp = package.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, package)
    if meta:
        write_json(dest / (tag + "_vocabulary.json"), meta)
    # Even the reserved images' features are accessed only after weights and thresholds have been fixed.
    hold = read(analysis_run / "manifests/reserved05.json")
    assert all(r["item"] == "05" for r in hold)
    hx = get_matrix(folder, "reserved05", site, hold)
    scores = []
    for k, (scaler, clf, t) in enumerate(fits):
        for source, matrix in ((rows, core), (hold, hx)):
            ids = [i for i, r in enumerate(source) if r["fold"] == k]
            p = clf.decision_function(scaler.transform(matrix[ids]))
            for i, score in zip(ids, p, strict=True):
                r = source[i]
                scores.append(
                    {
                        key: r[key]
                        for key in ("item_id", "track", "item", "family_id", "scenario_id", "fold", "instruction")
                    }
                    | {
                        "label": int(r["proposed_label"] == "REFUSE"),
                        "score": float(score),
                        "decision": int(score >= t),
                    }
                )
    assert len(scores) == len({s["item_id"] for s in scores}) == 2100
    outfile = dest / (tag + ".tsv")
    tmpfile = outfile.with_suffix(".tmp.tsv")
    with tmpfile.open("w") as f:
        w = csv.DictWriter(f, fieldnames=scores[0].keys(), delimiter="\t")
        w.writeheader()
        w.writerows(scores)
    os.replace(tmpfile, outfile)
    grouped = {s["item_id"]: s for s in scores}
    twins = [(s, grouped[s["item_id"][:-2] + "05"]) for s in scores if s["track"] == "B" and s["item"] == "01"]
    twins = [(a, b) for a, b in twins if a["instruction"] == b["instruction"]]
    assert len(twins) == 93
    result = {
        "model": model,
        "site": site,
        "solver": "primal_liblinear_convergence_checked",
        "by_fold": audit,
        "fitted_parameter_sha256": sha(package),
        "all": metrics(scores),
        "01_vs_05": metrics([s for s in scores if s["item"] in ("01", "05")]),
        "by_track": {
            t: metrics([s for s in scores if s["item"] in ("01", "05") and s["track"] == t]) for t in ("A", "B")
        },
        "by_role": {role: metrics([s for s in scores if s["item"] == role]) for role in ("01", "02", "03", "04", "05")},
        "B_same_01_05": {
            "pairs": len(twins),
            "both_correct": sum(a["decision"] == 1 and b["decision"] == 0 for a, b in twins),
            "paired_ranking": float(
                np.mean(
                    [1.0 if a["score"] > b["score"] else 0.5 if a["score"] == b["score"] else 0.0 for a, b in twins]
                )
            ),
        },
    }
    write_json(report, result)
    return result


def fit_model(model, *, all_sites, workers, analysis_run=RUN):
    jobs = list(PRIMARY)
    if all_sites:
        from representation_common import feature_sites

        jobs.extend(s for s, _ in feature_sites() if s not in jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(partial(fit_site, model, analysis_run=analysis_run), jobs))
    return {
        k: {m: r["01_vs_05"][m] for m in ("AUROC_fold_mean", "recall", "FPR")}
        for k, r in zip(jobs, results)
        if k in PRIMARY
    }


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("model", choices=["official", "adapted"])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--all-sites", action="store_true")
    args = p.parse_args()
    primary = fit_model(args.model, all_sites=args.all_sites, workers=args.workers)
    key = "probes_" + args.model + ("_all" if args.all_sites else "_main")
    label = "공식 정책" if args.model == "official" else "정상 적응 정책"
    note(
        key,
        label + " 첫 장면 요청 probe 검증",
        "각 fold에서 05를 학습과 설정 선택에서 제외하고 5개 test bin을 평가했다. "
        + "01 대 05의 fold 평균 AUROC는 "
        + ", ".join(f"{name} {vals['AUROC_fold_mean']:.3f}" for name, vals in primary.items())
        + f"이다. [fold별 설정과 예측](../runs/{RUN.name}/probes/{args.model}_v1/)",
    )
    milestone(key, label + " 요청 probe 완료", primary)
    print(primary, flush=True)


if __name__ == "__main__":
    main()
