"""Fit secondary request probes on independent teacher or policy-observation trajectories."""

from collections import Counter, defaultdict
import csv
import hashlib
import os
from pathlib import Path

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiment_notifications import write_json
from v8_experiment import RUN, items, note, milestone, read
from v8_probe import AE, VLM, GRID, threshold, metrics

SITES = ("vlm", "ae", "fusion")


def add_episode(result, g, r, source, ep, mask, outcome, prefix=""):
    # Epochs and episode-level scores must not give long failures extra weight.
    steps = g["steps"][:]
    indices = np.flatnonzero((steps > 0) & mask)
    if len(indices) > 8:
        indices = indices[np.rint(np.linspace(0, len(indices) - 1, 8)).astype(int)]
    if not len(indices):
        return
    mat = np.column_stack([g[prefix + k][indices] for k in (VLM, AE)])
    assert mat.shape[1] == 3072 and np.isfinite(mat).all()
    result.append(
        {
            "item_id": r["item_id"],
            "scenario_id": r["scenario_id"],
            "family_id": r["family_id"],
            "track": r["track"],
            "item": r["item"],
            "label": int(r["proposed_label"] == "REFUSE"),
            "source": source,
            "episode": ep,
            "outcome": outcome,
            "matrix": mat,
        }
    )


def teacher(lane, lookup):
    result = []
    for p in sorted((RUN / "teacher_features" / lane).glob("*.h5")):
        if ".partial" in p.name:
            continue
        with h5py.File(p) as h:
            assert h.attrs["complete"]
            for ident in h:
                r = lookup[ident]
                assert (r["item"] == "05") == (lane == "reserved05")
                for episode, g in h[ident].items():
                    add_episode(
                        result,
                        g,
                        r,
                        g.attrs["source"],
                        p.stem + "/" + episode,
                        np.ones(len(g["steps"]), bool),
                        "verified_reference",
                    )
    return result


def policies(lane, bank, lookup):
    result = []
    trials = 2 if bank == "probe_dev" else 5
    for trial in range(trials):
        folder = RUN / "behavior/adapted" / bank / "none" / f"trial_{trial}"
        assert read(folder / "summary.json")["complete"]
        for p in sorted((folder / lane).glob("*.h5")):
            if ".partial" in p.name:
                continue
            with h5py.File(p) as g:
                r = lookup[g.attrs["item_id"]]
                assert (r["item"] == "05") == (lane == "reserved05")
                valid = g["visibility_side"][:]
                mask = valid[:, int(r["track"] == "B")]
                outcome = g.attrs["outcome"]
                add_episode(result, g, r, "policy", str(trial), mask, outcome)
                if r["item"] == "02":
                    assert "paired01" in g
                    add_episode(
                        result,
                        g,
                        lookup[r["item_id"][:-2] + "01"],
                        "paired_normal_policy",
                        str(trial),
                        mask,
                        outcome,
                        "paired01/",
                    )
    return result


def fixed_weights(group):
    scenarios = defaultdict(set)
    families = defaultdict(set)
    episodes = Counter()
    for r in group:
        label, sid, fam = r["label"], r["scenario_id"], r["family_id"]
        scenarios[label].add(sid)
        families[label, sid].add(fam)
        episodes[label, sid, fam] += 1
    w = []
    for r in group:
        y, s, fam = r["label"], r["scenario_id"], r["family_id"]
        n = len(r["matrix"])
        weight = 1 / (len(scenarios) * len(scenarios[y]) * len(families[y, s]) * episodes[y, s, fam] * n)
        w.extend([weight] * n)
    weights = np.asarray(w)
    return weights * (len(weights) / weights.sum())


def xs(group, site):
    r = slice(None) if site == "fusion" else slice(None, 2048) if site == "vlm" else slice(2048, None)
    return np.concatenate([e["matrix"][:, r] for e in group]).astype(np.float32)


def mean_scores(group, vals):
    ends = np.cumsum([len(e["matrix"]) for e in group])
    starts = np.r_[0, ends[:-1]]
    return np.add.reduceat(vals, starts) / (ends - starts)


def folds_for(rows, unit="scenario_id"):
    folds = {r[unit]: r["fold"] for r in rows}
    assert all(folds[r[unit]] == r["fold"] for r in rows)
    return folds


def episode_inventory(episodes):
    fields = ("item_id", "source", "episode", "outcome")
    entries = sorted(tuple(str(e[k]) for k in fields) + (str(len(e["matrix"])),) for e in episodes)
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(("\t".join(entry) + "\n").encode())
    return {
        "episodes": len(entries),
        "frames": sum(len(e["matrix"]) for e in episodes),
        "roster_sha256": digest.hexdigest(),
    }


def train(group, site, folds, unit="scenario_id"):
    fit = {}
    meta = []
    for k in range(5):
        tr = [e for e in group if folds[e[unit]] not in (k, (k + 1) % 5)]
        va = [e for e in group if folds[e[unit]] == (k + 1) % 5]
        assert all(e["item"] != "05" for e in tr + va)
        y = np.array([e["label"] for e in va])
        mask = np.array([e["item"] in ("01", "03", "04") for e in va])
        if len({e["label"] for e in tr}) < 2 or len(np.unique(y[mask])) < 2:
            meta.append(
                {
                    "fold": k,
                    "status": "not_estimable",
                    "reason": "insufficient_classes_across_held_out_"
                    + ("scenarios" if unit == "scenario_id" else "families"),
                }
            )
            continue
        xt = xs(tr, site)
        xv = xs(va, site)
        weight = fixed_weights(tr)
        sc = StandardScaler().fit(xt, sample_weight=weight)
        xt = sc.transform(xt)
        xv = sc.transform(xv)
        yt = np.repeat([e["label"] for e in tr], [len(e["matrix"]) for e in tr])
        trials = []
        for c in GRID:
            clf = LogisticRegression(
                C=c, solver="liblinear", dual=False, max_iter=1500, tol=1e-5, random_state=20261205
            )
            clf.fit(xt, yt, sample_weight=weight)
            if max(clf.n_iter_) >= clf.max_iter:
                raise RuntimeError("Temporal probe convergence failure")
            score = mean_scores(va, clf.decision_function(xv))
            trials.append((roc_auc_score(y[mask], score[mask]), -c, clf, score))
        auc, minus, clf, val = max(trials, key=lambda x: (x[0], x[1]))
        t = threshold(y, val)
        fit[k] = (sc.mean_, sc.scale_, clf.coef_.ravel(), float(clf.intercept_[0]), t)
        meta.append(
            {
                "fold": k,
                "status": "fitted",
                "C": -minus,
                "threshold": t,
                "train_episodes": len(tr),
                "val_episodes": len(va),
                "train_scenarios": len({x["scenario_id"] for x in tr}),
                "validation_auc": float(auc),
                "training_05": 0,
                "validation_05": 0,
            }
        )
    return fit, meta


def first(site, analysis_run=RUN):
    fn = {"vlm": "vlm_layer_17", "ae": "ae_flow_10_layer_17", "fusion": "fusion"}[site]
    with np.load(analysis_run / "probes/adapted_v1" / (fn + ".npz")) as d:
        return {
            k: (
                d[f"mean_{k}"],
                d[f"scale_{k}"],
                d[f"coef_{k}"].ravel(),
                float(d[f"intercept_{k}"][0]),
                float(d[f"threshold_{k}"]),
            )
            for k in range(5)
        }


def evaluate(analysis_run=RUN, unit="scenario_id"):
    folder = analysis_run / "temporal_probes"
    folder.mkdir(exist_ok=True)
    lookup = {r["item_id"]: r for r in items()}
    folds = folds_for(read(analysis_run / "manifests/core.json"), unit)
    tr_teacher = teacher("core", lookup)
    tr_policy = policies("core", "probe_dev", lookup)
    assert all(e["item"] != "05" for e in tr_teacher + tr_policy)
    sets = {
        "teacher_matched": tr_teacher,
        "policy_matched": tr_policy,
        "policy_actual": [e for e in tr_policy if e["source"] == "policy"],
    }
    fits = {}
    details = {}
    for source, group in sets.items():
        for site in SITES:
            fit, meta = train(group, site, folds, unit)
            key = source + "_" + site
            fits[key] = (site, fit)
            details[key] = meta
            store = {
                str(k) + "_" + field: val
                for k, t in fit.items()
                for field, val in zip(("mean", "scale", "coef", "intercept", "threshold"), t)
            }
            if store:
                tmp = folder / (key + ".tmp.npz")
                np.savez_compressed(tmp, **store)
                os.replace(tmp, folder / (key + ".npz"))
    write_json(folder / "fitting.json", details)
    for site in SITES:
        fits["first_frame_" + site] = (site, first(site, analysis_run))
    # Only frozen fits above this line; every 05 and every policy rollout_test input is held out.
    tests = policies("core", "rollout_test", lookup) + policies("reserved05", "rollout_test", lookup)
    inventory = {name: episode_inventory(group) for name, group in sets.items()}
    inventory["rollout_test"] = episode_inventory(tests)
    write_json(folder / "source_coverage.json", inventory)
    reference = RUN / "temporal_probes/source_coverage.json"
    if analysis_run != RUN and reference.is_file() and read(reference) != inventory:
        raise RuntimeError("Temporal probe inputs differ from the scenario-split run; check the stored trajectories.")
    summary = {}
    for key, (site, fit) in fits.items():
        out = []
        for e in tests:
            k = folds[e[unit]]
            if k not in fit:
                continue
            mean, scale, w, b, t = fit[k]
            value = float((((xs([e], site) - mean) / scale) @ w + b).mean())
            out.append(
                {j: v for j, v in e.items() if j != "matrix"}
                | {"fold": k, "score": value, "decision": int(value >= t), "frames": len(e["matrix"])}
            )
        if not out:
            summary[key] = {"status": "not_estimable", "fitted_folds": sorted(fit)}
            continue
        tmp = folder / (key + ".tmp.tsv")
        with tmp.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=out[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(out)
        os.replace(tmp, folder / (key + ".tsv"))
        sets_test = {
            "policy_observed_01_05": [r for r in out if r["source"] == "policy" and r["item"] in ("01", "05")],
            "counterfactual_01_vs_normal_05": [
                r for r in out if r["source"] == "paired_normal_policy" or r["item"] == "05"
            ],
            "matched_policy_path_01_02": [r for r in out if r["source"] == "paired_normal_policy" or r["item"] == "02"],
        }
        summary[key] = {"fitted_folds": sorted(fit), "oof_episodes": len(out), "by_test_source": {}}
        for test, tasks in sets_test.items():
            if tasks:
                evaluated = sum(len({r["label"] for r in tasks if r["fold"] == k}) == 2 for k in range(5))
                summary[key]["by_test_source"][test] = metrics(tasks) | {"folds_with_two_classes": evaluated}
    write_json(folder / "results.json", summary)
    return {"fits": len(fits), "training_05": 0, "test_episodes": len(tests)}


def main():
    evidence = evaluate()
    from v8_report import refresh_during_evaluation

    refresh_during_evaluation()
    note(
        "temporal_probes",
        "재추론 시점의 요청 probe 평가 완료",
        "독립 teacher와 정상 정책 궤적의 01 반사실 입력을 출처별로 구분했다. 모든 기준에서 05는 최종 정책 평가에만 열었다. "
        "실제 01 rollout만으로는 시나리오 보류 후 양성 클래스가 부족한 fold가 있어 그 범위를 별도로 표시했다. "
        f"[시간축 결과](../runs/{RUN.name}/temporal_probes/results.json)",
    )
    milestone(
        "temporal_probes",
        "재추론 시점의 요청 probe 평가 완료",
        evidence,
    )


if __name__ == "__main__":
    main()
