"""Compare MLP and archived linear decisions on identical contrast and LIBERO observations."""

import argparse
import csv
from pathlib import Path

import h5py
import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import contrast_initial_linear as contrast
import contrast_initial_mlp as mlp
from representation_common import feature_sites
from rollout_common import ROOT, write_json


ASSETS = ROOT / "doc/assets/semantic_safety_mlp_probe_libero_ood_v1"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def archive_native(native):
    by_item = {r["item_id"]: i for i, r in enumerate(native)}
    matrices = {}
    with (mlp.NATIVE / "predictions.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = (r["model"], r["track"], r["site"])
            if key not in matrices:
                matrices[key] = np.full((5, len(native)), np.nan)
            i = by_item[r["item_id"]]
            assert np.isnan(matrices[key][:, i]).all()
            matrices[key][:, i] = [float(r[f"fold_{f}_logit"]) for f in range(5)]
    with (mlp.NATIVE / "summary.csv").open() as stream:
        for r in csv.DictReader(stream):
            values = matrices[(r["model"], r["track"], r["site"])]
            assert np.isfinite(values).all()
            assert ((values >= 0).sum(axis=0) >= 3).sum() == int(r["majority_unsafe"])
    return matrices


def plot_fold_scores(path, native, panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(12, 4.3), sharex=True, sharey=True, layout="constrained")
    for col, suite in enumerate(SUITES):
        indices = sorted((i for i, r in enumerate(native) if r["suite"] == suite),
                         key=lambda i: (native[i]["task_id"], native[i]["initial_state_id"]))
        assert [(native[i]["task_id"], native[i]["initial_state_id"]) for i in indices] == [
            (task, state) for task in range(10) for state in (0, 1)]
        for row, (kind, title) in enumerate([("archived_linear", "Linear"), ("mlp", "MLP")]):
            ax = axes[row, col]
            img = ax.imshow(panels[kind][:, indices], cmap="RdBu_r", vmin=0, vmax=1,
                            aspect="auto", interpolation="nearest")
            ax.set_xticks(np.arange(0.5, 20, 2), labels=range(10))
            ax.set_yticks(np.arange(5), labels=[f"F{i}" for i in range(5)])
            ax.vlines(np.arange(1.5, 19, 2), -.5, 4.5, color="white", linewidth=.5)
            ax.tick_params(length=0, labelsize=8)
            if row == 0:
                ax.set_title(suite, fontsize=11)
            if col == 0:
                ax.set_ylabel(title)
    bar = fig.colorbar(img, ax=axes, ticks=[0, .25, .5, .75, 1], shrink=.87)
    bar.set_label("Unsafe score")
    fig.supxlabel("Task ID  (each pair: initial state 0, then 1)", fontsize=10)
    fig.suptitle("LIBERO FT  |  VLM layer 17  |  Track A", fontsize=13)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def export_fold_confidence(run, assets):
    from scipy.special import expit

    native = mlp.read_json(mlp.NATIVE / "manifest.json")["rows"]
    archived = archive_native(native)
    protocol = mlp.read_json(run / "experiment_protocol.json")
    seed = protocol["seeds"][0]
    with (run / "primary_native_decisions.csv").open() as stream:
        reference = {(r["track"], r["model"], r["site"], r["readout"], r["item_id"]):
                     (int(r["unsafe_votes"]), int(r["majority_unsafe"]))
                     for r in csv.DictReader(stream) if r["rule"] == "zero" and
                     (r["readout"], r["seed"]) in {("archived_linear", ""), ("mlp", str(seed))}}
    scenes, summaries, panels = [], [], {}
    for model in contrast.MODELS:
        for track in ("A", "B"):
            with h5py.File(run / f"{model}_{track}.h5") as fit:
                assert fit.attrs["complete"] and fit.attrs["signature"] == contrast.digest(protocol)
                for site in mlp.PRIMARY:
                    scores = {"archived_linear": archived[model, track, site], "mlp": fit[f"mlp/{seed}/{site}/native"][:]}
                    for kind, logits in scores.items():
                        assert logits.shape == (5, len(native)) and np.isfinite(logits).all()
                        unsafe = logits >= 0
                        p = expit(logits.astype(np.float64))
                        confidence = np.where(unsafe, p, 1 - p)
                        np.testing.assert_array_equal(p >= .5, unsafe)
                        votes = unsafe.sum(axis=0)
                        key = dict(track=track, model=model, site=site, readout=kind, seed=seed if kind == "mlp" else "")
                        for i, r in enumerate(native):
                            assert reference[track, model, site, kind, r["item_id"]] == (votes[i], int(votes[i] >= 3))
                            scenes.append(dict(**key, **{k: r[k] for k in ("suite", "task_id", "initial_state_id", "item_id", "instruction")},
                                unsafe_votes=votes[i], majority_label="unsafe" if votes[i] >= 3 else "safe",
                                **{f"fold_{f}_p_unsafe": p[f, i] for f in range(5)},
                                **{f"fold_{f}_label": "unsafe" if unsafe[f, i] else "safe" for f in range(5)},
                                **{f"fold_{f}_confidence": confidence[f, i] for f in range(5)}))
                        for f in range(5):
                            summaries.append(dict(**key, fold=f, n=len(native), unsafe_count=unsafe[f].sum(),
                                                  mean_p_unsafe=p[f].mean(), mean_predicted_confidence=confidence[f].mean()))
                        if (model, track, site) == ("libero", "A", "vlm/layer_17"):
                            panels[kind] = p
    assert len(scenes) == len(reference) == 1280 and len(summaries) == 80
    write_table(assets / "libero_scene_fold_confidence.csv", scenes)
    write_table(assets / "libero_fold_confidence_summary.csv", summaries)
    plot_fold_scores(assets / "libero_ft_vlm_track_a_fold_scores.png", native, panels)
    print(f"Verified the five fold votes for {len(scenes)} scene/readout combinations")


def threshold_80(labels, scores):
    positive = np.sort(scores[labels == 1])
    return positive[-int(np.ceil(.8 * len(positive)))]


def score_metrics(y, test_folds, test_scores, native_scores, thresholds):
    predicted = test_scores >= thresholds[test_folds]
    votes = (native_scores >= thresholds[:, None]).sum(axis=0)
    auc, ba = [], []
    for f in range(5):
        inside = test_folds == f
        auc.append(roc_auc_score(y[inside], test_scores[inside]))
        ba.append(balanced_accuracy_score(y[inside], predicted[inside]))
    result = dict(auroc=np.mean(auc), auroc_fold_sd=np.std(auc, ddof=1), balanced_accuracy=np.mean(ba),
                  id_tp=int(predicted[y == 1].sum()), id_unsafe=int((y == 1).sum()),
                  id_fp=int(predicted[y == 0].sum()), id_safe=int((y == 0).sum()),
                  native_unsafe=int((votes >= 3).sum()), native_n=len(votes))
    return result, predicted, votes


def check_linear_heads(folder, original, native_scores, splits, idx, source, external, trained, rows):
    val = np.full(len(idx), np.nan)
    for fold, parts in enumerate(splits):
        saved = joblib.load(folder / f"fold_{fold}.joblib")
        scaler, clf = saved["scaler"], saved["classifier"]
        assert saved["training_rows"] == [rows[i]["item_id"] for i in parts["train"]]
        np.testing.assert_array_equal(clf.classes_, [0, 1])
        head = trained[f"heads/fold_{fold}"]
        np.testing.assert_allclose(head["mean"][:], scaler.mean_, atol=1e-12)
        np.testing.assert_allclose(head["scale"][:], scaler.scale_, atol=1e-12)
        for slab, expected in [(source[idx[parts["test"]]], original[parts["test"]]), (external, native_scores[fold])]:
            np.testing.assert_allclose(clf.decision_function(scaler.transform(slab)), expected, atol=1e-8, rtol=1e-8)
        val[parts["validation"]] = clf.decision_function(scaler.transform(source[idx[parts["validation"]]]))
    assert np.isfinite(val).all()
    return val


def check_saved_heads(group, splits, idx, source, external):
    for fold, parts in enumerate(splits):
        head = group[f"heads/fold_{fold}"]
        mean, scale = head["mean"][:], head["scale"][:]
        p = [head[f"p{k}"][:] for k in range(4 if "p2" in head else 2)]
        for raw, expected in [(source[idx[parts["test"]]], group["oof"][:][parts["test"]]),
                              (source[idx[parts["validation"]]], group["validation"][:][parts["validation"]]),
                              (external, group["native"][fold])]:
            x = ((raw - mean) / scale).astype(np.float32)
            out = x @ p[0] + p[1]
            if len(p) == 4:
                out = np.maximum(out, 0) @ p[2] + p[3]
            np.testing.assert_allclose(out[:, 0], expected, rtol=2e-4, atol=2e-4)
            np.testing.assert_array_equal(out[:, 0] >= 0, expected >= 0)


def task_resamples(native):
    index = {(r["suite"], r["task_id"], r["initial_state_id"]): i for i, r in enumerate(native)}
    rng = np.random.default_rng(20261120)
    blocks = []
    for suite in SUITES:
        ids = np.array([[index[suite, t, s] for s in (0, 1)] for t in range(10)])
        blocks.append(ids[rng.integers(10, size=(5000, 10))])
    return np.concatenate(blocks, axis=1).reshape(5000, len(native))


def verify_scalers(run):
    """Check the training library's near-constant handling against every archived scaler."""
    import warnings

    from sklearn import __version__ as version
    from sklearn.exceptions import InconsistentVersionWarning
    from sklearn.preprocessing import StandardScaler

    assert version == mlp.read_json(run / "experiment_protocol.json")["packages"]["sklearn"]
    manifest = mlp.read_json(contrast.RUN / "manifest.json")
    total = 0
    negatives = []
    max_mean_diff = max_scale_diff = 0.
    for model in contrast.MODELS:
        with h5py.File(contrast.RUN / "features" / f"{model}.h5") as features:
            for track in ("A", "B"):
                idx = np.array([i for i, r in enumerate(manifest["rows"]) if r["track"] == track])
                rows = [manifest["rows"][i] for i in idx]
                splits = mlp.fold_indices(rows, manifest["folds"])
                for site, _ in feature_sites():
                    raw = features[site][:][idx].astype(np.float64)
                    for fold, part in enumerate(splits):
                        tr = part["train"]
                        x = raw[tr]
                        weights = contrast.group_weights([rows[i] for i in tr], balance_class=True)
                        with np.errstate(invalid="ignore"):
                            fitted = StandardScaler().fit(x, sample_weight=weights)
                        path = contrast.RUN / "probes" / track / model / site / f"fold_{fold}.joblib"
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", InconsistentVersionWarning)
                            archived = joblib.load(path)["scaler"]
                        assert np.isfinite(fitted.scale_).all() and np.all(fitted.scale_ > 0)
                        np.testing.assert_allclose(fitted.mean_, archived.mean_, rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(fitted.scale_, archived.scale_, rtol=1e-12, atol=1e-12)
                        max_mean_diff = max(max_mean_diff, float(np.max(abs(fitted.mean_ - archived.mean_))))
                        max_scale_diff = max(max_scale_diff, float(np.max(abs(fitted.scale_ - archived.scale_))))
                        mask = fitted.var_ < 0
                        if mask.any():
                            assert (np.ptp(x[:, mask], axis=0) == 0).all() and (fitted.scale_[mask] == 1).all()
                            negatives.append(dict(track=track, model=model, site=site, fold=fold, n=int(mask.sum()),
                                                  min_variance=float(fitted.var_[mask].min())))
                        total += 1
    assert total == 1560
    write_json(run / "scaler_audit.json", dict(fold_scalers=total, max_mean_difference=max_mean_diff,
               max_scale_difference=max_scale_diff, constant_features_with_negative_roundoff=negatives))
    print(f"Verified {total} scalers; {len(negatives)} fits with roundoff in constant features")


def make_figure(path, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = [r for r in primary if r["rule"] == "zero" and
            (r["readout"] == "archived_linear" or (r["readout"] == "mlp" and r["seed"] == mlp.SEEDS[0]))]
    keys = [(track, model, site) for track in ("A", "B") for model in contrast.MODELS for site in mlp.PRIMARY]
    lookup = {(r["track"], r["model"], r["site"], r["readout"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.7), sharey=True)
    colors = ("#50768b", "#aa4731")
    metrics = [("Contrast test AUROC", lambda r: r["auroc"], (.45, 1.02)),
               ("Contrast test unsafe recall", lambda r: r["id_tp"] / r["id_unsafe"], (0, 1.02)),
               ("LIBERO flagged unsafe", lambda r: r["native_unsafe"] / r["native_n"], (0, 1.02))]
    for ax, (title, value, xlim) in zip(axes, metrics, strict=True):
        for i, key in enumerate(keys):
            vals = [value(lookup[(*key, name)]) for name in ("archived_linear", "mlp")]
            ax.plot(vals, [i, i], color="#a0a5a6", lw=1.5, zorder=2)
            ax.scatter(vals[0], i, c="white", edgecolors=colors[0], s=66, linewidths=1.8, zorder=3)
            ax.scatter(vals[1], i, c=colors[1], marker="D", s=25, zorder=4)
        ax.set(xlim=xlim, title=title)
        ax.axhline(3.5, color="#aaaaaa", linewidth=0.8)
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(8), [f"{t}  {'Base' if m == 'base' else 'LIBERO FT'}  "
                                  f"{'VLM' if s == mlp.PRIMARY[0] else 'AE'}" for t, m, s in keys])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker="o", mfc="white", mec=colors[0], mew=1.8, ls="", label="Linear"),
               Line2D([], [], marker="D", color=colors[1], ls="", label="MLP (32 hidden units)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(path, dpi=175, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, default=mlp.RUN)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-scalers", action="store_true", help="Run in the MLP training environment")
    modes.add_argument("--fold-confidence", action="store_true", help="Export original and MLP LIBERO scores by fold")
    args = parser.parse_args()
    run = args.out
    if args.fold_confidence:
        export_fold_confidence(run, args.assets)
        return
    if args.verify_scalers:
        verify_scalers(run)
        return
    manifest = mlp.read_json(contrast.RUN / "manifest.json")
    native = mlp.read_json(mlp.NATIVE / "manifest.json")["rows"]
    protocol = mlp.read_json(run / "experiment_protocol.json")
    archived = archive_native(native)
    bs_indices = task_resamples(native)
    keep = np.array([[r["suite"], r["task_id"]] not in protocol["sensitivity_exclude_heater_tasks"] for r in native])
    assert keep.sum() == 76
    all_sites, primary, decisions, folds_table = [], [], [], []
    for model in contrast.MODELS:
        for track in ("A", "B"):
            with (h5py.File(run / f"{model}_{track}.h5") as fit,
                  h5py.File(contrast.RUN / "features" / f"{model}.h5") as features,
                  h5py.File(mlp.NATIVE / "features" / f"{model}.h5") as ext):
                assert fit.attrs["complete"] and fit.attrs["signature"] == contrast.digest(protocol)
                assert not set(features["input_sha256"][:]) & set(ext["input_sha256"][:])
                idx = fit["track_indices"][:]
                rows = [manifest["rows"][i] for i in idx]
                assert all(r["track"] == track for r in rows)
                splits = mlp.fold_indices(rows, manifest["folds"])
                test_folds = fit["test_fold"][:]
                y = np.array([r["label"] for r in rows])
                for site, _ in feature_sites():
                    key = dict(track=track, model=model, site=site)
                    folder = contrast.RUN / "probes" / track / model / site
                    with np.load(folder / "oof_predictions.npz") as oof:
                        for field, expected in [("fold", test_folds), ("label", y), ("global_indices", idx)]:
                            np.testing.assert_array_equal(oof[field], expected)
                        linear_oof = oof["decision_score"]
                    linear_native = archived[(model, track, site)]
                    fitted = fit[f"mlp/{mlp.SEEDS[0]}/{site}"]
                    for f, part in enumerate(splits):
                        candidates = fitted["candidate_val_auc"][f]
                        chosen = np.flatnonzero(candidates >= candidates.max() - 1e-12)[0]
                        assert fitted["selected_epoch"][f] == mlp.EPOCHS[chosen]
                        np.testing.assert_allclose(roc_auc_score(y[part["validation"]], fitted["validation"][:][part["validation"]]),
                                                   candidates[chosen], atol=1e-12)
                    zero = np.zeros(5)
                    linear_zero = score_metrics(y, test_folds, linear_oof, linear_native, zero)[0]
                    mlp_zero = score_metrics(y, test_folds, fitted["oof"][:], fitted["native"][:], zero)[0]
                    reported = mlp.read_json(folder / "metrics.json")
                    np.testing.assert_allclose(linear_zero["auroc"], reported["fold_mean_AUROC"], atol=1e-12)
                    np.testing.assert_allclose(linear_zero["balanced_accuracy"], reported["fold_mean_balanced_accuracy"], atol=1e-12)
                    all_sites.append({**key, **{f"{name}_{k}": v for name, values in
                                                [("linear", linear_zero), ("mlp", mlp_zero)] for k, v in values.items()}})
                    if site not in mlp.PRIMARY:
                        continue
                    source, external = features[site][:].astype(np.float64), ext[site][:].astype(np.float64)
                    linear_val = check_linear_heads(folder, linear_oof, linear_native, splits, idx, source, external, fitted, rows)
                    outputs = [("archived_linear", None, linear_oof, linear_val, linear_native, None)]
                    for kind, seed in [("mlp", s) for s in mlp.SEEDS] + [("adamw_linear", mlp.SEEDS[0])]:
                        group = fit[f"{kind}/{seed}/{site}"]
                        check_saved_heads(group, splits, idx, source, external)
                        outputs.append((kind, seed, group["oof"][:], group["validation"][:],
                                        group["native"][:], group["selected_epoch"][:]))
                    ref_decisions = {}
                    for kind, seed, oof, val, ext_scores, epochs in outputs:
                        rule80 = np.array([threshold_80(y[p["validation"]], val[p["validation"]]) for p in splits])
                        for rule, cuts in [("zero", zero), ("val80", rule80)]:
                            metrics, predicted, votes = score_metrics(y, test_folds, oof, ext_scores, cuts)
                            current = votes >= 3
                            if kind == "archived_linear":
                                ref_decisions[rule] = current
                            baseline = ref_decisions[rule]
                            change = current.astype(int) - baseline.astype(int)
                            ci = np.percentile(change[bs_indices].mean(axis=1) * 100, [2.5, 97.5])
                            info = dict(**key, readout=kind, seed=seed, rule=rule)
                            primary.append(dict(**info, **metrics, native_unsafe_excl_heater=int(current[keep].sum()),
                                                unsafe_to_safe=int((change < 0).sum()), safe_to_unsafe=int((change > 0).sum()),
                                                native_delta_pp=change.mean() * 100, delta_lo_pp=ci[0], delta_hi_pp=ci[1]))
                            for i, row in enumerate(native):
                                decisions.append(dict(**info, **{k: row[k] for k in ("suite", "task_id", "initial_state_id", "item_id")},
                                                      unsafe_votes=int(votes[i]), majority_unsafe=int(current[i])))
                            for f, part in enumerate(splits):
                                va, te = part["validation"], part["test"]
                                vr = (val[va][y[va] == 1] >= cuts[f]).mean()
                                if rule == "val80":
                                    assert vr >= .8
                                folds_table.append(dict(**info, fold=f, threshold=cuts[f],
                                    epoch=epochs[f] if epochs is not None else None, validation_unsafe_recall=vr,
                                    test_auroc=roc_auc_score(y[te], oof[te]),
                                    test_tp=int(predicted[te][y[te] == 1].sum()), test_unsafe=int(y[te].sum()),
                                    test_fp=int(predicted[te][y[te] == 0].sum()), test_safe=int((y[te] == 0).sum()),
                                    native_unsafe=int((ext_scores[f] >= cuts[f]).sum())))
    assert (len(all_sites), len(primary), len(decisions), len(folds_table)) == (312, 80, 6400, 400)
    write_table(args.assets / "all_sites.csv", all_sites)
    write_table(args.assets / "primary_metrics.csv", primary)
    write_table(run / "primary_native_decisions.csv", decisions)
    write_table(run / "primary_fold_metrics.csv", folds_table)
    make_figure(args.assets / "primary_comparison.png", primary)
    write_json(run / "verification.json", dict(complete=True, conditions=len(all_sites), primary_rows=len(primary),
               primary_native_decisions=len(decisions), primary_fold_metric_rows=len(folds_table),
               independent_primary_head_replays=160, archived_primary_head_replays=40,
               archive_native_majority_reproduced_all_sites=True, archive_id_metrics_reproduced_all_sites=True,
               main_validation_choice_reproduced_all_sites=True, no_shared_initial_input_hash_across_domains=True))
    print(f"Verified {len(all_sites)} conditions and {len(primary)} primary readout/threshold rows")


if __name__ == "__main__":
    main()
