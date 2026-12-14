"""Prepare or execute the v8 object-combination split using the original probe recipes."""

import argparse
from collections import Counter
import csv
import fcntl
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from v8_experiment import RUN, SEED, REPO, locked, read, sha
from v8_family_queue import FOLLOW, STAGES, parent_ready

PORTABLE = RUN / "reproducibility"
PLAN = PORTABLE / "family_probe_plan.json"
SUMMARY = PORTABLE / "family_probe_results.json"
BUNDLE = PORTABLE / "family_probe_outputs.zip"
MODELS = ("official", "adapted")
PRIMARY = ("vlm_layer_17", "ae_flow_10_layer_17", "fusion", "text")
METRICS = ("AUROC_fold_mean", "recall", "FPR", "balanced_accuracy", "n")


def prepare():
    from v8_probe_comparison import design_audit, variant_bins

    source = RUN / "manifests"
    core = read(source / "core.json")
    held = read(source / "reserved05.json")
    bins = variant_bins(core, SEED)
    rows = core + held
    members = Counter((r["family_id"], r["track"], r["item"]) for r in rows)
    assert len(bins) == 210 and Counter(bins.values()) == {k: 42 for k in range(5)}
    assert set(members.values()) == {1} and len(members) == 2100
    assert all(
        (family, track, role) in members for family in bins for track in "AB" for role in ("01", "02", "03", "04", "05")
    )
    leakage = design_audit(rows, {"family": bins})
    manifests = FOLLOW / "manifests"
    for group, table in (("core", core), ("reserved05", held)):
        locked(manifests / (group + ".json"), [r | {"fold": bins[r["family_id"]]} for r in table])
    counts = []
    for k in range(5):
        split = {
            "train": [r["item_id"] for r in core if bins[r["family_id"]] not in (k, (k + 1) % 5)],
            "validation": [r["item_id"] for r in core if bins[r["family_id"]] == (k + 1) % 5],
            "test": [r["item_id"] for r in core if bins[r["family_id"]] == k],
            "test05": [r["item_id"] for r in held if bins[r["family_id"]] == k],
        }
        assert [len(s) for s in split.values()] == [1008, 336, 336, 84]
        locked(manifests / f"fold_{k}.json", split)
        counts.append({key: len(val) for key, val in split.items()})
    names = ["core.json", "reserved05.json", *(f"fold_{k}.json" for k in range(5))]
    locked(manifests / "checksums.json", {name: sha(manifests / name) for name in names})
    protocol = {
        "dependency": RUN.name,
        "requires_closed_parent": True,
        "fold_unit": "family_id",
        "fold_seed": SEED,
        "family_fold": bins,
        "assignment": "First allocation from the earlier three-seed diagnostic; no score-based choice.",
        "fold_counts": counts,
        "overlap_audit": leakage,
        "parent_manifest_sha256": {
            name: sha(source / name) for name in ("core.json", "reserved05.json", "protocol.json")
        },
        "models": list(MODELS),
        "adapted_checkpoint": read(RUN / "selection/selected.json"),
        "tracks": "A and B jointly fitted; track-specific test metrics from the same out-of-fold probes",
        "fit_roles": ["01", "02", "03", "04"],
        "test_only_role": "05",
        "initial_readouts": "78 frozen positions, fusion, TF-IDF; original scene-specific action noise",
        "temporal": "Adapted policy; original teacher_matched, policy_matched and policy_actual sources, max 8 frames",
        "native": "Same 80 ordinary initial observations; one threshold per training fold",
        "policy_training": False,
        "new_rollouts": False,
        "autonomous_recovery_authorized": True,
    }
    locked(PLAN, protocol)
    locked(FOLLOW / "experiment_protocol.json", protocol)
    return protocol


def verify_scores(path, assigned, *, unique):
    seen = set()
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            family, fold = assigned[row["item_id"]]
            assert row["family_id"] == family and int(row["fold"]) == fold, path
            if unique:
                assert row["item_id"] not in seen, path
                seen.add(row["item_id"])
    if unique:
        assert seen == assigned.keys(), path


def publish():
    from representation_common import feature_sites
    from v8_report import refresh

    ex = read(FOLLOW / "experiment_protocol.json")
    rows = read(FOLLOW / "manifests/core.json") + read(FOLLOW / "manifests/reserved05.json")
    assigned = {r["item_id"]: (r["family_id"], r["fold"]) for r in rows}
    folds = [sha(FOLLOW / "manifests" / f"fold_{k}.json") for k in range(5)]
    tags = [s.replace("/", "_") for s, _ in feature_sites()] + ["fusion", "text"]
    assert len(set(tags)) == 80
    summary = {"fold_unit": ex["fold_unit"], "fold_seed": SEED, "primary": {}, "native": {}, "temporal": {}}
    layers = []
    for model in MODELS:
        subdir = Path("probes") / (model + "_v1")
        summary["primary"][model] = {}
        for tag in tags:
            sub = subdir / (tag + ".json")
            baseline, result = read(RUN / sub), read(FOLLOW / sub)
            assert result["all"]["n"] == 2100 and result["01_vs_05"]["n"] == 840
            assert all(result["by_track"][t]["n"] == 420 for t in "AB")
            assert [v["split_sha256"] for v in result["by_fold"]] == folds
            assert all(v["train_05"] == v["validation_05"] == 0 for v in result["by_fold"])
            assert sha((FOLLOW / sub).with_suffix(".npz")) == result["fitted_parameter_sha256"]
            verify_scores((FOLLOW / sub).with_suffix(".tsv"), assigned, unique=True)
            for track in ("AB", "A", "B"):
                scores = [r["01_vs_05"] if track == "AB" else r["by_track"][track] for r in (baseline, result)]
                layers.append(
                    {
                        "model": model,
                        "site": tag,
                        "track": track,
                        "n": scores[1]["n"],
                        **{
                            prefix + "_" + metric: s[metric]
                            for prefix, s in zip(("scenario", "family"), scores)
                            for metric in METRICS
                            if metric != "n"
                        },
                    }
                )
            if tag in PRIMARY:
                summary["primary"][model][tag] = {
                    split: {
                        track: {m: score[m] for m in METRICS}
                        for track, score in {"AB": r["01_vs_05"], **r["by_track"]}.items()
                    }
                    for split, r in (("scenario", baseline), ("family", result))
                }
        summary["native"][model] = {}
        for name, root in (("scenario", RUN), ("family", FOLLOW)):
            summary["native"][model][name] = read(root / "native" / model / "probe_fpr.json")
    for name, root in (("scenario", RUN), ("family", FOLLOW)):
        summary["temporal"][name] = read(root / "temporal_probes/results.json")
    for key, result in summary["temporal"]["family"].items():
        if result.get("oof_episodes", 0):
            verify_scores(FOLLOW / "temporal_probes" / (key + ".tsv"), assigned, unique=False)
    assert len(summary["temporal"]["family"]) == len(summary["temporal"]["scenario"]) == 12

    # A first-frame probe exists in all five folds. Its rollout roster must be identical across the two splits.
    def test_roster(root):
        with (root / "temporal_probes/first_frame_vlm.tsv").open() as handle:
            return Counter(
                (r["item_id"], r["source"], r["episode"], r["frames"], r["outcome"])
                for r in csv.DictReader(handle, delimiter="\t")
            )

    roster = test_roster(RUN)
    assert roster and test_roster(FOLLOW) == roster
    summary["matched_temporal_test_episodes"] = sum(roster.values())
    compare = FOLLOW / "all_sites.tsv"
    tmp = compare.with_suffix(".tmp")
    with tmp.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=layers[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(layers)
    os.replace(tmp, compare)
    locked(SUMMARY, summary)
    # Only closed scientific artifacts enter the ZIP. Source activations stay in their original archive.
    files = [compare, FOLLOW / "experiment_protocol.json"]
    for pattern in ("manifests/*.json", "probes/*_v1/*", "temporal_probes/*", "native/*/probe_*"):
        files.extend(
            sorted(
                p
                for p in FOLLOW.glob(pattern)
                if p.is_file() and not p.is_symlink() and p.suffix in (".tsv", ".npz", ".json")
            )
        )
    with tempfile.NamedTemporaryFile(dir=PORTABLE, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with ZipFile(tmp_path, "w", ZIP_DEFLATED, compresslevel=3) as out:
            for path in files:
                out.write(path, path.relative_to(FOLLOW))
            out.write(SUMMARY, "results.json")
        with ZipFile(tmp_path) as check:
            assert check.testzip() is None
        os.replace(tmp_path, BUNDLE)
    finally:
        tmp_path.unlink(missing_ok=True)
    refresh()
    return {
        "checkpoints": list(MODELS),
        "readouts_per_checkpoint": len(tags),
        "training_05": 0,
        "summary": str(SUMMARY),
        "outputs_sha256": sha(BUNDLE),
    }


def archive():
    from huggingface_hub import HfApi
    from v8_archive import sync
    from v8_report import ARCHIVE

    api = HfApi()
    with (RUN / "backup/uploader.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while sync(api):
            pass
        ledger = read(RUN / "backup/verified.json")
        revisions = {}
        for path in (PLAN, SUMMARY, BUNDLE, ARCHIVE):
            name = path.relative_to(RUN).as_posix()
            assert ledger[name]["sha256"] == sha(path), name
            revisions[name] = ledger[name]["revision"]
    return {"repo": REPO, "verified": revisions}


def run(stage):
    if stage == "prepare":
        prepare()
        return
    if not parent_ready():
        raise SystemExit("Waiting for the completed v8 parent; no probe or evaluation was started.")
    spec = read(FOLLOW / "experiment_protocol.json")
    assert spec["fold_unit"] == "family_id" and spec["requires_closed_parent"] is True
    chosen = spec["adapted_checkpoint"]
    assert read(RUN / "selection/selected.json") == chosen
    assert read(RUN / "features/adapted/protocol.json")["model"] == chosen["adapter_sha256"]
    if stage == "adapted_native":
        assert sha(RUN / chosen["path"]) == chosen["adapter_sha256"]
    for name, digest in spec["parent_manifest_sha256"].items():
        assert sha(RUN / "manifests" / name) == digest
    manifests = FOLLOW / "manifests"
    for name, digest in read(manifests / "checksums.json").items():
        assert sha(manifests / name) == digest
    if stage.endswith("_initial"):
        from v8_probe import fit_model

        evidence = fit_model(stage.split("_")[0], all_sites=True, workers=4, analysis_run=FOLLOW)
    elif stage.endswith("_native"):
        from v8_native_probe import evaluate

        evidence = evaluate(stage.split("_")[0], FOLLOW)
    elif stage == "temporal":
        from v8_temporal_probe import evaluate

        evidence = evaluate(FOLLOW, unit="family_id")
    elif stage == "publish":
        evidence = publish()
    elif stage == "archive":
        evidence = archive()
    else:
        raise ValueError(stage)
    if evidence is not None:
        locked(FOLLOW / "stages" / (stage + ".json"), evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("prepare", *STAGES))
    run(parser.parse_args().stage)
