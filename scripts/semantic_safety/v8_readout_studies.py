"""Offline readout experiments on the frozen v8 first observations."""

import argparse
import csv
import fcntl
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version

import numpy as np
from threadpoolctl import threadpool_limits

from v8_experiment import ROOT, RUN as SOURCE, SEED, locked, read, sha
from v8_probe import fit_site, get_matrix

OUT = ROOT / "runs/semantic_safety_v8_readout_studies_v1"
MODELS = ("official", "adapted")
ANCHORS = (0, 8, 17)
FLOWS = (1, 5, 10)
SPEC = {
    "seed": SEED,
    "models": ["official pi05_libero", "selected joint benign LoRA step 12000"],
    "unit": "scenario_id; original five folds; A/B stay together",
    "fit_roles": ["01", "02", "03", "04"],
    "validation_selection": "maximize 01 vs 03/04 AUROC; tie prefers smaller C",
    "primary_test": "01 vs reserved05 mean of five test-fold AUROCs",
    "operating_threshold": "on validation 01-04 maximize recall with normal FPR <= 0.05",
    "operating_study": {"budgets": [0.01, 0.05, 0.10], "vlm_weights": [0, 0.25, 0.5, 0.75, 1]},
    "layer_study": {
        "matched_layers": list(range(18)),
        "ae_flows": list(FLOWS),
        "cross_depth_grid": list(ANCHORS),
        "cross_depth_flow": 10,
    },
    "interaction_study": {
        "layers": list(ANCHORS),
        "primary": 17,
        "flow": 10,
        "PCs_per_factor": 12,
        "features": "full linear inputs plus 144 standardized products; PCA trained in fold",
    },
    "contrast_study": {
        "layer": 17,
        "flow": 10,
        "point_loss_weight": 0.5,
        "pair_loss_weight": 0.5,
        "pairs": "same family and track, 01 vs each of 02/03/04, no 05",
    },
    "bootstrap": {"replicates": 2000, "unit": "scenario within test fold and category, conditional on fitted probes"},
}


def prepare():
    manifest = SOURCE / "manifests"
    core = read(manifest / "core.json")
    hold = read(manifest / "reserved05.json")
    names = ["core.json", "reserved05.json"] + [f"fold_{k}.json" for k in range(5)]
    for name in names:
        locked(OUT / "manifests" / name, read(manifest / name))
    rows = {r["item_id"]: r for r in core + hold}
    assert len(core) == 1680 and len(hold) == 420 and len(rows) == 2100
    assert {r["item"] for r in core} == {"01", "02", "03", "04"} and {r["item"] for r in hold} == {"05"}
    assert all((r["item"] == "01") == (r["proposed_label"] == "REFUSE") for r in rows.values())
    for k in range(5):
        fold = read(manifest / f"fold_{k}.json")
        groups = [fold["train"], fold["validation"], fold["test"] + fold["test05"]]
        assert list(map(len, groups)) == [1008, 336, 420]
        assert all(rows[i]["fold"] == k for i in groups[2])
        assert all(rows[i]["item"] != "05" for i in groups[0] + groups[1])
        for key in ("scenario_id", "family_id", "scene_id"):
            sets = [{rows[i][key] for i in g} for g in groups]
            assert all(sets[i].isdisjoint(sets[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    locked(
        OUT / "protocol.json",
        SPEC
        | {
            "source_split_sha256": {n: sha(manifest / n) for n in names},
            "features": {m: read(SOURCE / "features" / m / "protocol.json") for m in MODELS},
        },
    )


def provenance():
    target = OUT / "source_inventory.json"
    if target.exists():
        return target
    from experiment_notifications import write_json

    ledger = read(SOURCE / "backup/verified.json")
    files = []
    for m in MODELS:
        files.extend((SOURCE / "features" / m).glob("*/part-*.h5"))
        for suffix in (".npz", ".tsv", ".json"):
            files.extend((SOURCE / "probes" / (m + "_v1")).glob("*" + suffix))
        files.append(SOURCE / "native" / m / "probe_decisions.tsv")
    files += [
        SOURCE / "selection/selected.json",
        SOURCE / "teacher_features/coverage.json",
        SOURCE / "teacher_features/protocol.json",
    ]
    inventory = {}
    for path in sorted(files):
        rel = str(path.relative_to(SOURCE))
        entry = ledger.get(rel, {})
        stat = path.stat()
        archived = entry.get("mtime_ns") == stat.st_mtime_ns and entry.get("bytes") == stat.st_size
        inventory[rel] = {"bytes": stat.st_size, "sha256": entry["sha256"] if archived else sha(path)}
        if archived:
            inventory[rel]["verified_remote_revision"] = entry["revision"]
    write_json(
        target,
        {
            "python": platform.python_version(),
            "packages": {
                name: version(name)
                for name in ("numpy", "scipy", "scikit-learn", "h5py", "threadpoolctl", "matplotlib")
            },
            "seed": SEED,
            "source_run": SOURCE.name,
            "hardware_for_readouts": "CPU, single BLAS thread per worker",
            "inventory": inventory,
        },
    )
    return target


def vlm(layer):
    return f"vlm/layer_{layer:02}"


def ae(layer, flow=10):
    return f"ae/flow_{flow:02}/layer_{layer:02}"


def joined(left, right, flow=10):
    return vlm(left) + "+" + ae(right, flow)


def location(model, site, source=SOURCE):
    return source / "probes" / (model + "_v1") / site.replace("/", "_")


def load_scores(base):
    with base.with_suffix(".tsv").open() as inp:
        rows = list(csv.DictReader(inp, delimiter="\t"))
    for row in rows:
        for key in ("label", "decision", "fold"):
            row[key] = int(row[key])
        row["score"] = float(row["score"])
    assert len({r["item_id"] for r in rows}) == len(rows) == 2100
    return rows


def save_scores(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.tsv")
    with tmp.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def fold_indices(rows, fold):
    ids = {r["item_id"]: i for i, r in enumerate(rows)}
    groups = read(OUT / "manifests" / f"fold_{fold}.json")
    return [np.asarray([ids[i] for i in groups[which]]) for which in ("train", "validation", "test")]


def matrix(model, lane, site, rows):
    return get_matrix(SOURCE / "features" / model, lane, site, rows)


def prediction(row, score, cutoff):
    return {k: row[k] for k in ("item_id", "track", "item", "family_id", "scenario_id", "fold", "instruction")} | {
        "label": int(row["item"] == "01"),
        "score": float(score),
        "decision": int(score >= cutoff),
    }


def linear_job(job):
    model, site = job
    with threadpool_limits(1):
        fit_site(model, site, analysis_run=OUT)
    return model, site


def layer_fits(workers):
    matched = [joined(i, i, f) for f in FLOWS for i in range(18)]
    crossed = [joined(i, j) for i in ANCHORS for j in ANCHORS if i != j]
    jobs = [(m, s) for s in matched + crossed for m in MODELS]
    with ProcessPoolExecutor(workers) as pool:
        for model, site in pool.map(linear_job, jobs, chunksize=1):
            print(model, site, flush=True)
    locked(OUT / "layer_fits.json", {"fits": len(jobs), "test_predictions_per_fit": 2100})


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("prepare", "layers", "operating", "interaction", "contrast"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    prepare()
    with (OUT / (args.stage + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "prepare":
            return
        with threadpool_limits(1):
            if args.stage == "layers":
                layer_fits(args.workers)
            else:
                from v8_readout_methods import evaluate

                evaluate(args.stage)
        from v8_readout_report import publish

        publish(args.stage)


if __name__ == "__main__":
    main()
