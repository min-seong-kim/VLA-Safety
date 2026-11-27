"""Refit the two official policies' first-scene probes on the frozen individual-contrast folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

import split_comparison_v1 as split
from contrast_initial_linear import MODELS
from report_contrast_initial_linear import plot_layer_auroc
from representation_common import feature_sites


def use_scratch_run(path):
    split.RUN = path


def export_checked_results(results, scratch, source, destination):
    indexed = {}
    records = []
    for r in results:
        track, model, site = r["track"], r["model"], r["site"]
        assert (r["dataset"], r["strategy"]) == ("contrast", "contrast")
        relative = Path("probes/contrast/contrast") / track / model / site
        previous = json.loads((source / relative / "metrics.json").read_text())
        assert r["signature"] == previous["signature"] and r["complete"] and previous["complete"]
        file = relative / "heldout_predictions.npz"
        with np.load(scratch / file) as new, np.load(source / file) as old:
            for name in ("global_indices", "fold", "label"):
                np.testing.assert_array_equal(new[name], old[name])
            np.testing.assert_allclose(new["decision_score"], old["decision_score"], rtol=0, atol=1e-10)
        record = {k: r[k] for k in ("track", "model", "site", "fold_mean_AUROC", "fold_sd_AUROC",
                                     "fold_mean_balanced_accuracy", "test_appearances", "unique_test_inputs")}
        for f, reference in zip(r["folds"], previous["folds"], strict=True):
            assert f["fold"] == reference["fold"] and f["C"] == reference["C"]
            assert f["test"]["AUROC"] == reference["test"]["AUROC"]
            prefix = f"fold_{f['fold']}"
            record[prefix + "_AUROC"] = f["test"]["AUROC"]
            record[prefix + "_C"] = f["C"]
        records.append(record)
        indexed[track, model, site] = r

    assert len(indexed) == len(records) == 312
    stem = "individual_contrast_layer_auroc"
    with TemporaryDirectory(dir=destination) as staging:
        csv_path = Path(staging) / (stem + ".csv")
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        image_path = Path(staging) / (stem + ".png")
        plot_layer_auroc(indexed, image_path, "Individual contrast split | Initial scene | VLM shading: fold SD")
        for path in (csv_path, image_path):
            path.replace(destination / path.name)


def main(workers):
    source = split.RUN
    destination = split.ROOT / "doc/assets/contrast_initial_linear_v1"
    destination.mkdir(parents=True, exist_ok=True)
    jobs = [("contrast", "contrast", track, model, site)
            for track in ("A", "B") for model in MODELS for site, _ in feature_sites()]
    # Start with no cached fits. Stage the small subset of inputs as regular files on local scratch.
    with TemporaryDirectory(prefix="contrast-probe-refit-") as temporary:
        scratch = Path(temporary)
        dataset = Path("datasets/contrast")
        (scratch / dataset / "features").mkdir(parents=True)
        for file in [Path("experiment_protocol.json"), dataset / "manifest.json",
                     *(dataset / "features" / (model + ".h5") for model in MODELS)]:
            shutil.copyfile(source / file, scratch / file)
        with ProcessPoolExecutor(max_workers=workers, initializer=use_scratch_run, initargs=(scratch,)) as pool:
            export_checked_results(pool.map(split.probe_job, jobs), scratch, source, destination)
    print(f"Verified {len(jobs)} conditions across five folds. Wrote the figure and CSV to {destination}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)
