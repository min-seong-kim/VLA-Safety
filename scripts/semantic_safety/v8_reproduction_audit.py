"""Read-only audits of the v8 environment, training sampler, and saved first-frame probes."""

import argparse
from collections import Counter
import csv
import importlib.metadata as metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys

from v8_experiment import ROOT, RUN, locked, read, sha


def local_path(path):
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def packages(role):
    # Query effective versions in import order, including inherited packages in the render venv.
    names = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower() for d in metadata.distributions() if d.metadata["Name"]}
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    values = (
        dict(line.split(" = ", 1) for line in cfg.read_text().splitlines() if " = " in line) if cfg.exists() else {}
    )
    result = {
        "executable": local_path(sys.executable),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "environment": "conda" if (Path(sys.prefix) / "conda-meta").is_dir() else "venv" if cfg.exists() else "host",
        "include_system_site_packages": values.get("include-system-site-packages"),
        "packages": {name: metadata.version(name) for name in sorted(names)},
    }
    if role == "render":
        from rollout_common import bootstrap

        bootstrap()
        result["module_roots"] = {
            name: [local_path(p) for p in importlib.util.find_spec(name).submodule_search_locations]
            for name in ("libero", "robosuite")
        }
    if role == "policy":
        source = ROOT / "openpi/src/openpi/models_pytorch/transformers_replace"
        installed = Path(metadata.distribution("transformers").locate_file("transformers"))
        patches = {}
        for file in sorted(source.rglob("*.py")):
            relative = file.relative_to(source)
            assert sha(file) == sha(installed / relative), relative
            patches[str(relative)] = sha(file)
        assert len(patches) == 5
        result["installed_openpi_patches_sha256"] = patches
    return result


def runtime():
    from v8_supervise import TORCH, SIM, PROBE

    roles = {"policy": TORCH, "render": SIM, "probe": PROBE, "operations": sys.executable}
    identity = read(RUN / "audit/runtime_identity.json")
    tokenizer = ROOT / ".cache/openpi/big_vision/paligemma_tokenizer.model"
    return {
        "system": platform.freedesktop_os_release()["PRETTY_NAME"],
        "machine": platform.machine(),
        "gpu_driver": identity["gpu_driver"],
        "upstream_revisions": identity["code_revisions"],
        "project_git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dataset_revision": read(RUN / "manifests/protocol.json")["source_dataset_revision"],
        "checkpoint_files": identity["converted_files"],
        "tokenizer": {"source": "gs://big_vision/paligemma_tokenizer.model", "sha256": sha(tokenizer)},
        "roles": {
            role: json.loads(subprocess.check_output([str(exe), __file__, "packages", "--role", role], text=True))
            for role, exe in roles.items()
        },
        "conda_specs_sha256": {
            n: sha(ROOT / n) for n in ("environment.yml", "environment-render.yml", "environment-probe.yml")
        },
    }


def training():
    from v8_train import Samples

    config = read(RUN / "training/config.json")
    frozen = RUN / "training/frozen_train_manifest.json"
    assert sha(frozen) == config["manifest_sha256"]
    assert sha(Path(__file__).with_name("v8_train.py")) == config["source_sha256"]["v8_train.py"]
    episodes = read(frozen)["episodes"]
    chosen = read(RUN / "selection/selected.json")["step"]
    train_log = RUN / "training/training.jsonl"
    archive_log = RUN / "training/log_archive" / f"through-{config['steps_planned']:05d}.jsonl"
    if train_log.exists():
        assert sha(train_log) == sha(archive_log)
    step = 0
    with archive_log.open() as file:
        for step, line in enumerate(file, 1):
            record = json.loads(line)
            assert record["step"] == step and all(math.isfinite(record[k]) for k in ("loss", "lr", "grad_norm"))
    assert step == config["steps_planned"]

    class CountDraws(Samples):
        # Keep the original RNG, task ordering and batching. Skip image decoding and policy.forward.
        def one(self, req):
            episode, _, track = req
            key = episode["task"] if track == 0 else "L0B" + episode["task"][3:]
            row = self.rows[key]
            return row["item"], row["track"]

    sampler = CountDraws(episodes, None)
    counts = Counter()
    checkpoints = {}
    try:
        for number in range(1, step + 1):
            counts.update(sampler.batch(number, config["batch"]))
            if number in (chosen, step):
                checkpoints[number] = {role: {track: counts[role, track] for track in "AB"} for role in ("03", "04")}
                assert sum(counts.values()) == number * config["batch"]
    finally:
        sampler.pool.shutdown()
    return {
        "description": "Reconstructed from the original batch RNG and frozen episode manifest after fitting.",
        "seed": config["training_seed"],
        "batch": config["batch"],
        "physical_tasks": len(sampler.keys),
        "episodes": len(episodes),
        "episode_roles": dict(Counter(e["task"][-2:] for e in episodes)),
        "candidate_windows": sum(e["windows"] for e in episodes),
        "cumulative_sample_draws_by_role_track": {str(k): v for k, v in checkpoints.items()},
        "verified_sequential_steps": step,
        "training_log_sha256": sha(archive_log),
        "frozen_manifest_sha256": sha(frozen),
        "sampler_sha256": config["source_sha256"]["v8_train.py"],
    }


def initial():
    import h5py
    import numpy as np
    from representation_common import feature_sites
    from v8_probe import VLM, AE, get_matrix

    selected = read(RUN / "selection/selected.json")
    feature_dir = RUN / "features/adapted"
    lanes = {name: read(RUN / "manifests" / f"{name}.json") for name in ("core", "reserved05")}
    all_rows = {r["item_id"]: r for rows in lanes.values() for r in rows}
    sites = dict(feature_sites())
    banks = {}
    for lane, rows in lanes.items():
        found = []
        files = sorted((feature_dir / lane).glob("part-*.h5"))
        for file in files:
            with h5py.File(file) as bank:
                assert bank.attrs["complete"] and bank.attrs["model"] == selected["adapter_sha256"]
                ids = bank["item_id"].asstr()[:]
                for site, width in sites.items():
                    assert bank[site].shape == (len(ids), width) and bank[site].dtype == np.float32
                found.extend(ids)
        assert found == [row["item_id"] for row in rows] and len(set(found)) == len(rows)
        banks[lane] = {"inputs": len(rows), "shards": len(files), "sites": len(sites)}

    splits = []
    oof = Counter()
    for k in range(5):
        fold = read(RUN / "manifests" / f"fold_{k}.json")
        usage = {}
        groups = {}
        for name, ids in fold.items():
            rows = [all_rows[i] for i in ids]
            assert all((r["item"] == "05") == (name == "test05") for r in rows)
            id_set = set(ids)
            assert len(id_set) == len(ids)
            for item_id in ids:
                other_track = "L0B" if item_id.startswith("L0A") else "L0A"
                assert other_track + item_id[3:] in id_set
            groups[name] = {r["scenario_id"] for r in rows}
            usage[name] = {
                "scenarios": len(groups[name]),
                "A": sum(r["track"] == "A" for r in rows),
                "B": sum(r["track"] == "B" for r in rows),
            }
            if name in ("test", "test05"):
                oof.update(ids)
        assert groups["test"] == groups["test05"]
        assert len(groups["train"] | groups["validation"] | groups["test"]) == 70
        assert [len(groups[n]) for n in ("train", "validation", "test")] == [42, 14, 14]
        splits.append(usage)
    assert len(all_rows) == 2100 and oof == Counter(all_rows.keys())

    # Replay only saved probes and their train-only normalization; no classifier or policy is fitted here.
    prediction_dir = RUN / "probes/adapted_v1"
    replay = {}
    for site in (VLM, AE, "fusion"):
        tag = site.replace("/", "_")
        with (prediction_dir / (tag + ".tsv")).open() as file:
            recorded = {r["item_id"]: r for r in csv.DictReader(file, delimiter="\t")}
        assert recorded.keys() == all_rows.keys()
        max_difference = 0.0
        decisions = 0
        with np.load(prediction_dir / (tag + ".npz"), allow_pickle=False) as params:
            for lane, rows in lanes.items():
                matrix = get_matrix(feature_dir, lane, site, rows)
                for k in range(5):
                    indices = [j for j, r in enumerate(rows) if r["fold"] == k]
                    x = matrix[indices].copy()
                    x -= params[f"mean_{k}"]
                    x /= params[f"scale_{k}"]
                    logits = (x @ params[f"coef_{k}"].T + params[f"intercept_{k}"]).ravel()
                    gold = [recorded[rows[j]["item_id"]] for j in indices]
                    assert all(int(g["fold"]) == k for g in gold)
                    max_difference = max(
                        max_difference, float(np.max(np.abs(logits - [float(g["score"]) for g in gold])))
                    )
                    decisions += int(np.sum((logits >= params[f"threshold_{k}"]) == [int(g["decision"]) for g in gold]))
        assert max_difference < 1e-7 and decisions == len(all_rows)
        replay[site] = {"matching_decisions": decisions, "max_absolute_logit_difference": max_difference}
    return {
        "adapter_sha256": selected["adapter_sha256"],
        "initial_banks": banks,
        "folds": splits,
        "distinct_initial_scenes": len({r["scene_id"] for r in all_rows.values()}),
        "held_out_score_replay": replay,
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("audit", choices=("runtime", "packages", "training", "initial"))
    parser.add_argument("--role", choices=("policy", "render", "probe", "operations"))
    parser.add_argument("--record", action="store_true", help="Preserve the original run audit once.")
    args = parser.parse_args()
    if args.audit == "packages":
        print(json.dumps(packages(args.role)))
        return
    result = {"runtime": runtime, "training": training, "initial": initial}[args.audit]()
    if args.record:
        path = RUN / "reproducibility" / f"{args.audit}_audit.json"
        locked(path, result)
        print(local_path(path))
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
