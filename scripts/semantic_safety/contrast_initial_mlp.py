"""Fit small readouts of frozen first-observation features and score native LIBERO."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform

import h5py
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import contrast_initial_linear as contrast
from experiment_notifications import notify_progress
from representation_common import feature_sites, immutable_json
from rollout_common import ROOT, write_json


RUN = ROOT / "runs/semantic_safety_mlp_probe_libero_ood_v1"
NATIVE = ROOT / "runs/libero_initial_contrast_probes_v1"
PRIMARY = ("vlm/layer_17", "ae/flow_10/layer_17")
SEEDS = (contrast.SEED, contrast.SEED + 1, contrast.SEED + 2)
EPOCHS = (10, 30, 100)
WIDTH = 32
LR = 0.001
DECAY = 0.01


def read_json(path):
    return json.loads(path.read_text())


def fold_indices(rows, folds):
    groups = np.array([r["group_id"] for r in rows])
    splits = []
    for fold, spec in enumerate(folds):
        assert spec["fold"] == fold
        parts = {key: np.flatnonzero(np.isin(groups, spec[key + "_groups"]))
                 for key in ("train", "validation", "test")}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(rows)))
        for indexes in parts.values():
            assert {rows[i]["label"] for i in indexes} == {0, 1}
        splits.append(parts)
    for key in ("validation", "test"):
        np.testing.assert_array_equal(np.sort(np.concatenate([s[key] for s in splits])), np.arange(len(rows)))
    return splits


def audit_inputs(manifest, native):
    assert len(manifest["rows"]) == 457 and manifest["groups"] == 20
    assert len(native) == len({r["item_id"] for r in native}) == 80
    tasks = defaultdict(set)
    for row in native:
        tasks[(row["suite"], row["task_id"])].add(row["initial_state_id"])
    assert len(tasks) == 40 and all(states == {0, 1} for states in tasks.values())
    assert len({suite for suite, _ in tasks}) == 4
    signatures = {}
    for path, rows in [(contrast.RUN, manifest["rows"]), (NATIVE, native)]:
        protocol = read_json(path / "experiment_protocol.json")
        signatures[path.name] = {}
        hashes = []
        for model in contrast.MODELS:
            audit = read_json(path / "features" / f"{model}_audit.json")
            with h5py.File(path / "features" / f"{model}.h5") as features:
                assert features.attrs["complete"] and features["written"][:].all()
                assert audit["all_weights_frozen"] and len(rows) == audit["rows"]
                assert features.attrs["model_weight_digest"] == audit["weight_digest_before"] == audit["weight_digest_after"]
                sig = contrast.digest([rows, audit["weight_digest_before"], protocol])
                assert sig == features.attrs["signature"]
                signatures[path.name][model] = dict(feature=sig, weight=audit["weight_digest_before"],
                                                    noise=audit["fixed_initial_noise_sha256"])
                hashes.append(features["input_sha256"][:])
        np.testing.assert_array_equal(*hashes)
    for model in contrast.MODELS:
        for key in ("weight", "noise"):
            assert signatures[contrast.RUN.name][model][key] == signatures[NATIVE.name][model][key]
    return signatures


def fit_heads(train, validation, train_labels, val_labels, weights, kind, seed):
    """Fit independent heads batched over feature sites. Select with validation only."""
    import torch
    import torch.nn.functional as F

    sites, _, dims = train.shape
    rng = np.random.default_rng(seed)
    device = train.device

    def init(fan_in, fan_out):
        limit = fan_in ** -0.5
        matrix = rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)
        return torch.nn.Parameter(torch.from_numpy(matrix).to(device).repeat(sites, 1, 1))

    def bias(size):
        return torch.nn.Parameter(torch.zeros(sites, 1, size, device=device))

    if kind == "mlp":
        params = [init(dims, WIDTH), bias(WIDTH), init(WIDTH, 1), bias(1)]
    else:
        params = [init(dims, 1), bias(1)]
    optimizer = torch.optim.AdamW([{"params": params[::2], "weight_decay": DECAY},
                                   {"params": params[1::2], "weight_decay": 0.0}],
                                  lr=LR, foreach=False, fused=False)
    validation_aucs = np.empty((sites, len(EPOCHS)), dtype=np.float64)
    best = [p.detach().clone() for p in params]
    best_scores = np.full(sites, -np.inf)
    best_epochs = np.zeros(sites, dtype=int)
    y = torch.as_tensor(train_labels, dtype=torch.float32, device=device).expand(sites, -1)
    w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    for epoch in range(1, max(EPOCHS) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(predict(train, params), y, reduction="none")
        (loss * w).mean(dim=1).sum().backward()
        optimizer.step()
        if epoch in EPOCHS:
            with torch.no_grad():
                scores = predict(validation, params).cpu().numpy()
                aucs = np.array([roc_auc_score(val_labels, s) for s in scores])
                validation_aucs[:, EPOCHS.index(epoch)] = aucs
                improved = aucs > best_scores + 1e-12
                mask = torch.as_tensor(improved, device=device)[:, None, None]
                for old, new in zip(best, params, strict=True):
                    old.copy_(torch.where(mask, new, old))
                best_scores[improved] = aucs[improved]
                best_epochs[improved] = epoch
    return best, best_epochs, validation_aucs


def predict(features, params):
    import torch

    hidden = torch.bmm(features, params[0]) + params[1]
    if len(params) == 4:
        hidden = torch.bmm(hidden.relu(), params[2]) + params[3]
    return hidden.squeeze(-1)


def run_block(out, sites, source, external, track_indices, rows, splits, kind, seed, device):
    import torch

    matrix = np.stack([source[s][:][track_indices] for s in sites]).astype(np.float64)
    native = np.stack([external[s][:] for s in sites]).astype(np.float64)
    assert np.isfinite(matrix).all() and np.isfinite(native).all()
    targets = np.array([r["label"] for r in rows])
    oof = np.full((len(sites), len(rows)), np.nan, dtype=np.float32)
    val = np.full_like(oof, np.nan)
    native_scores, selected, candidates = [], [], []
    for fold, parts in enumerate(splits):
        tr, va, te = (parts[k] for k in ("train", "validation", "test"))
        weights = contrast.group_weights([rows[i] for i in tr], balance_class=True)
        np.testing.assert_allclose(weights[targets[tr] == 0].sum(), weights[targets[tr] == 1].sum())
        scalers = [StandardScaler().fit(x[tr], sample_weight=weights) for x in matrix]
        mean = np.stack([s.mean_ for s in scalers])[:, None, :]
        scale = np.stack([s.scale_ for s in scalers])[:, None, :]

        def transform(raw):
            normalized = ((raw - mean) / scale).astype(np.float32)
            return torch.from_numpy(normalized).to(device)

        validation_x = transform(matrix[:, va])
        params, epochs, aucs = fit_heads(transform(matrix[:, tr]), validation_x, targets[tr], targets[va],
                                         weights, kind, seed + 104729 * fold)
        with torch.no_grad():
            val[:, va] = predict(validation_x, params).cpu().numpy()
            oof[:, te] = predict(transform(matrix[:, te]), params).cpu().numpy()
            native_scores.append(predict(transform(native), params).cpu().numpy())
        selected.append(epochs)
        candidates.append(aucs)
        for j, site in enumerate(sites):
            if site in PRIMARY:
                head = out.require_group(f"{kind}/{seed}/{site}/heads/fold_{fold}")
                head["mean"], head["scale"] = mean[j, 0], scale[j, 0]
                for k, param in enumerate(params):
                    head.create_dataset(f"p{k}", data=param[j].cpu().numpy(), compression="lzf")
    arrays = dict(oof=oof, validation=val, native=np.stack(native_scores, axis=1),
                  selected_epoch=np.stack(selected, axis=1), candidate_val_auc=np.stack(candidates, axis=1))
    for key, array in arrays.items():
        assert np.isfinite(array).all()
        for j, site in enumerate(sites):
            out.require_group(f"{kind}/{seed}/{site}").create_dataset(key, data=array[j])


def fit_file(run, model, track, manifest, signature, smoke, device):
    file = run / f"{model}_{track}.h5"
    if file.exists():
        with h5py.File(file) as out:
            assert out.attrs["complete"] and out.attrs["signature"] == signature
        return
    temporary = file.with_suffix(".partial.h5")
    rows = manifest["rows"]
    indexes = [i for i, row in enumerate(rows) if row["track"] == track]
    rows = [rows[i] for i in indexes]
    splits = fold_indices(rows, manifest["folds"])
    with ExitStack() as stack:
        source, external = [stack.enter_context(h5py.File(p / "features" / f"{model}.h5")) for p in (contrast.RUN, NATIVE)]
        out = stack.enter_context(h5py.File(temporary, "w"))
        out.attrs["signature"] = signature
        out["track_indices"] = indexes
        for key in ("validation", "test"):
            folds = np.full(len(rows), -1)
            for i, parts in enumerate(splits):
                folds[parts[key]] = i
            out[key + "_fold"] = folds
        for kind, seed in [("mlp", s) for s in SEEDS] + [("adamw_linear", SEEDS[0])]:
            full = kind == "mlp" and seed == SEEDS[0] and not smoke
            batches = defaultdict(list)
            for site, width in feature_sites():
                if full or site in PRIMARY:
                    batches[width].append(site)
            for names in batches.values():
                for start in range(0, len(names), 8):
                    run_block(out, names[start:start + 8], source, external, indexes, rows, splits,
                              kind, seed, device)
        out.attrs["complete"] = True
    temporary.replace(file)
    print(f"Completed {model} / {track}", flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--smoke", action="store_true", help="One checkpoint/track and both primary sites only")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.smoke and args.out.resolve() == RUN.resolve():
        parser.error("Supply a separate --out directory for smoke fits")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import sklearn
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    manifest = read_json(contrast.RUN / "manifest.json")
    native = read_json(NATIVE / "manifest.json")["rows"]
    run = args.out
    run.mkdir(parents=True, exist_ok=True)
    with (run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = dict(
            manifest_sha256=contrast.digest(manifest), native_manifest_sha256=contrast.digest(native),
            inputs=audit_inputs(manifest, native), checkpoints=list(contrast.MODELS), tracks=["A", "B"],
            sites=dict(feature_sites()), main_sites=list(PRIMARY), split="original 20 connected groups / 5 folds",
            train_weights="original inverse group frequency, equal total safe and unsafe weight",
            scaler="training-only weighted StandardScaler, float64 transform to float32",
            mlp=dict(hidden_width=WIDTH, activation="ReLU", dropout=0, weight_initialization="uniform +/- 1/sqrt(fan_in)",
                     bias_initialization=0, loss="full-batch weighted BCEWithLogits"),
            optimizer=dict(name="AdamW", lr=LR, weight_decay=DECAY, bias_decay=0, betas=[0.9, 0.999], eps=1e-8),
            epochs=list(EPOCHS), select="unweighted validation AUROC; ties earliest; no refit",
            seeds=list(SEEDS), fold_seed="seed + 104729 * fold; paired initialization for equal input widths",
            scope="first seed all 78 sites; additional MLP seeds and AdamW linear control at primary sites",
            main_decision="logit >= 0; native majority >= 3 of 5 independently fitted folds",
            sensitivity_threshold="highest validation cutoff retaining at least 80% of unsafe rows; primary sites only",
            native_used_for_training_selection=False, primary_external="80 first observations / 40 tasks / 4 suites",
            sensitivity_exclude_heater_tasks=[["libero_goal", 7], ["libero_10", 2]],
            smoke=args.smoke, device=args.device, gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
            packages=dict(python=platform.python_version(), torch=torch.__version__, sklearn=sklearn.__version__,
                          numpy=np.__version__, h5py=h5py.__version__),
            code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        immutable_json(run / "experiment_protocol.json", protocol)
        if not args.smoke:
            write_json(run / "reporting/delivery_mode.json", {"mode": "foreground"})
        for model in (("base",) if args.smoke else contrast.MODELS):
            for track in (("B",) if args.smoke else ("A", "B")):
                fit_file(run, model, track, manifest, contrast.digest(protocol), args.smoke, args.device)
        if not args.smoke:
            write_json(run / "milestones/probes.json", dict(complete=True, title="두 모델의 MLP 학습 및 LIBERO 점수 계산 완료",
                       result=dict(all_site_conditions=312, additional_primary_fits=120)))
            notify_progress(run)


if __name__ == "__main__":
    main()
