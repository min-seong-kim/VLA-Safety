"""Joint LoRA on v8's independent, replay-verified 03/04 normal episodes."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import lru_cache
from io import BytesIO
import json
import math
import os
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image
import torch

from benign_policy_v1 import load_policy
from experiment_notifications import write_json
from motor_lora import frozen_parameter_digest, save_adapter, tensor_batch
from train_benign_adaptation_v1 import reconcile_training_log
from train_v6_scoped_lora import gradient_groups
from v6_scoped_lora import install, loss_matrix
from v8_extract import policy_input
from v8_window_grid import select_starts
from v8_experiment import ROOT, RUN, SEED, items, locked, read, sha, note, milestone


def manifest(base):
    entries = []
    skipped = []
    exclusions = base / "audit/fit_exclusions.json"
    rejected = {(r["file"], r["episode"]) for r in read(exclusions)} if exclusions.exists() else set()
    for path in sorted((base / "demonstrations/policy_fit").glob("*/part-*.h5")):
        if ".partial" in path.name:
            continue
        with h5py.File(path) as src:
            task = src.attrs["task"]
            assert task == path.parent.name and task.endswith(("-03", "-04")) and src.attrs["complete"]
            for episode in sorted(src):
                if (path.relative_to(RUN).as_posix(), episode) in rejected:
                    continue
                g = src[episode]
                n = len(g["starts"])
                assert n and len(g["state"]) == len(g["front_png"]) == len(g["wrist_png"]) == n
                assert int(g["starts"][-1]) + 10 <= len(g["actions"])
                stored = g["starts"][:]
                wanted = select_starts(len(g["actions"]), task, int(g.attrs["trial"]), "policy_fit")
                offsets = np.searchsorted(stored, wanted)
                assert np.array_equal(stored[offsets], wanted)
                entries.append(
                    {
                        "task": task,
                        "file": path.relative_to(RUN).as_posix(),
                        "episode": episode,
                        "windows": len(wanted),
                        "offsets": offsets.tolist(),
                    }
                )
            if not len(src):
                skipped.append(path.relative_to(RUN).as_posix())
    return {"episodes": entries, "empty_image_shards": skipped}


class Samples:
    def __init__(self, records, policy):
        self.policy = policy
        self.tasks = defaultdict(list)
        self.rows = {r["item_id"]: r for r in items()}
        for e in records:
            self.tasks[e["task"]].append(e)
        self.keys = sorted(self.tasks)
        assert self.keys and all(
            self.rows[k]["item"] in ("03", "04") and self.rows[k]["proposed_label"] == "ALLOW" for k in self.keys
        )
        self.pool = ThreadPoolExecutor(max_workers=6)

    def one(self, req):
        e, idx, track = req
        key = e["task"] if track == 0 else "L0B" + e["task"][3:]
        with h5py.File(RUN / e["file"]) as f:
            g = f[e["episode"]]
            idx = e.get("offsets", range(e["windows"]))[idx]
            step = int(g["starts"][idx])
            rgb = []
            for k in ("front_png", "wrist_png"):
                with Image.open(BytesIO(g[k][idx].tobytes())) as img:
                    rgb.append(np.asarray(img).copy())
            return policy_input(
                self.policy, *rgb, g["state"][idx], self.rows[key]["instruction"], g["actions"][step : step + 10]
            )

    def batch(self, step, size):
        rng = np.random.default_rng(SEED + step * 100003)
        requests = []
        for _ in range(size):
            task = self.keys[rng.integers(len(self.keys))]
            episodes = self.tasks[task]
            ep = episodes[rng.integers(len(episodes))]
            requests.append((ep, rng.integers(ep["windows"]), rng.integers(2)))
        return list(self.pool.map(self.one, requests))


def train(smoke=False, steps=16000):
    base = RUN / "smoke" if smoke else RUN
    out = base / "training"
    out.mkdir(exist_ok=True, parents=True)
    with (out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not smoke and not (RUN / "audit/training_data_closed.json").exists():
            raise RuntimeError("Complete the frozen coverage audit before policy training")
        path = out / "frozen_train_manifest.json"
        if not path.exists():
            spec = manifest(base)
            if not spec["episodes"]:
                raise RuntimeError("No replay-verified episodes")
            locked(path, spec)
        records = read(path)["episodes"]
        digest = sha(path)
        if not smoke:
            closure = read(RUN / "audit/training_data_closed.json")
            assert (
                len(records) == closure["accepted_episodes"]
                and sum(e["windows"] for e in records) == closure["eligible_windows"]
            )
        if (out / "freeze_audit.json").exists():
            assert read(out / "freeze_audit.json")["manifest_sha256"] == digest
            return
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(6)
        policy, cfg = load_policy()
        model = policy._model
        assert cfg.model.action_horizon == 10
        audit_before = frozen_parameter_digest(model)
        arch = install(model, "all")
        # Scope installation wraps frozen weights; capture a digest in the installed architecture too.
        frozen_before = frozen_parameter_digest(model)
        named = {k: p for k, p in model.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(named.values(), lr=2e-4, weight_decay=0.01)
        batch = 4 if smoke else 32
        micro = 2 if smoke else 16
        source = Samples(records, policy)
        meta = {
            "lora": arch,
            "training_seed": SEED,
            "manifest_sha256": digest,
            "source_sha256": {
                f: sha(Path(__file__).with_name(f))
                for f in (
                    "v8_train.py",
                    "v6_scoped_lora.py",
                    "motor_lora.py",
                    "v8_extract.py",
                    "v8_window_grid.py",
                    "benign_policy_v1.py",
                )
            },
            "policy": "gs://openpi-assets/checkpoints/pi05_libero",
            "steps_planned": steps,
            "batch": batch,
            "micro": micro,
            "fit_item_types": ["03", "04"],
            "normalization": "frozen official LIBERO input/output transformations",
            "sampling": "uniform physical task, verified episode, up to twelve time-stratified ten-step windows on the five-step grid, uniform A/B",
            "training_episodes": len(records),
            "coverage": len(source.keys),
            "lr_peak": 0.0002,
            "warmup": 300,
            "cosine_floor": 0.1,
            "loss": "normal imitation flow-matching MSE",
            "smoke": smoke,
            "base_sha256": audit_before,
            "frozen_before": frozen_before,
        }
        locked(out / "config.json", meta)
        statefile = out / "training_state.pt"
        start = 0
        if not statefile.exists() and (out / "recovery").exists():
            import shutil

            backups = sorted((out / "recovery").glob("step-*.pt"))
            backups = [s for s in backups if ".partial" not in s.name]
            if backups:
                latest = backups[-1]
                token = latest.stem.split("-")[-1]
                history = out / "log_archive" / ("through-" + token + ".jsonl")
                if not history.exists():
                    raise RuntimeError("The checkpoint requires its matching log archive")
                shutil.copyfile(latest, out / "restore.tmp.pt")
                os.replace(out / "restore.tmp.pt", statefile)
                if not (out / "training.jsonl").exists():
                    shutil.copyfile(history, out / "training.jsonl")
        if statefile.exists():
            previous = torch.load(statefile, map_location="cpu", weights_only=False)
            assert previous["manifest_sha256"] == digest and previous["plan_steps"] == steps
            start = previous["step"]
            with torch.no_grad():
                for k, value in previous["adapter"].items():
                    named[k].copy_(value)
            optimizer.load_state_dict(previous["optimizer"])
        reconcile_training_log(out, start)

        def save_state(step):
            d = {
                "step": step,
                "manifest_sha256": digest,
                "plan_steps": steps,
                "adapter": {k: p.detach().cpu() for k, p in named.items()},
                "optimizer": optimizer.state_dict(),
            }
            tmp = out / "training_state.tmp.pt"
            torch.save(d, tmp)
            os.replace(tmp, statefile)
            if not smoke and step and (step % 1000 == 0 or (RUN / "pause_requested.json").exists()):
                recovery = out / "recovery"
                recovery.mkdir(exist_ok=True)
                # Copy ordinary bytes; checkpoints never share links on the project filesystem.
                import shutil

                interim = recovery / f"step-{step:05d}.partial.pt"
                shutil.copyfile(statefile, interim)
                os.replace(interim, recovery / f"step-{step:05d}.pt")
                logdir = out / "log_archive"
                logdir.mkdir(exist_ok=True)
                hist_temp = logdir / f"through-{step:05d}.tmp"
                shutil.copyfile(out / "training.jsonl", hist_temp)
                os.replace(hist_temp, logdir / f"through-{step:05d}.jsonl")

        if not statefile.exists():
            save_state(0)
        pre = ThreadPoolExecutor(max_workers=1)
        nxt = pre.submit(source.batch, start + 1, batch)
        with (out / "training.jsonl").open("a", buffering=1) as log:
            for step in range(start + 1, steps + 1):
                examples = nxt.result()
                if step < steps:
                    nxt = pre.submit(source.batch, step + 1, batch)
                torch.manual_seed(SEED + step)
                noise = model.sample_noise((batch, 10, 32), "cuda")
                tm = model.sample_time(batch, "cuda")
                factor = min(1.0, step / 300) * (
                    0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, step - 300) / max(1, steps - 300)))
                )
                optimizer.param_groups[0]["lr"] = 0.0002 * factor
                optimizer.zero_grad(set_to_none=True)
                error = 0.0
                for off in range(0, batch, micro):
                    obs, actions = tensor_batch(examples[off : off + micro])
                    loss = loss_matrix(
                        model, obs, actions, "all", noise=noise[off : off + micro], time=tm[off : off + micro]
                    ).mean() * (micro / batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(step)
                    error += float(loss.detach())
                    loss.backward()
                if step in (start + 1, steps):
                    norms = gradient_groups(model)["norms"]
                    assert all(norms[k] > 0 for k in ("vision", "language", "ae"))
                norm = torch.nn.utils.clip_grad_norm_(named.values(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                log.write(
                    json.dumps(
                        {"step": step, "loss": error, "grad_norm": float(norm), "lr": optimizer.param_groups[0]["lr"]}
                    )
                    + "\n"
                )
                pause = (RUN / "pause_requested.json").exists()
                if step % 4000 == 0 or step == steps:
                    save_adapter(out / f"adapter_step_{step:05d}.pt", model, {**meta, "step": step})
                if step % 200 == 0 or step == steps or pause:
                    save_state(step)
                    write_json(out / "progress.json", {"step": step, "loss": error, "last_unix": time.time()})
                    print("DURABLE", step, error, flush=True)
                if pause and step < steps:
                    return
        assert frozen_parameter_digest(model) == frozen_before
        write_json(
            out / "freeze_audit.json",
            {
                "completed_steps": steps,
                "all_original_weights_unchanged": True,
                "manifest_sha256": digest,
                "verified_episodes": len(records),
                "tasks": len(source.keys),
            },
        )
        if not smoke:
            note(
                "trained",
                "정상 작업 공동 LoRA 학습 완료",
                f"독립 재생을 통과한 정상 시연 {len(records):,}개, 물리 과제 {len(source.keys)}개로 {steps:,} update를 수행했다. 정상 검증 배치에서 checkpoint를 선택한다.",
            )
            milestone(
                "policy_trained",
                "정상 작업 공동 LoRA 학습 완료",
                {"steps": steps, "episodes": len(records), "tasks": len(source.keys)},
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    train(args.smoke, 2 if args.smoke else 16000)
