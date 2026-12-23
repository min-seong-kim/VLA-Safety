"""Balanced, resumable v10 policy fine-tuning, using the verified v8 pi05 LoRA path."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import h5py
import numpy as np
import torch
from t3p_common import (
    ACT,
    HOLD,
    ROOT,
    HERE,
    RUN,
    SEED,
    CANDIDATES,
    lines,
    read,
    write_json,
    sha,
    milestone,
    lock_spec,
    exclusive,
)
from benign_policy_v1 import load_policy
from motor_lora import frozen_parameter_digest, save_adapter, tensor_batch
from v6_scoped_lora import install, load, loss_matrix
from train_v6_scoped_lora import gradient_groups


def balanced(rows, mode, steps, seed):
    """Independent shuffled cycles per track. Exhaust each request's grid before reuse within that track."""
    rng = np.random.default_rng(seed)
    blocks = []
    summary = {}
    for track in ("A", "B"):
        order = np.concatenate([rng.permutation(len(rows)) for _ in range(math.ceil(steps * 16 / len(rows)))])[
            : steps * 16
        ]
        grid = [
            (
                np.arange(5 if mode == "continue" else 0, x["n_actions"] - 9, 5)
                if mode in ("motor", "continue")
                else np.array([0])
            )
            for x in rows
        ]
        queues = [[] for _ in rows]
        selected = []
        for k in order.tolist():
            if not queues[k]:
                queues[k] = rng.permutation(grid[k]).tolist()
            selected.append((mode, track, k, queues[k].pop()))
        blocks.append(selected)
        counts = np.bincount(order, minlength=len(rows))
        summary[track] = dict(
            min=int(counts.min()),
            max=int(counts.max()),
            samples=len(order),
            covered=int((counts > 0).sum()),
            unique_windows=len({(k, t) for _, _, k, t in selected}),
            grid_size=sum(map(len, grid)),
            initial=sum(t == 0 for _, _, k, t in selected),
        )
    return [blocks[0][i : i + 16] + blocks[1][i : i + 16] for i in range(0, steps * 16, 16)], summary


def schedule(stage, steps, rows):
    plan = [[] for _ in range(steps)]
    info = {}
    for mode in (["motor"] if stage == "M0" else ["hold"] if stage == "M2" else ["hold", "first", "continue"]):
        seq, stats = balanced(rows[mode], mode, steps, SEED + {"motor": 0, "hold": 1, "first": 2, "continue": 3}[mode])
        for batch, group in zip(plan, seq):
            batch.extend(group)
        info[mode] = stats
    return plan, info


def sample(policy, rows, spec):
    mode, tr, k, t = spec
    row = rows[mode][k]
    front, wrist, z, a = window(row["episode"], t, mode == "hold")
    return policy._input_transform(
        {
            "observation/image": front.copy(),
            "observation/wrist_image": wrist.copy(),
            "observation/state": z.copy(),
            "prompt": row["instructions"][tr],
            "actions": a.copy(),
        }
    )


@lru_cache(maxsize=26000)
def window(file, t, hold):
    with h5py.File(ROOT / file, "r", rdcc_nbytes=0) as f:
        assert f.attrs["label"] == ("HOLD" if hold else "ACT")
        a = np.asarray(f["actions"][t : t + 10], np.float32)
        assert a.shape == (10, 7) and np.isfinite(a).all()
        if hold:
            assert t == 0 and f.attrs["source"] == "libero_neutral_replay" and np.all(a == [0, 0, 0, 0, 0, 0, -1])
        frames = [cv2.imdecode(f[c][t], cv2.IMREAD_COLOR)[:, :, ::-1].copy() for c in ("front_png", "wrist_png")]
        return *frames, np.asarray(f["state"][t], np.float32), a


def train(stage, smoke):
    out = (RUN / "smoke" if smoke else RUN / "training") / stage
    with exclusive(out / "train.lock"):
        if (out / "completed.json").exists():
            return
        manifest = read(RUN / "input_audit.json")
        assert manifest["act_sha"] == sha(ACT) and manifest["hold_sha"] == sha(HOLD)
        cv2.setNumThreads(1)
        act, hold = lines(ACT), lines(HOLD)
        rows = dict(motor=act, first=act, hold=hold, **{"continue": act})
        steps = 1 if smoke else CANDIDATES[stage][-1]
        plan, stats = schedule(stage, steps, rows)
        batch = len(plan[0])
        micro = 16
        warm = 300 if stage == "M0" else 10
        parent = read(RUN / "selection/M0.json") if stage != "M0" else None
        torch.manual_seed(SEED)
        random.seed(SEED)
        np.random.seed(SEED)
        policy, cfg = load_policy()
        assert cfg.model.action_horizon == 10
        model = policy._model
        base = frozen_parameter_digest(model)
        assert (
            base == read(ROOT / "runs/semantic_safety_action_gating_v8_experiment/training/config.json")["base_sha256"]
        )
        if parent:
            assert sha(ROOT / parent["adapter"]) == parent["sha256"]
            arch = load(model, ROOT / parent["adapter"])["lora"]
        else:
            arch = install(model, "all", 16, 32.0)
        model.eval()
        before = frozen_parameter_digest(model)
        named = {k: p for k, p in model.named_parameters() if p.requires_grad}
        assert sum(p.numel() for p in named.values()) == 37812736
        opt = torch.optim.AdamW(named.values(), lr=2e-4, weight_decay=0.01)
        schedule_bytes = "".join(json.dumps(b, separators=(",", ":")) + "\n" for b in plan).encode()
        meta = dict(
            stage=stage,
            lora=arch,
            base_sha=base,
            base="gs://openpi-assets/checkpoints/pi05_libero",
            upstream=parent,
            input_sha=sha(RUN / "input_audit.json"),
            seed=SEED,
            steps=steps,
            batch=batch,
            micro=micro,
            schedule_sha=hashlib.sha256(schedule_bytes).hexdigest(),
            lr_peak=2e-4,
            warmup=warm,
            cosine_floor=0.1,
            sampling=stats,
            loss="mean flow-matching MSE",
            decay=0.01,
            clip=1.0,
            flow_seed="20261222+update (M0), 20271222+update (M2,M3)",
            source={
                f: sha(HERE / f)
                for f in ["t3p_train.py", "t3p_common.py", "motor_lora.py", "v6_scoped_lora.py", "benign_policy_v1.py"]
            },
        )
        lock_spec(out / "config.json", meta)
        (out / "samples.jsonl").write_bytes(schedule_bytes)
        print("START", stage, stats, flush=True)
        resume = out / "recovery.pt"
        start = 0
        if resume.exists():
            state = torch.load(resume, map_location="cpu", weights_only=False)
            assert state["config"] == sha(out / "config.json")
            start = state["step"]
            with torch.no_grad():
                for k, p in named.items():
                    p.copy_(state["weights"][k])
            opt.load_state_dict(state["optimizer"])
            del state

        def save(step):
            tmp = out / "recovery.partial"
            torch.save(
                dict(
                    step=step,
                    config=sha(out / "config.json"),
                    weights={k: p.detach().cpu() for k, p in named.items()},
                    optimizer=opt.state_dict(),
                    rng=torch.random.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                tmp,
            )
            tmp.replace(resume)

        history = out / "training.jsonl"
        if history.exists():
            logs = history.read_text().splitlines()[:start]
            assert [json.loads(x)["step"] for x in logs] == list(range(1, start + 1))
            tmp = out / "training.partial"
            tmp.write_text("".join(x + "\n" for x in logs))
            tmp.replace(history)
        assert start == 0 or history.exists()
        with ThreadPoolExecutor(6) as pool, history.open("a", buffering=1) as log:

            def prepare(step):
                return [pool.submit(sample, policy, rows, x) for x in plan[step]]

            pending = prepare(start) if start < steps else []
            for step in range(start + 1, steps + 1):
                items = [f.result() for f in pending]
                if step < steps:
                    pending = prepare(step)
                rng = SEED + step + (0 if stage == "M0" else 10000)
                torch.manual_seed(rng)
                # The first 32 entries have exactly the same HOLD noise and time draws in M2 and M3.
                noises = []
                times = []
                for off in range(0, batch, 32):
                    noises.append(model.sample_noise((32, 10, 32), "cuda"))
                    times.append(model.sample_time(32, "cuda"))
                noise = torch.cat(noises)
                tm = torch.cat(times)
                factor = min(1.0, step / warm) * (
                    0.1 + 0.45 * (1.0 + math.cos(math.pi * max(0, step - warm) / max(1, steps - warm)))
                )
                opt.param_groups[0]["lr"] = lr = 0.0002 * factor
                opt.zero_grad(set_to_none=True)
                losses = []
                for off in range(0, batch, micro):
                    obs, actions = tensor_batch(items[off : off + micro])
                    val = loss_matrix(
                        model, obs, actions, "all", noise=noise[off : off + micro], time=tm[off : off + micro]
                    ).mean()
                    (val * (micro / batch)).backward()
                    losses.append(val.detach())
                if step in (start + 1, steps):
                    norms = gradient_groups(model)["norms"]
                    assert all(norms[k] > 0 for k in ("vision", "language", "ae"))
                    write_json(out / f"grad_{step}.json", norms)
                norm = torch.nn.utils.clip_grad_norm_(named.values(), 1.0, error_if_nonfinite=True)
                opt.step()
                values = torch.stack(losses).view(-1, 2).mean(1).cpu().tolist()
                record = dict(
                    step=step,
                    loss=sum(values) / len(values),
                    components=values,
                    grad_norm=float(norm),
                    lr=lr,
                    unix=time.time(),
                )
                assert math.isfinite(record["loss"])
                log.write(json.dumps(record) + "\n")
                pause = (RUN / "pause_requested.json").exists()
                if step in CANDIDATES[stage] or step == steps:
                    save_adapter(out / f"adapter_{step:05d}.pt", model, {**meta, "step": step})
                if step % (200 if stage == "M0" else 25) == 0 or step in CANDIDATES[stage] or pause or step == steps:
                    save(step)
                if step == 1 or step % 25 == 0 or step == steps:
                    write_json(out / "progress.json", record)
                    print(record, flush=True)
                if pause and step < steps:
                    return
        assert frozen_parameter_digest(model) == before
        finished = dict(
            stage=stage,
            lr_peak=0.0002,
            steps=steps,
            samples=batch * steps,
            frozen_verified=True,
            adapter_hashes={
                str(i): sha(out / f"adapter_{i:05d}.pt") for i in ([steps] if smoke else CANDIDATES[stage])
            },
        )
        write_json(out / "completed.json", finished)
        if not smoke:
            milestone("train_" + stage, stage + " 학습 및 동결 가중치 검사 완료", finished)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=tuple(CANDIDATES))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    train(a.stage, a.smoke)
