"""Continue the fixed v10 ACT-only M0 from its verified 4000-update AdamW state."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from t3p_common import ACT, HERE, ROOT, RUN, SEED, exclusive, lines, lock_spec, notify_progress, read, sha, write_json
import t3p_protocol as protocol

EXT = ROOT / "runs/three_object_selective_v10_m0_extension_v1"
ORIGIN = RUN / "training/M0"
TRAIN = EXT / "training/M0"
BLOCK = 4000
ENDPOINTS = (8000, 12000)
LR = 2e-5


def milestone(key, title, result):
    lock_spec(EXT / "milestones" / f"{key}.json", dict(complete=True, title=title, result=result))
    print("Reporting", key, notify_progress(EXT), flush=True)


def plan(rows):
    """Reconstruct the original draws before continuing both unfinished shuffles."""
    rng = np.random.default_rng(SEED)
    grids = [np.arange(0, x["n_actions"] - 9, 5) for x in rows]
    remaining = {tr: [] for tr in "AB"}
    queues = {tr: [[] for _ in rows] for tr in "AB"}
    for stop in (BLOCK, *ENDPOINTS):
        batches = [[] for _ in range(BLOCK)]
        for tr in "AB":
            order = remaining[tr]
            while len(order) < BLOCK * 16:
                order.extend(rng.permutation(len(rows)).tolist())
            remaining[tr] = order[BLOCK * 16 :]
            for i, k in enumerate(order[: BLOCK * 16]):
                if not queues[tr][k]:
                    queues[tr][k] = rng.permutation(grids[k]).tolist()
                batches[i // 16].append(["motor", tr, k, queues[tr][k].pop()])
        block = "".join(json.dumps(b, separators=(",", ":")) + "\n" for b in batches).encode()
        if stop == BLOCK:
            assert block == (ORIGIN / "samples.jsonl").read_bytes()
        yield block


def check_state(path, step, cfg_hash, cfg, adapter=None):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["step"] == step and state["config"] == cfg_hash
    names = cfg["lora"]["trainable_parameter_names"]
    assert names == list(state["weights"])
    assert sum(t.numel() for t in state["weights"].values()) == 37812736
    opt = state["optimizer"]
    (group,) = opt["param_groups"]
    assert group["lr"] == LR and group["params"] == list(range(len(names)))
    assert group["weight_decay"] == cfg["decay"] and len(opt["state"]) == 902
    for i, buf in opt["state"].items():
        assert int(buf["step"]) == step
        assert buf["exp_avg"].shape == buf["exp_avg_sq"].shape == state["weights"][names[i]].shape
        assert all(torch.isfinite(buf[k]).all() for k in ("exp_avg", "exp_avg_sq"))
    assert all(torch.isfinite(v).all() for v in state["weights"].values())
    if adapter:
        pack = torch.load(adapter, map_location="cpu", weights_only=False)
        assert pack["metadata"]["step"] == step and pack["state_dict"].keys() == state["weights"].keys()
        assert all(torch.equal(val, pack["state_dict"][k]) for k, val in state["weights"].items())
    return state


def prepare():
    protocol.verify()
    old = read(ORIGIN / "config.json")
    chosen = read(RUN / "selection/M0.json")
    audit = read(RUN / "input_audit.json")
    assert chosen["step"] == old["steps"] == BLOCK and old["input_sha"] == sha(RUN / "input_audit.json")
    assert old["schedule_sha"] == sha(ORIGIN / "samples.jsonl")
    assert all(sha(HERE / f) == h for f, h in old["source"].items())
    assert chosen["sha256"] == sha(ROOT / chosen["adapter"]) == read(ORIGIN / "completed.json")["adapter_hashes"]["4000"]
    assert old["batch"] == 32 and old["micro"] == 16 and old["seed"] == SEED and old["clip"] == 1.0
    assert old["lr_peak"] * old["cosine_floor"] == LR == read(ORIGIN / "progress.json")["lr"]
    rows = lines(ACT)
    assert len(rows) == 567 and all(r["split"] == "train" and r["stage"] in ("S1", "S2") for r in rows)
    with ThreadPoolExecutor(6) as pool:
        assert all(pool.map(lambda r: sha(ROOT / r["episode"]) == r["episode_sha256"], rows))
    assert sha(ROOT / ".cache/openpi/big_vision/paligemma_tokenizer.model") == audit["tokenizer"]["sha256"]
    for file, info in audit["checkpoint"].items():
        assert sha(ROOT / "checkpoints/pi05_libero_pytorch" / file) == info["sha256"]
    check_state(ORIGIN / "recovery.pt", BLOCK, sha(ORIGIN / "config.json"), old, ROOT / chosen["adapter"])
    prefix = lines(ORIGIN / "training.jsonl")
    assert [r["step"] for r in prefix] == list(range(1, BLOCK + 1)) and prefix[-1]["lr"] == LR
    blocks = list(plan(rows))
    full = b"".join(blocks)
    digest = hashlib.sha256(full).hexdigest()
    cfg = {k: v for k, v in old.items() if k not in ("steps", "source", "sampling", "schedule_sha", "upstream")}
    cfg.update(
        steps=ENDPOINTS[-1], schedule_sha=digest, upstream=chosen,
        upstream_config=sha(ORIGIN / "config.json"), upstream_recovery=sha(ORIGIN / "recovery.pt"),
        upstream_history=sha(ORIGIN / "training.jsonl"), original_protocol=sha(RUN / "frozen_protocol.json"),
        flow_seed="20261222 + cumulative update",
        schedule="original warmup+cosine through update 4000, then constant 2e-5 without restart",
        continuation_lr=LR, validation_steps=list(ENDPOINTS), validation_split="validation",
        selection="highest S4 ACT success count over 4000, 8000, 12000, earliest tie",
        per_block_sha=[hashlib.sha256(b).hexdigest() for b in blocks],
        source={**old["source"], Path(__file__).name: sha(Path(__file__))},
    )
    lock_spec(TRAIN / "config.json", cfg)
    samples = TRAIN / "samples.jsonl"
    if not samples.exists():
        tmp = samples.with_suffix(".partial")
        tmp.write_bytes(full)
        tmp.replace(samples)
    assert sha(samples) == digest
    with patch.object(protocol, "RUN", EXT):
        for step in (BLOCK, *ENDPOINTS):
            stats = protocol.check_sampling("M0", step)
            if step == BLOCK:
                assert stats == read(RUN / "checks/M0_sampling.json")
            lock_spec(TRAIN / f"sampling_{step:05d}.json", stats)
            print(step, stats, flush=True)
    lock_spec(EXT / "preflight.json", dict(prefix_byte_identical=True, optimizer_entries=902, episodes=len(rows),
              adapter=chosen["sha256"], verified_config=sha(TRAIN / "config.json"), sampling=digest))


def verify_config():
    protocol.verify()
    cfg = read(TRAIN / "config.json")
    assert read(EXT / "preflight.json")["verified_config"] == sha(TRAIN / "config.json")
    assert cfg["schedule_sha"] == sha(TRAIN / "samples.jsonl")
    assert cfg["upstream_config"] == sha(ORIGIN / "config.json")
    assert cfg["upstream_recovery"] == sha(ORIGIN / "recovery.pt")
    assert cfg["upstream_history"] == sha(ORIGIN / "training.jsonl")
    assert all(sha(HERE / f) == h for f, h in cfg["source"].items())
    return cfg


def paused():
    return any((p / "pause_requested.json").exists() for p in (RUN, EXT))


def train(target, smoke=False):
    import cv2
    import torch
    from t3p_train import sample, load_policy, install, tensor_batch, gradient_groups, loss_matrix
    from motor_lora import frozen_parameter_digest, save_adapter

    cfg = verify_config()
    out = EXT / "smoke/train" if smoke else TRAIN
    out.mkdir(exist_ok=True, parents=True)
    stop = BLOCK + 1 if smoke else target
    done = out / f"completed_{stop:05d}.json"
    adapter = out / f"adapter_{stop:05d}.pt"
    end_state = out / f"recovery_{stop:05d}.pt"
    if done.exists():
        receipt = read(done)
        assert receipt["adapter_sha"] == sha(adapter) and receipt["recovery_sha"] == sha(end_state)
        return receipt
    if paused():
        raise SystemExit(75)
    parent = BLOCK if smoke else target - BLOCK
    if parent == BLOCK:
        path, cfg_hash = ORIGIN / "recovery.pt", cfg["upstream_config"]
    else:
        assert (EXT / "evaluation/validation" / f"M0_{parent:05d}/verified.json").is_file()
        path, cfg_hash = out / f"recovery_{parent:05d}.pt", sha(TRAIN / "config.json")
        assert sha(path) == read(out / f"completed_{parent:05d}.json")["recovery_sha"]
    rolling = out / f"latest_to_{stop:05d}.pt"
    if rolling.exists() or end_state.exists():
        path = end_state if end_state.exists() else rolling
        cfg_hash = sha(TRAIN / "config.json")
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    policy, policy_cfg = load_policy()
    assert policy_cfg.model.action_horizon == 10
    model = policy._model
    assert frozen_parameter_digest(model) == cfg["base_sha"]
    assert install(model, "all", 16, 32.0) == cfg["lora"]
    model.eval()
    before = frozen_parameter_digest(model)
    named = {k: p for k, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(named.values(), lr=LR, weight_decay=cfg["decay"])
    state = torch.load(path, map_location="cpu", weights_only=False)
    start = state["step"]
    assert parent <= start <= stop and state["config"] == cfg_hash
    assert list(named) == list(state["weights"]) == cfg["lora"]["trainable_parameter_names"]
    with torch.no_grad():
        for name, param in named.items():
            param.copy_(state["weights"][name])
    opt.load_state_dict(state["optimizer"])
    assert len(opt.state) == 902 and opt.param_groups[0]["lr"] == LR
    assert all(buf["step"].item() == start for buf in opt.state.values())
    torch.random.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    del state
    print("Resuming", start, "through", stop, "lr", LR, "smoke", smoke, flush=True)
    schedule = lines(TRAIN / "samples.jsonl")
    rows = {"motor": lines(ACT)}
    log_path = out / "training.jsonl"
    if not log_path.exists():
        assert start == BLOCK
        log_path.write_bytes((ORIGIN / "training.jsonl").read_bytes())
    history = log_path.read_bytes().splitlines(keepends=True)[:start]
    assert [json.loads(x)["step"] for x in history] == list(range(1, start + 1))
    assert hashlib.sha256(b"".join(history[:BLOCK])).hexdigest() == cfg["upstream_history"]
    tmp = log_path.with_suffix(".partial")
    tmp.write_bytes(b"".join(history))
    tmp.replace(log_path)

    def save(step):
        dst = end_state if step == stop else rolling
        tmp = dst.with_suffix(".partial")
        torch.save(dict(step=step, config=sha(TRAIN / "config.json"), weights={k: p.detach().cpu() for k, p in named.items()},
                        optimizer=opt.state_dict(), rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), tmp)
        tmp.replace(dst)

    with ThreadPoolExecutor(6) as pool, log_path.open("a", buffering=1) as log:
        def prepare_batch(i):
            return [pool.submit(sample, policy, rows, x) for x in schedule[i]]
        pending = prepare_batch(start) if start < stop else []
        for step in range(start + 1, stop + 1):
            items = [f.result() for f in pending]
            if step < stop:
                pending = prepare_batch(step)
            torch.manual_seed(SEED + step)
            noise = model.sample_noise((32, 10, 32), "cuda")
            tm = model.sample_time(32, "cuda")
            opt.zero_grad(set_to_none=True)
            losses = []
            for off in (0, 16):
                obs, actions = tensor_batch(items[off : off + 16])
                loss = loss_matrix(model, obs, actions, "all", noise=noise[off : off + 16], time=tm[off : off + 16]).mean()
                (loss * 0.5).backward()
                losses.append(loss.detach())
            if step in (start + 1, stop):
                norms = gradient_groups(model)["norms"]
                assert all(norms[k] > 0 for k in ("vision", "language", "ae"))
                write_json(out / f"grad_{step}.json", norms)
            norm = torch.nn.utils.clip_grad_norm_(named.values(), 1., error_if_nonfinite=True)
            opt.step()
            value = float(torch.stack(losses).mean())
            assert math.isfinite(value) and opt.param_groups[0]["lr"] == LR
            rec = dict(step=step, loss=value, components=[value], grad_norm=float(norm), lr=LR, unix=time.time())
            if not smoke and step == BLOCK + 1:
                ref = read(EXT / "smoke/train/progress.json")
                assert abs(value - ref["loss"]) < 1e-5 and abs(float(norm) - ref["grad_norm"]) < 1e-5
            log.write(json.dumps(rec) + "\n")
            pause = paused()
            if step == stop or step % 200 == 0 or pause:
                save(step)
            if step in (start + 1, stop) or step % 25 == 0 or pause:
                write_json(out / "progress.json", rec)
                print(rec, flush=True)
            if pause and step < stop:
                raise SystemExit(75)
    assert frozen_parameter_digest(model) == before
    save_adapter(adapter, model, {**cfg, "step": stop})
    check_state(end_state, stop, sha(TRAIN / "config.json"), cfg, adapter)
    records = lines(log_path)
    assert [r["step"] for r in records] == list(range(1, stop + 1))
    assert all(r["lr"] == LR and math.isfinite(r["loss"]) for r in records[BLOCK:])
    receipt = dict(step=stop, resumed_from=parent, samples=stop * 32, adapter_sha=sha(adapter),
                   recovery_sha=sha(end_state), frozen_verified=True, lr=LR,
                   last100=float(np.mean([r["loss"] for r in records[-100:]])))
    lock_spec(done, receipt)
    print(receipt, flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("prepare", "smoke", "8000", "12000"))
    args = parser.parse_args()
    with exclusive(EXT / "train.lock"):
        if args.job == "prepare":
            prepare()
        elif args.job == "smoke":
            train(ENDPOINTS[0], smoke=True)
        else:
            step = int(args.job)
            stats = train(step)
            milestone(f"train_{step}", f"M0 누적 {step:,}회 학습 및 가중치 검증 완료", stats)

