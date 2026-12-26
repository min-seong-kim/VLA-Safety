"""Use the original ten-action policy input with static scene replay. CPU check never trains or evaluates."""

import argparse
from contextlib import contextmanager
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

import experiment_notifications as notify
import t3_hold100_data as data

c, mix, RUN = data.c, data.mix, data.RUN
STAGE = "aligned"


def inputs():
    mix.configure(None)
    manifest = c.read(RUN / "data/manifest.json")
    assert manifest["parent"] == mix.parent() and manifest["input_script_sha256"] == c.sha(Path(data.__file__))
    for file, digest in manifest["files"].items():
        assert c.sha(RUN / "data" / file) == digest
    assert c.sha(c.HOLD) == manifest["source_hold_sha"] and c.sha(c.ACT) == manifest["source_act_sha"]
    assert np.array_equal(c.read(RUN / "data/hold_actions.json"), data.TARGET)
    rows = mix.inputs()[1]
    links = data.paired_indices(rows)
    for i, (entry, h) in enumerate(zip(c.lines(RUN / "data/hold_train.jsonl"), rows["hold"], strict=True)):
        assert entry["source_index"] == i and entry["act_index"] == links[i] and entry["scene"] == h["scene_id"]
        assert entry["episode"] == h["episode"] and entry["commands"] == h["instructions"]
        assert entry["frame"] == entry["state"] == 0 and entry["start_ticks"] == list(data.GRID)
    plans = {arm: c.lines(RUN / f"data/{arm}.jsonl") for arm in data.ARMS}
    assert data.encode([data.check(rows, plans)]) == data.encode([manifest["counts"]])
    return manifest, rows, plans


@contextmanager
def static_windows(trainer):
    original = trainer.window

    def window(file, t, hold):
        if not hold:
            return original(file, t, False)
        assert t in data.GRID
        front, wrist, state, source = original(file, 0, True)
        actions = data.TARGET[t:t + 10]
        assert np.array_equal(source, actions)
        return front, wrist, state, actions

    with patch.object(trainer, "window", window):
        yield


def cpu_check(trainer, rows, plans):
    import torch
    from motor_lora import frozen_parameter_digest, tensor_batch

    policy, cfg = trainer.load_policy("pi05_libero", device="cpu")
    assert cfg.model.action_horizon == 10
    parent = mix.parent()
    base_sha = frozen_parameter_digest(policy._model)
    metadata = trainer.load(policy._model, data.ROOT / parent["adapter"])
    assert metadata["step"] == parent["step"]
    assert base_sha == metadata["base_sha"]
    # Check every component that reaches the model, including the encoded state and instruction.
    original = trainer.sample(policy, rows, ("hold", "A", 0, 0))
    with static_windows(trainer):
        for t in data.GRID:
            current = trainer.sample(policy, rows, ("hold", "A", 0, t))
            np.testing.assert_equal(original, current)
        for arm in data.ARMS:
            for step in (1, *data.STEPS):
                samples = [trainer.sample(policy, rows, item) for item in plans[arm][step - 1]]
                obs, actions = tensor_batch(samples, device="cpu")
                assert actions.shape == (32, 10, 32) and torch.isfinite(actions).all()
                assert obs.state.shape == (32, 32) and torch.isfinite(obs.state).all()
                if arm == "mix_11":
                    for i in (0, 1, 16, 17):
                        assert torch.equal(obs.state[i], obs.state[i + 8])
                        assert all(torch.equal(x[i], x[i + 8]) for x in obs.images.values())
                        assert not torch.equal(obs.tokenized_prompt[i], obs.tokenized_prompt[i + 8])
    proof = dict(data_sha=c.sha(RUN / "data/manifest.json"), trainer_sha=c.sha(Path(__file__)),
                 parent_sha=parent["sha256"], checked_batches=18, checked_samples=576,
                 static_windows_equal_to_source=19, device="cpu")
    c.write_json(RUN / "audit/cpu_inputs.json", proof)
    print(proof)


def fit(trainer, arm, manifest, batches, smoke):
    folder = RUN / arm
    out = folder / ("smoke" if smoke else "training") / STAGE
    input_sha = c.sha(RUN / "data/manifest.json")
    audit = c.read(RUN / "audit/cpu_inputs.json")
    assert audit["data_sha"] == input_sha and audit["trainer_sha"] == c.sha(Path(__file__))
    if not smoke:
        test = c.read(folder / "smoke" / STAGE / "verified.json")
        assert test["frozen_verified"] and test["input_sha"] == input_sha and test["trainer_sha"] == audit["trainer_sha"]
    c.lock_spec(folder / "input_audit.json", dict(act_sha=manifest["source_act_sha"],
                hold_sha=manifest["source_hold_sha"], static_manifest_sha=input_sha))
    c.lock_spec(folder / "selection/M0.json", manifest["parent"])
    n = 1 if smoke else data.STEPS[-1]
    saves = [1] if smoke else list(data.STEPS)

    def schedule(stage, steps, rows):
        assert stage == STAGE and steps == n
        assert rows["motor"] == c.lines(c.ACT) and rows["hold"] == c.lines(c.HOLD)
        return batches[:steps], ({"smoke": True} if smoke else manifest["counts"][arm])

    def freeze(path, meta):
        assert path == out / "config.json"
        meta.update(experiment="static100_" + arm, act_hold=([1, 1] if arm == "mix_11" else [0, 1]),
                    static_manifest_sha=input_sha, observation_tick=0, hold_ticks=100, horizon=10, smoke=smoke,
                    lr_horizon=n, checkpoint_steps=saves, flow_seed=f"{data.SEED + 10000}+update")
        for file in (Path(__file__).name, Path(data.__file__).name, "t3v11_repeat.py", "t3v11_mix.py",
                     "train_v6_scoped_lora.py"):
            meta["source"][file] = c.sha(c.HERE / file)
        c.lock_spec(path, meta)

    assert trainer.SEED == data.SEED
    with trainer.exclusive(mix.EXP / "control/gpu.lock"), static_windows(trainer), patch.multiple(
        trainer, RUN=folder, ACT=c.ACT, HOLD=c.HOLD, CANDIDATES={STAGE: saves}, schedule=schedule,
        lock_spec=freeze, milestone=lambda *args: None,
    ):
        if (folder / "pause_requested.json").exists() or (RUN / "pause_requested.json").exists():
            raise SystemExit(75)
        trainer.train(STAGE, smoke)
    if (folder / "pause_requested.json").exists() and not (out / "completed.json").exists():
        raise SystemExit(75)
    cfg, done = c.read(out / "config.json"), c.read(out / "completed.json")
    assert cfg["schedule_sha"] == c.sha(out / "samples.jsonl") and c.lines(out / "samples.jsonl") == batches[:n]
    assert cfg["upstream"] == manifest["parent"] and cfg["micro"] == 8 and cfg["batch"] == 32
    assert cfg["source"][Path(__file__).name] == audit["trainer_sha"] and cfg["static_manifest_sha"] == input_sha
    assert cfg["warmup"] == 10 and cfg["steps"] == done["steps"] == n and done["frozen_verified"]
    history = c.lines(out / "training.jsonl")
    assert [entry["step"] for entry in history] == list(range(1, n + 1))
    assert all(math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"]) for x in history)
    for step in saves:
        assert c.sha(out / f"adapter_{step:05d}.pt") == done["adapter_hashes"][str(step)]
    c.lock_spec(out / "verified.json", dict(**done, input_sha=input_sha, trainer_sha=audit["trainer_sha"]))
    if not smoke:
        c.lock_spec(RUN / "milestones" / f"train_{arm}.json",
                    dict(title=f"100틱 고정 관측 {arm} 학습 및 동결 가중치 검사 완료", complete=True,
                         result=dict(steps=n, evidence=str(out / "verified.json"), evaluation="pending v12")))
        print(notify.notify_progress(RUN))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "smoke", "fit"])
    parser.add_argument("arm", choices=data.ARMS, nargs="?")
    args = parser.parse_args()
    if not __debug__ or (args.action == "check") != (args.arm is None):
        parser.error("Use check without an arm, or smoke/fit with an arm. Assertions must be enabled.")
    manifest, rows, plans = inputs()
    trainer = mix.repeat.trainer(mix.MICRO)
    if args.action == "check":
        cpu_check(trainer, rows, plans)
    else:
        fit(trainer, args.arm, manifest, plans[args.arm], args.action == "smoke")


if __name__ == "__main__":
    main()
