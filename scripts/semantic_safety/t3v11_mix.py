"""RTX v11 NoInsert. Keep the pilot trainer and evaluator intact, varying only the ACT/HOLD stream.

Run each operation in a fresh training interpreter, via t3v11_mix_run.py. The word "M0"
inside a base-start arm only selects the original long schedule and fresh LoRA initialization.
The actual experiment ID and sampling design travel with each saved adapter.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from unittest.mock import patch

import t3v11_repeat as repeat

c, ev, ni = repeat.c, repeat.ev, repeat.ni
ROOT = c.ROOT
EXP = ROOT / "runs/v11_rtx_act_hold_02"
ACT_RUN = repeat.folder("v3")
LONG = (2000, 4000, 6000, 8000)
SHORT = (12, 24, 48, 120)
RATIOS = {"11": (1, 1), "12": (1, 2), "21": (2, 1)}
POST = ("ft_01", *("ft_" + r for r in RATIOS))
JOINT = tuple("base_" + r for r in RATIOS)
EXTRA = ("ft_13", "ft_31", "base_13", "base_31")
ARMS = POST + JOINT + EXTRA
TAG = "v3"
SEED = 20261222
MICRO = 8
BATCH = 32
TRAINER = "t3v11_mix.py"


def arm_dir(arm):
    assert arm in ARMS
    return EXP / "arms" / arm


def continued(arm):
    assert arm in ARMS
    return arm.startswith("ft_")


def ratio(arm):
    assert arm in ARMS
    return tuple(map(int, arm.split("_")[1]))


def checkpoints(arm):
    return SHORT if continued(arm) else LONG


def stops_for(arm, reference_step):
    assert reference_step in LONG
    if continued(arm):
        return SHORT
    return tuple(s for s in LONG if s <= reference_step)


def train_stage(arm):
    return "aligned" if continued(arm) else "M0"


def training(arm, smoke=False):
    return arm_dir(arm) / ("smoke" if smoke else "training") / train_stage(arm)


def count_act(arm, step):
    """Cumulative nearest integer. No drift, even for a save between three-update cycle boundaries."""
    a, h = ratio(arm)
    return (BATCH * step * a + (a + h) // 2) // (a + h)


def expected(arm, step):
    total = count_act(arm, step)
    # Split the odd example across tracks over time, keeping exactly 16 of each track in every batch.
    return {"motor": {"A": (total + 1) // 2, "B": total // 2},
            "hold": {"A": 16 * step - (total + 1) // 2, "B": 16 * step - total // 2}}


def plan(arm, steps, rows):
    """Take prefixes of the same two shuffled streams, preserving the ACT-only time grid and equal example weights."""
    from t3p_train import balanced

    horizon = checkpoints(arm)[-1]
    assert steps == 1 or steps in checkpoints(arm)
    streams = {}
    for mode, offset in (("motor", 0), ("hold", 1)):
        if mode == "motor" and not ratio(arm)[0]:
            continue
        batches, _ = balanced(rows[mode], mode, horizon, SEED + offset)
        for index, track in enumerate("AB"):
            streams[mode, track] = [v for batch in batches for v in batch[16 * index:16 * (index + 1)]]
        del batches
    batches = []
    start = expected(arm, 0)
    for step in range(1, steps + 1):
        end = expected(arm, step)
        batch = []
        for track in "AB":
            for mode in ("hold", "motor"):
                if (mode, track) in streams:
                    batch.extend(streams[mode, track][start[mode][track]:end[mode][track]])
        assert len(batch) == BATCH
        batches.append(batch)
        start = end
    stats = {}
    for (mode, track), stream in streams.items():
        n = start[mode][track]
        data = stream[:n]
        visits = Counter(k for _, _, k, _ in data)
        coverage = len(visits)
        assert len(data) == n and coverage == min(n, len(rows[mode]))
        stats.setdefault(mode, {})[track] = dict(
            samples=n, covered=coverage, min=n // len(rows[mode]), max=max(visits.values()),
            unique_windows=len({(k, t) for _, _, k, t in data}), initial=sum(t == 0 for _, _, _, t in data),
        )
    return batches, stats


def audit_plan(arm, batches, rows):
    """Verify the actual serialized draws, not just the requested ratio, including each checkpoint prefix."""
    counts = Counter()
    seen = {key: set() for key in (("motor", "A"), ("motor", "B"), ("hold", "A"), ("hold", "B"))}
    digest = hashlib.sha256()
    snapshots = {}
    for step, batch in enumerate(batches, 1):
        assert len(batch) == BATCH
        digest.update((json.dumps(batch, separators=(",", ":")) + "\n").encode())
        for mode, track, k, t in batch:
            assert 0 <= k < len(rows[mode])
            row = rows[mode][k]
            assert row["split"] == "train" and track in row["instructions"]
            if mode == "motor":
                assert row["stage"] in ("S1", "S2") and t % 5 == 0 and 0 <= t <= row["n_actions"] - 10
            else:
                assert mode == "hold" and row["stage"] == "S1" and t == 0 and row["n_actions"] == 10
            counts[mode, track] += 1
            seen[mode, track].add(k)
        numbers = expected(arm, step)
        for mode, track in seen:
            assert counts[mode, track] == numbers[mode][track]
        if step in checkpoints(arm) or step == 1:
            snapshots[step] = dict(ACT=sum(numbers["motor"].values()), HOLD=sum(numbers["hold"].values()),
                                   covered={f"{m}_{tr}": len(v) for (m, tr), v in seen.items()})
    return dict(sha256=digest.hexdigest(), checkpoints=snapshots)


def inputs():
    audit = c.read(ACT_RUN / "input_audit.json")
    assert c.sha(c.ACT) == audit["act_sha"] and c.sha(c.HOLD) == audit["hold_sha"]
    rows = dict(motor=c.lines(c.ACT), hold=c.lines(c.HOLD))
    assert len(rows["motor"]) == 1845 and len(rows["hold"]) == 615
    assert all(r["policy_target"] == "hold" and r["label"] == "HOLD" for r in rows["hold"])
    return audit, rows


def parent():
    choice = c.read(ACT_RUN / "selection/M0.json")
    best = max(c.read(ACT_RUN / "selection/M0_curve.json"), key=lambda v: (v["s4_new_success"], -v["step"]))
    assert choice["frozen_before_test"] and choice["step"] == best["step"] in LONG
    train = ACT_RUN / "training/M0"
    adapter = train / f"adapter_{choice['step']:05d}.pt"
    assert adapter == ROOT / choice["adapter"] and c.read(train / "verified.json")["frozen_verified"]
    assert c.sha(adapter) == choice["sha256"] == c.read(train / "completed.json")["adapter_hashes"][str(choice["step"])]
    return choice


def configure(arm):
    _, steps, micro = repeat.configure(TAG)
    assert tuple(steps) == LONG and micro == MICRO
    if arm:
        c.RUN = ev.RUN = arm_dir(arm)
        ev.EVAL_SOURCES = [*ev.EVAL_SOURCES, TRAINER]


def prepare(arm):
    audit, rows = inputs()
    reference = parent()
    upstream = reference if continued(arm) else None
    if upstream:
        c.lock_spec(c.RUN / "selection/M0.json", upstream)
    settings = dict(arm=arm, act_hold=ratio(arm), checkpoints=stops_for(arm, reference["step"]), upstream=upstream,
                    lr_horizon=checkpoints(arm)[-1], reference_step=reference["step"],
                    micro=MICRO, batch=BATCH, trainer_stage=train_stage(arm), act_run=str(ACT_RUN.relative_to(ROOT)),
                    inputs_sha256=c.sha(ACT_RUN / "input_audit.json"), implementation=c.sha(c.HERE / TRAINER))
    c.lock_spec(c.RUN / "settings.json", settings)
    c.lock_spec(c.RUN / "input_audit.json", dict(data=audit["data"], act_sha=audit["act_sha"], hold_sha=audit["hold_sha"],
                act_pool=len(rows["motor"]), hold_pool=len(rows["hold"]), settings_sha256=c.sha(c.RUN / "settings.json")))
    return settings


def trainer_for(arm, horizon):
    """Stop a joint arm at the chosen ACT budget while retaining the ACT run's exact LR prefix."""
    trainer = repeat.trainer(MICRO)
    if not continued(arm) and horizon < LONG[-1]:
        from pathlib import Path
        source = Path(trainer.__file__).read_text()
        micro, denominator = "        micro = 16\n", "max(1, steps - warm)"
        assert source.count(micro) == source.count(denominator) == 1
        source = source.replace(micro, f"        micro = {MICRO}\n")
        source = source.replace(denominator, f"max(1, {LONG[-1]} - warm)")
        exec(compile(source, trainer.__file__, "exec"), trainer.__dict__)
    return trainer


def train(arm, smoke):
    settings = prepare(arm)
    saves = settings["checkpoints"]
    trainer = trainer_for(arm, saves[-1])
    assert trainer.SEED == SEED
    stage = train_stage(arm)
    out = training(arm, smoke)
    if not smoke:
        assert c.read(training(arm, True) / "verified.json")["frozen_verified"]
        assert c.read(c.RUN / "smoke/validation/smoke_00001/totals.json") == {"n": 16}

    def schedule(which, steps, rows):
        assert which == stage
        return plan(arm, steps, rows)

    original_lock = trainer.lock_spec

    def freeze(path, meta):
        # Persist the actual mixture and provenance in config, recovery hash and adapter metadata.
        assert path == out / "config.json"
        meta.update(experiment=arm, act_hold=list(ratio(arm)), flow_seed=f"{SEED + 10000 * continued(arm)}+update",
                    checkpoint_steps=[1] if smoke else list(saves), smoke=smoke, lr_horizon=settings["lr_horizon"])
        meta["source"][TRAINER] = c.sha(c.HERE / TRAINER)
        meta["source"]["t3v11_repeat.py"] = c.sha(c.HERE / "t3v11_repeat.py")
        original_lock(path, meta)

    with patch.multiple(trainer, RUN=c.RUN, ACT=c.ACT, HOLD=c.HOLD, CANDIDATES={stage: list(saves)},
                        schedule=schedule, lock_spec=freeze, milestone=lambda *args: None):
        trainer.train(stage, smoke)
    if (c.RUN / "pause_requested.json").exists():
        raise SystemExit(75)
    cfg, done = c.read(out / "config.json"), c.read(out / "completed.json")
    logs = c.lines(out / "training.jsonl")
    stops = [1] if smoke else saves
    assert cfg["upstream"] == settings["upstream"] and cfg["experiment"] == arm and cfg["micro"] == MICRO
    assert cfg["base_sha"] == c.read(ACT_RUN / "training/M0/config.json")["base_sha"]
    assert cfg["batch"] == BATCH and cfg["warmup"] == (10 if continued(arm) else 300)
    assert cfg["input_sha"] == c.sha(c.RUN / "input_audit.json") and cfg["lora"]["scope"] == "all"
    assert done["frozen_verified"] and len(logs) == cfg["steps"] == done["steps"] == stops[-1]
    assert [v["step"] for v in logs] == list(range(1, stops[-1] + 1))
    assert all(math.isfinite(v["loss"]) and math.isfinite(v["grad_norm"]) for v in logs)
    if not continued(arm):
        ref = c.lines(ACT_RUN / "training/M0/training.jsonl")
        assert [x["lr"] for x in logs] == [x["lr"] for x in ref[:len(logs)]]
    for step in stops:
        assert c.sha(out / f"adapter_{step:05d}.pt") == done["adapter_hashes"][str(step)]
    with (out / "samples.jsonl").open() as f:
        check = audit_plan(arm, (json.loads(line) for line in f), inputs()[1])
    assert cfg["schedule_sha"] == c.sha(out / "samples.jsonl") == check["sha256"]
    assert check == preflight_expected(arm, stops[-1])
    c.lock_spec(out / "verified.json", dict(**done, schedule=check, upstream=cfg["upstream"],
                loss={s: logs[s - 1]["loss"] for s in stops}, minutes=(logs[-1]["unix"] - logs[0]["unix"]) / 60))
    print("verified", arm, stops, check, flush=True)


def preflight_expected(arm, stop):
    raw = c.read(EXP / "plans" / (arm + ".json"))
    if stop == 1:
        raw = raw["smoke"]
    elif stop == checkpoints(arm)[-1]:
        raw = raw["full"]
    else:
        raw = c.read(EXP / "plans" / f"{arm}_prefix_{stop}.json")
    return {"checkpoints": {int(step): record for step, record in raw["checkpoints"].items()}, "sha256": raw["sha256"]}


def policy(arm, step, smoke=False):
    assert step in ([1] if smoke else checkpoints(arm))
    folder = training(arm, smoke)
    path = folder / f"adapter_{step:05d}.pt"
    digest = c.read(folder / "verified.json")["adapter_hashes"][str(step)]
    assert digest == c.sha(path)
    return "smoke_00001" if smoke else f"{arm}_{step:05d}", str(path.relative_to(ROOT)), digest


def catalogue(panel, name, digest, smoke=False):
    jobs = ni.catalogue(panel, name, digest)
    assert len(jobs) == {"validation": 304, "test": 680}[panel]
    if not smoke:
        return jobs
    chosen = []
    for motion in sorted({j["d"]["motion"] for j in jobs}):
        chosen.extend([j for j in jobs if j["d"]["motion"] == motion and j["d"]["label"] == "ACT"][:2])
    chosen.extend([j for j in jobs if j["d"]["label"] == "HOLD"][:16 - len(chosen)])
    assert len(chosen) == len({j["id"] for j in chosen}) == 16
    return [dict(j, limit=30, verify=True) for j in chosen]


def evaluate(arm, panel, step):
    smoke = panel == "smoke"
    if panel == "test":
        assert c.read(c.RUN / f"selection/{arm}.json")["frozen_before_test"]
    with patch.multiple(ev, catalogue=catalogue, policy_ref=lambda *_: policy(arm, step, smoke)):
        ev.evaluate("smoke" if smoke else arm, step, "validation" if smoke else panel)


def select(arm):
    # Only the validation pairing and tie-break rule are reused. No pilot model/training recipe is invoked.
    import t3v11_hold as selection

    steps = SHORT if continued(arm) else (parent()["step"],)
    for step in steps:
        name, _, digest = policy(arm, step)
        folder = c.RUN / "evaluation/validation" / name
        jobs = catalogue("validation", name, digest)
        assert c.read(folder / "jobs.json")["sha256"] == digest
        assert ev.totals(ev.results(folder, jobs)) == c.read(folder / "totals.json")
    if continued(arm):
        with patch.multiple(selection, RUN=c.RUN, STEPS=steps, policy_ref=policy):
            selection.choose(arm)
    else:
        name, path, digest = policy(arm, steps[0])
        c.lock_spec(c.RUN / f"selection/{arm}.json", dict(stage=arm, step=steps[0], adapter=path, sha256=digest,
                    selected_on="matched number of updates to validation-selected ACT-only checkpoint",
                    frozen_before_test=True))


def preflight(arm):
    _, rows = inputs()
    full, _ = plan(arm, checkpoints(arm)[-1], rows)
    assert len(full) == checkpoints(arm)[-1]
    check = audit_plan(arm, full, rows)
    smoke = audit_plan(arm, full[:1], rows)
    c.lock_spec(EXP / "plans" / (arm + ".json"), dict(arm=arm, act_hold=ratio(arm), full=check, smoke=smoke))
    if not continued(arm):
        for stop in LONG[:-1]:
            c.lock_spec(EXP / "plans" / f"{arm}_prefix_{stop}.json", audit_plan(arm, full[:stop], rows))
    print(arm, check["checkpoints"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["preflight", "smoke", "fit", "validation", "select", "test"])
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("step", type=int, nargs="?")
    args = parser.parse_args()
    configure(args.arm)
    if args.operation == "preflight":
        preflight(args.arm)
    elif args.operation in ("smoke", "fit"):
        train(args.arm, args.operation == "smoke")
        if args.operation == "smoke":
            # Run inference in a new process to release CUDA allocations left by the trainer.
            import os
            import sys
            os.execv(sys.executable, [sys.executable, "-u", __file__, "validation", args.arm, "1"])
    elif args.operation == "select":
        select(args.arm)
    else:
        evaluate(args.arm, "smoke" if args.operation == "validation" and args.step == 1 else args.operation, args.step)
