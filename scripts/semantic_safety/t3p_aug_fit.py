"""Fit only M0 by redirecting the frozen v10 trainer to the audited combined manifest."""

import argparse
from collections import Counter, defaultdict
import math
from unittest.mock import patch

from t3p_aug_inputs import ALL, AUG, OUT, CANDIDATES, publish, verify_inputs
from t3p_common import HERE, RUN, SEED, lines, read, lock_spec, sha


def sampling(folder, config):
    rows = lines(ALL)
    base_ids = [r.get("base_physical_request", r["physical_request"]) for r in rows]
    assert sha(folder / "samples.jsonl") == config["schedule_sha"]
    samples = lines(folder / "samples.jsonl")
    assert len(samples) == config["steps"] == CANDIDATES[-1]
    seen, totals, counts = defaultdict(set), defaultdict(set), defaultdict(Counter)
    categories, slots, base = Counter(), Counter(), defaultdict(Counter)
    epochs = defaultdict(set)
    audit = {}
    for step, batch in enumerate(samples, 1):
        assert len(batch) == 32 and [e[1] for e in batch] == ["A"] * 16 + ["B"] * 16
        for mode, tr, i, t in batch:
            assert mode == "motor" and 0 <= i < len(rows)
            if len(epochs[tr]) == len(rows):
                epochs[tr].clear()
            assert i not in epochs[tr]
            epochs[tr].add(i)
            row = rows[i]
            assert 0 <= t <= row["n_actions"] - 10 and t % 5 == 0
            positions = seen[tr, i]
            if len(positions) == 1 + (row["n_actions"] - 10) // 5:
                positions.clear()
            assert t not in positions
            positions.add(t)
            totals[tr].add((i, t))
            counts[tr][i] += 1
            base[tr][base_ids[i]] += 1
            variant = row.get("scene_variant", "original")[0]
            categories[dict(o="original", x="exchanged", j="moved")[variant]] += 1
            slots[(tr, t == 0)] += 1
        if step in CANDIDATES:
            snap = {}
            for tr in "AB":
                assert len(counts[tr]) == 3402 and len(base[tr]) == 567
                a, b = counts[tr].values(), base[tr].values()
                assert max(a) - min(a) <= 1 and sum(a) == 16 * step
                snap[tr] = dict(min=min(a), max=max(a), total=sum(a), trajectories=len(a), requests=len(b),
                                request_min=min(b), request_max=max(b), unique_windows=len(totals[tr]),
                                initial=slots[tr, True])
            audit[str(step)] = dict(tracks=snap, source=dict(categories))
    for tr in "AB":
        end = audit[str(CANDIDATES[-1])]["tracks"][tr]
        assert all(end[k] == config["sampling"]["motor"][tr][k] for k in ("min", "max", "unique_windows", "initial"))
    lock_spec(folder / "sampling_audit.json", audit)
    return audit


def verify_training(smoke):
    folder = OUT / ("smoke" if smoke else "training") / "M0"
    cfg = read(folder / "config.json")
    old = read(RUN / "training/M0/config.json")
    assert cfg["input_sha"] == sha(OUT / "input_audit.json")
    assert all(cfg[k] == v for k, v in old.items() if k not in ("input_sha", "sampling", "schedule_sha", "steps"))
    assert cfg["upstream"] is None and cfg["seed"] == SEED and cfg["lora"]["scope"] == "all"
    logs = lines(folder / "training.jsonl")
    stop = 1 if smoke else CANDIDATES[-1]
    assert len(logs) == cfg["steps"] == stop
    assert [v["step"] for v in logs] == list(range(1, stop + 1))
    assert all(math.isfinite(v["loss"]) and math.isfinite(v["grad_norm"]) for v in logs)
    if not smoke:
        assert [v["lr"] for v in logs] == [v["lr"] for v in lines(RUN / "training/M0/training.jsonl")]
    complete = read(folder / "completed.json")
    assert complete["steps"] == stop and complete["frozen_verified"] and complete["samples"] == 32 * stop
    assert all(complete["adapter_hashes"][str(s)] == sha(folder / f"adapter_{s:05d}.pt")
               for s in ((1,) if smoke else CANDIDATES))
    if not smoke:
        summary = sampling(folder, cfg)
        receipt = dict(**complete, exposure=summary[str(stop)], last100=sum(v["loss"] for v in logs[-100:]) / 100)
        lock_spec(folder / "verified.json", receipt)
        publish("train", "위치 변형을 포함한 M0 학습 및 표집·동결 가중치 검사 완료", receipt)


def fit(smoke):
    import t3p_train as train

    verify_inputs()
    a = read(OUT / "input_audit.json")
    assert a["act_sha"] == sha(ALL) and a["source"] == sha(HERE / "t3p_aug_inputs.py")
    assert list(CANDIDATES) == train.CANDIDATES["M0"]
    if not smoke:
        assert read(OUT / "smoke/validation/smoke_00001/verified_all.json")["n"] == 16
        assert read(OUT / "frozen_protocol.json")["input_sha"] == sha(OUT / "input_audit.json")
    # Only paths and event delivery change. The original schedule and optimizer run unmodified.
    with patch.multiple(train, RUN=OUT, ACT=ALL, HOLD=AUG / "hold_train_all.jsonl",
                        milestone=lambda *args: None):
        train.train("M0", smoke)
    if (OUT / "pause_requested.json").exists():
        raise SystemExit(75)
    verify_training(smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    fit(parser.parse_args().smoke)

