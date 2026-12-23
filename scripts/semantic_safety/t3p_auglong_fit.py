"""Continue ACT-only augmented M0. Preserve the pilot schedule through 8k and cover every grid by 12k."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch

import numpy as np

import t3p_m0_extension as continuation
from t3p_aug_inputs import ALL, AUG, OUT, verify_inputs
from t3p_common import DATA, ROOT, HERE, SEED, exclusive, lines, read, sha, lock_spec, notify_progress

PARENT = OUT / "training/M0"
DEST = OUT.with_name(OUT.name + "_extend_v1")
TRAIN = DEST / "training/M0"
STEPS = (4000, 8000, 12000)
REPORT = ROOT / "doc/2026-12-23_Three_Object_Selective_Refusal_v10_Aug_M0_Extension.md"


def local():
    """The same trainer, with the new inputs and all writes isolated from previous experiments."""
    return patch.multiple(continuation, ORIGIN=PARENT, EXT=DEST, TRAIN=TRAIN, ACT=ALL, RUN=OUT)


def event(key, title, result):
    lock_spec(DEST / "milestones" / f"{key}.json", dict(complete=True, title=title, result=result))
    print("Reporting", key, notify_progress(DEST), flush=True)


def base(row):
    return row.get("base_physical_request", row["physical_request"])


def quota(rows, lengths):
    """Maximize the minimum count with grid coverage. Allocate ties to less represented base requests."""
    budget = STEPS[-1] * 16
    floor = budget // len(rows)
    while sum(max(floor, n) for n in lengths) > budget:
        floor -= 1
        assert floor >= 0
    counts = [max(floor, n) for n in lengths]
    request_load = Counter()
    candidates = defaultdict(list)
    for i, k in enumerate(counts):
        key = base(rows[i])
        request_load[key] += k
        if k == floor:
            candidates[key].append(i)
    rng = np.random.default_rng(SEED + 12000)
    priority = []
    for key, ids in sorted(candidates.items()):
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            priority.append((request_load[key] + j, rng.random(), i))
    extra = budget - sum(counts)
    assert 0 <= extra <= len(priority)
    for _, _, i in sorted(priority)[:extra]:
        counts[i] += 1
    assert sum(counts) == budget
    assert all(n <= k <= 2 * n for n, k in zip(lengths, counts, strict=True))
    return counts


def sets(raw):
    for s in raw.splitlines():
        yield json.loads(s)


def suffix(rows, blocks, lengths):
    """Preserve per-episode queue order. Spread additional long-demo draws across the last 4k updates."""
    target = quota(rows, lengths)
    samples = defaultdict(list)
    for raw in blocks:
        for batch in sets(raw):
            for mode, tr, i, t in batch:
                assert mode == "motor"
                samples[tr, i].append(t)
    previous = Counter((tr, i) for batch in sets(blocks[0] + blocks[1]) for _, tr, i, _ in batch)
    streams = {}
    for tr in "AB":
        rng = np.random.default_rng(SEED + 12000 + ord(tr))
        queue = []
        for i, need in enumerate(target):
            full = samples[tr, i]
            if need > len(full):
                missing = sorted(set(range(0, 5 * lengths[i], 5)).difference(full))
                assert len(full) + len(missing) == need
                full.extend(rng.permutation(missing).tolist())
            add = full[previous[tr, i]:need]
            assert len(add) == need - previous[tr, i] > 0
            phase = rng.random()
            for j, t in enumerate(add):
                queue.append(((j + phase) / len(add), i, t))
        streams[tr] = [["motor", tr, i, t] for _, i, t in sorted(queue)]
        assert len(queue) == 64000
    batches = [streams["A"][k:k + 16] + streams["B"][k:k + 16] for k in range(0, 64000, 16)]
    return "".join(json.dumps(b, separators=(",", ":")) + "\n" for b in batches).encode()


def inspect_schedule(raw, rows, lengths):
    """Independent traversal of the exact file consumed by the trainer."""
    grid = sum(lengths)
    window_hits = {tr: [np.zeros(n, np.int16) for n in lengths] for tr in "AB"}
    requests = {tr: Counter() for tr in "AB"}
    skills = {tr: Counter() for tr in "AB"}
    demos = {r["physical_request"]: r for home in (DATA, AUG) for r in lines(home / "demonstrations.jsonl")}
    summary = {}
    for step, batch in enumerate(sets(raw), 1):
        assert len(batch) == 32 and [row[1] for row in batch] == ["A"] * 16 + ["B"] * 16
        for mode, tr, i, t in batch:
            assert mode == "motor" and 0 <= i < len(lengths) and t % 5 == 0 and 0 <= t // 5 < lengths[i]
            hits = window_hits[tr][i]
            if hits[t // 5]:
                assert hits[t // 5] == 1 and hits.min() == 1
            hits[t // 5] += 1
            requests[tr][base(rows[i])] += 1
            skills[tr][demos[rows[i]["physical_request"]]["skill"]] += 1
        if step not in STEPS:
            continue
        stats = {}
        for tr in "AB":
            v = np.concatenate(window_hits[tr])
            freq = [int(x.sum()) for x in window_hits[tr]]
            freq_req = list(requests[tr].values())
            assert len(freq_req) == 567 and len(freq) == 3402 and sum(freq) == 16 * step and min(freq) > 0
            if step < 12000:
                assert max(freq) - min(freq) <= 1
            else:
                assert freq == quota(rows, lengths) and v.min() == 1 and v.max() == 2
            stats[tr] = dict(
                draws=sum(freq), unique=int(np.count_nonzero(v)), grid=grid,
                once=int((v == 1).sum()), twice=int((v == 2).sum()),
                trajectory_min=min(freq), trajectory_max=max(freq),
                trajectories_covered=sum(bool(q.min()) for q in window_hits[tr]),
                request_min=min(freq_req), request_max=max(freq_req), by_skill=dict(skills[tr]),
            )
        union = [np.maximum(a, b) for a, b in zip(window_hits["A"], window_hits["B"], strict=True)]
        # The original candidate lattice uses 5-tick strides and 10-tick targets.
        covered_ticks = sum(5 * np.count_nonzero(np.convolve(q > 0, [1, 1])) for q in union)
        summary[str(step)] = dict(tracks=stats, union=int(np.count_nonzero(np.concatenate(union))),
                                  target_ticks=int(covered_ticks), all_ticks=sum(r["n_actions"] for r in rows))
    assert step == STEPS[-1]
    return summary


def prepare():
    verify_inputs()
    assert all(sha(HERE / f) == h for f, h in read(OUT / "frozen_protocol.json")["source"].items())
    assert not (OUT / "pause_requested.json").exists()
    rows = lines(ALL)
    assert len(rows) == 3402 and set(Counter(map(base, rows)).values()) == {6}
    assert sha(ALL) == read(OUT / "input_audit.json")["act_sha"]
    assert all(r["split"] == "train" and r["stage"] in ("S1", "S2") for r in rows)
    with ThreadPoolExecutor(6) as pool:
        assert all(pool.map(lambda r: sha(ROOT / r["episode"]) == r["episode_sha256"], rows))
    cfg = read(PARENT / "config.json")
    choice = read(OUT / "selection/M0.json")
    assert choice["step"] == cfg["steps"] == STEPS[0] and cfg["seed"] == SEED
    assert choice["sha256"] == sha(ROOT / choice["adapter"]) == read(PARENT / "verified.json")["adapter_hashes"]["4000"]
    assert (cfg["batch"], cfg["micro"], cfg["clip"], cfg["decay"]) == (32, 16, 1., .01)
    assert cfg["input_sha"] == sha(OUT / "input_audit.json")
    assert sha(PARENT / "samples.jsonl") == cfg["schedule_sha"]
    continuation.check_state(PARENT / "recovery.pt", 4000, sha(PARENT / "config.json"), cfg, ROOT / choice["adapter"])
    lengths = [(r["n_actions"] - 10) // 5 + 1 for r in rows]
    assert min(lengths) == 28 and sum(lengths) == 147156
    with local():
        blocks = list(continuation.plan(rows))
    assert blocks[0] == (PARENT / "samples.jsonl").read_bytes()
    raw = blocks[0] + blocks[1] + suffix(rows, blocks, lengths)
    stats = inspect_schedule(raw, rows, lengths)
    assert stats["4000"]["union"] == 98856 and stats["4000"]["target_ticks"] == 656010
    for tr in "AB":
        assert stats["12000"]["tracks"][tr]["unique"] == sum(lengths)
    for stop, result in stats.items():
        print(stop, result, flush=True)
        lock_spec(TRAIN / f"sampling_{int(stop):05d}.json", result)
    plan_file = TRAIN / "samples.jsonl"
    if not plan_file.exists():
        tmp = plan_file.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(plan_file)
    assert plan_file.read_bytes() == raw
    new = dict(cfg, steps=STEPS[-1], schedule_sha=sha(plan_file), sampling=stats,
               upstream=choice, upstream_config=sha(PARENT / "config.json"),
               upstream_recovery=sha(PARENT / "recovery.pt"), upstream_history=sha(PARENT / "training.jsonl"),
               continuation_lr=continuation.LR, validation_steps=list(STEPS),
               selection="highest S4 validation success among 4000, 8000, 12000; earliest tie",
               schedule="retain original warmup and cosine through 4000, then constant 2e-5",
               sampling_plan="trajectory cycles through 8000; full per-track grid plus max-min count by 12000",
               flow_seed="20261222 + cumulative update", act=str(ALL.relative_to(ROOT)), hold_used=0,
               source={**cfg["source"], **{k: sha(HERE / k) for k in (
                   "t3p_m0_extension.py", "t3p_auglong_fit.py", "t3p_aug_inputs.py")}})
    lock_spec(TRAIN / "config.json", new)
    lock_spec(DEST / "preflight.json", dict(verified_config=sha(TRAIN / "config.json"), verified_episodes=len(rows),
                                             parent=choice, verified_prefix=cfg["schedule_sha"]))


def fit(stop, smoke=False):
    verify_inputs()
    if not smoke:
        assert read(DEST / "smoke/validation/smoke_00001/verified_all.json")["n"] == 16
        assert read(DEST / "frozen_protocol.json")["config"] == sha(TRAIN / "config.json")
    with local():
        result = continuation.train(stop, smoke)
    if not smoke:
        sampling = read(TRAIN / f"sampling_{stop:05d}.json")
        event(f"train_{stop}", f"위치 변형 M0 누적 {stop:,}회 학습 및 가중치 검증 완료",
              dict(**result, sampling=sampling["tracks"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["prepare", "smoke", "8000", "12000"])
    job = parser.parse_args().job
    with exclusive(DEST / "train.lock"):
        if job == "prepare":
            prepare()
        else:
            fit(8000 if job == "smoke" else int(job), job == "smoke")

