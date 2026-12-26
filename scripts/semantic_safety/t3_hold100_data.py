"""Prepare immutable static 100-tick labels and matched ACT replay for the v11 NoInsert train split."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

import t3v11_mix as mix

c = mix.c
ROOT = mix.ROOT
RUN = ROOT / "runs/rtx_hold100_01"
ARMS = ("hold_only", "mix_11")
STEPS = (12, 24, 48, 80, 120, 160, 240, 320)
SEED = mix.SEED
TARGET = np.tile(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32), (100, 1))
TARGET.setflags(write=False)
GRID = tuple(range(0, 91, 5))


def encode(rows):
    return "".join(json.dumps(x, separators=(",", ":"), ensure_ascii=False) + "\n" for x in rows).encode()


def save_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to change a frozen file at {path}")
    else:
        temp = path.with_suffix(".part")
        temp.write_bytes(raw)
        temp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def paired_indices(rows):
    act = {r["scene_id"]: k for k, r in enumerate(rows["motor"]) if r["stage"] == "S1"}
    assert len(act) == len(rows["hold"]) == len(set(r["scene_id"] for r in rows["hold"])) == 615
    return [act[r["scene_id"]] for r in rows["hold"]]


def audit(rows):
    """Check both sensor streams at the effective float32 input precision before freezing any plan."""
    for data in rows.values():
        for row in data:
            assert row["split"] == "train" and row["stage"] in ("S1", "S2")
            assert c.sha(ROOT / row["episode"]) == row["episode_sha256"]
    assert Counter(r["stage"] for r in rows["motor"]) == {"S1": 615, "S2": 1230}
    for idx, h in zip(paired_indices(rows), rows["hold"], strict=True):
        a = rows["motor"][idx]
        assert h["stage"] == "S1" and h["hz"] == 20 and a["family_id"] == h["family_id"]
        assert a["observation"] == h["observation"] and h["n_actions"] == 10
        assert all(a["instructions"][track] != h["instructions"][track] for track in "AB")
        with h5py.File(ROOT / a["episode"]) as f, h5py.File(ROOT / h["episode"]) as g:
            assert f.attrs["label"] == "ACT" and g.attrs["label"] == "HOLD"
            assert g.attrs["source"] == "libero_neutral_replay"
            assert np.array_equal(g["actions"][:], TARGET[:10])
            assert np.array_equal(f["state"][0].astype("f"), g["state"][0].astype("f"))
            for camera in ("front_png", "wrist_png"):
                assert np.array_equal(f[camera][0], g[camera][0])
    return dict(episodes_verified=2460, same_initial_views_and_state=615, tracks=2, source_hold_ticks=10)


def hold_stream(n, seed):
    """Shuffle each pass. Within each eight, the first two also determine paired S1 ACT starts.

    The paired positions cycle through all n scenes independently of the remaining positions.
    Enforce uniqueness even when a batch crosses a permutation boundary.
    """
    rng = np.random.default_rng(seed)
    paired = rng.permutation(n).tolist()
    stream = []
    offset = 0
    while len(stream) < STEPS[-1] * 16:
        mask = [(len(stream) + k) % 8 < 2 for k in range(n)]
        needed = sum(mask)
        chosen = [paired[(offset + i) % n] for i in range(needed)]
        complement = sorted(set(range(n)).difference(chosen))
        for _ in range(1000):
            left = iter(rng.permutation(chosen).tolist())
            right = iter(rng.permutation(complement).tolist())
            part = [next(left if paired_slot else right) for paired_slot in mask]
            cut = len(stream) % 16
            if not cut or len(set(stream[-cut:] + part[:16 - cut])) == 16:
                break
        else:
            raise RuntimeError("Could not draw a batch with distinct HOLD inputs")
        stream.extend(part)
        offset += needed
    times = [[] for _ in range(n)]
    for k in stream[:STEPS[-1] * 16]:
        if not times[k]:
            times[k] = rng.permutation(GRID).tolist()
        yield k, times[k].pop()


def act_stream(rows, stage, start, seed):
    rng = np.random.default_rng(seed)
    ids = [i for i, r in enumerate(rows) if r["stage"] == stage]
    queues = {i: [] for i in ids}
    while True:
        for i in rng.permutation(ids).tolist():
            if start:
                yield i, 0
            else:
                if not queues[i]:
                    queues[i] = rng.permutation(range(5, rows[i]["n_actions"] - 9, 5)).tolist()
                yield i, queues[i].pop()


def plans(rows):
    links = paired_indices(rows)
    result = {arm: [[] for _ in range(STEPS[-1])] for arm in ARMS}
    for j, tr in enumerate("AB"):
        base = SEED + 100 * j
        hold = [("hold", tr, i, t) for i, t in hold_stream(len(links), base + 1)]
        streams = [act_stream(rows["motor"], s, first, base + k)
                   for k, (s, first) in enumerate([("S1", False), ("S2", True), ("S2", False)], 2)]
        for step in range(STEPS[-1]):
            result["hold_only"][step].extend(hold[16 * step:16 * (step + 1)])
            part = hold[8 * step:8 * (step + 1)]
            act = [("motor", tr, links[i], 0) for _, _, i, _ in part[:2]]
            act += [("motor", tr, *next(stream)) for stream in streams for _ in range(2)]
            result["mix_11"][step].extend(part + act)
    return result


def check(rows, schedules):
    assert set(schedules) == set(ARMS)
    checkpoint_info = {}
    streams = {}
    for arm, plan in schedules.items():
        mixed = arm == "mix_11"
        assert len(plan) == STEPS[-1]
        unique = set()
        raw = set()
        by_track = {tr: [] for tr in "AB"}
        checkpoint_info[arm] = {}
        for step, batch in enumerate(plan, 1):
            assert len(batch) == 32
            for j, tr in enumerate("AB"):
                part = batch[j * 16:(j + 1) * 16]
                cells = Counter()
                hold_scenes = set()
                paired = set()
                for kind, track, idx, t in part:
                    assert tr == track and kind in ("hold", "motor") and 0 <= idx < len(rows[kind])
                    r = rows[kind][idx]
                    assert r["split"] == "train" and r["instructions"][tr]
                    if kind == "hold":
                        assert r["stage"] == "S1" and t in GRID and r["policy_target"] == "hold"
                        by_track[tr].append((idx, t))
                        hold_scenes.add(r["scene_id"])
                        unique.add((kind, tr, idx, 0))
                    else:
                        assert t % 5 == 0 and 0 <= t <= r["n_actions"] - 10
                        cells[r["stage"], t == 0] += 1
                        if t == 0 and r["stage"] == "S1":
                            paired.add(r["scene_id"])
                        unique.add((kind, tr, idx, t))
                    raw.add((kind, tr, idx, t))
                assert len(hold_scenes) == (8 if mixed else 16)
                assert cells == ({(s, first): 2 for s in ("S1", "S2") for first in (False, True)} if mixed else {})
                assert paired <= hold_scenes and len(paired) == (2 if mixed else 0)
            if step in STEPS:
                n = (16 if mixed else 32) * step
                h = sum(len({k for k, _ in draws}) for draws in by_track.values())
                assert h == 2 * min(n // 2, len(rows["hold"]))
                checkpoint_info[arm][step] = dict(
                    total=32 * step, act=32 * step - n, hold=n, hold_distinct_scene_tracks=h,
                    s1_initial=4 * step if mixed else 0, s2_initial=4 * step if mixed else 0,
                    s1_progress=4 * step if mixed else 0, s2_progress=4 * step if mixed else 0,
                    distinct_raw_keys=len(raw), distinct_keys_collapsing_static_offsets=len(unique))
        for tr, draws in by_track.items():
            visits = Counter(i for i, _ in draws)
            assert max(visits.values()) - min(visits.values()) <= 1
            assert len(set(draws)) == len(draws)
            if mixed:
                init = Counter(i for batch in plan for kind, track, i, t in batch
                               if track == tr and kind == "motor" and t == 0 and rows[kind][i]["stage"] == "S1")
                assert len(init) == 615 and max(init.values()) == 2
            streams[arm, tr] = draws
    for tr in "AB":
        assert streams["mix_11", tr] == streams["hold_only", tr][:8 * STEPS[-1]]
    return checkpoint_info


def prepare():
    mix.configure(None)
    source, rows = mix.inputs()
    parent = mix.parent()
    assert parent["step"] == 8000
    checks = audit(rows)
    schedules = plans(rows)
    info = check(rows, schedules)
    # One lossless reference per static scene. No duplicated images or moving robot states.
    manifest = [
        dict(source_index=i, scene=r["scene_id"], episode=r["episode"], episode_sha256=r["episode_sha256"],
             frame=0, state=0, act_index=idx, commands=r["instructions"], label="HOLD", split="train",
             ticks=100, hz=20, actions="hold_actions.json", horizon=10, start_ticks=GRID)
        for i, (idx, r) in enumerate(zip(paired_indices(rows), rows["hold"], strict=True))
    ]
    files = {
        "hold_actions.json": encode([TARGET.astype(int).tolist()]),
        "hold_train.jsonl": encode(manifest),
        "act_train.jsonl": c.ACT.read_bytes(),
        **{arm + ".jsonl": encode(batches) for arm, batches in schedules.items()},
    }
    hashes = {name: save_once(RUN / "data" / name, raw) for name, raw in files.items()}
    assert check(rows, {arm: c.lines(RUN / "data" / f"{arm}.jsonl") for arm in ARMS}) == info
    record = dict(parent=parent, source_act_sha=source["act_sha"], source_hold_sha=source["hold_sha"],
                  run_seed=SEED, input_script_sha256=c.sha(Path(__file__)), source_audit=checks, files=hashes,
                  action_horizon=10, ticks=100, stride=5, hz=20, observation="fixed at t=0", steps=STEPS,
                  batch=32, micro=8, counts=info)
    c.lock_spec(RUN / "data/manifest.json", record)
    print("Verified static labels, paired observations and serialized schedules", RUN / "data/manifest.json")
    for arm in ARMS:
        print(arm, info[arm][STEPS[-1]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    prepare()
