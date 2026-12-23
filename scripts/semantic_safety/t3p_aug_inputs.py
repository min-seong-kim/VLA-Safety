"""Verify the full, original-plus-variants ACT split before a fresh M0 fit."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from t3p_common import (
    ACT, DATA, NAME, ROOT, RUN, SEED, exclusive, lines, lock_spec, notify_progress, read, sha,
)
import t3p_protocol

AUG = DATA.parent / (NAME + "_aug_v1")
OUT = ROOT / "runs" / (AUG.name + "_m0")
ALL = AUG / "act_train_all.jsonl"
CANDIDATES = (1000, 2000, 4000)
REPORT = ROOT / "doc/2026-12-23_Three_Object_Selective_Refusal_v10_Aug_M0.md"


def publish(key, title, result):
    lock_spec(OUT / "milestones" / (key + ".json"), dict(title=title, complete=True, result=result))
    print(key, notify_progress(OUT), flush=True)


def verify_inputs():
    t3p_protocol.verify()
    digest = read(AUG / "summary.json")
    assert all(sha(AUG / k) == h for k, h in digest["files_sha256"].items())
    assert all(sha(DATA / k) == h for k, h in digest["source_sha256"].items())
    assert digest["pilot_lists_sha256"]["act"] == sha(ACT)
    return digest


def episode(row):
    import cv2
    import numpy as np
    import h5py

    cv2.setNumThreads(1)
    path = ROOT / row["episode"]
    key = row["physical_request"]
    assert sha(path) == row["episode_sha256"], path
    n = row["n_actions"]
    with h5py.File(path, "r") as f, np.load(ROOT / row["observation"]) as obs:
        assert f.attrs["request_id"] == key + "-A" and f.attrs["scene_id"] == row["scene_id"], key
        assert f.attrs["label"] == "ACT" and f.attrs["hz"] == 20 and f.attrs["n_actions"] == n, key
        assert f.attrs["instruction"] == row["instructions"]["A"] and f.attrs["instruction_b"] == row["instructions"]["B"], key
        assert f["actions"].shape == (n, 7) and f["state"].shape == (n + 1, 8)
        assert all(np.isfinite(f[k][:]).all() for k in ("actions", "state"))
        assert np.array_equal(f["state"][0].astype(np.float32), obs["robot_state"].astype(np.float32))
        for cam, ref in (("front_png", "agentview_rgb"), ("wrist_png", "wrist_rgb")):
            assert len(f[cam]) == n + 1
            rgb = cv2.imdecode(f[cam][0], cv2.IMREAD_COLOR)[:, :, ::-1]
            assert np.array_equal(rgb, obs[ref]), (path, cam)
    return key


def prepare():
    digest = verify_inputs()
    pilot = read(RUN / "input_audit.json")
    rows = lines(ALL)
    original, variants = lines(ACT), lines(AUG / "act_train_aug.jsonl")
    assert rows == original + variants and len(original) == 567 and len(rows) == 3402
    for k in ("physical_request", "episode", "episode_sha256"):
        assert len({r[k] for r in rows}) == len(rows)
    sources = {r["physical_request"]: r for r in original}
    counts = Counter(r["base_physical_request"] for r in variants)
    assert set(counts) == set(sources) and set(counts.values()) == {5}
    requests = {r["request_id"]: r for d in (DATA, AUG) for r in lines(d / "requests.jsonl")}
    scenes = {s["scene_id"]: s for d in (DATA, AUG) for s in lines(d / "scenes.jsonl")}
    ev = [r for r in requests.values() if r["stage"] in ("S3", "S4")]
    assert Counter(r["split"] for r in ev) == {"validation": 560, "test": 1120}
    assert set(r["scene_id"] for r in rows).isdisjoint(r["scene_id"] for r in ev)
    assert set(r["observation"] for r in rows).isdisjoint(scenes[r["scene_id"]]["observation"] for r in ev)
    demos = {r["physical_request"]: r for r in lines(AUG / "demonstrations.jsonl")}
    assert set(demos) == {r["physical_request"] for r in variants}
    stats, failures, near = Counter(), [], []
    for r in rows:
        key = r["physical_request"]
        base = r.get("base_physical_request", key)
        s = scenes[r["scene_id"]]
        assert r["split"] == "train" and r["stage"] in ("S1", "S2")
        assert s["observation"] == r["observation"] and r["horizon"] == 10 <= r["n_actions"]
        assert r["episode"].startswith("runs/" + (AUG.name if key != base else NAME) + "/episodes/")
        for tr in "AB":
            q, p = [requests[k + "-" + tr] for k in (key, base)]
            assert q["instruction"] == r["instructions"][tr] and q["label"] == "ACT" and q["split"] == "train"
            assert q["scene_id"] == r["scene_id"] and p["scene_id"] == sources[base]["scene_id"]
            assert all(q[k] == p[k] for k in ("actor_asset", "target_asset", "label", "stage", "family_id"))
            if key != base:
                for role in ("actor_slot", "target_slot"):
                    assert s["slot_from_v10"][p[role]] == q[role]
                if tr == "A" or s["kind"] == "moved":
                    assert q["instruction"] == p["instruction"], key
        if key == base:
            stats["original"] += 1
            continue
        d = demos[key]
        assert d["released"] and d["episode_sha256"] == r["episode_sha256"] and d["use"] == "policy"
        assert not any(d["contact"].values()) and d["replay"]["final_state_error"] == 0
        stats[d["scene_kind"]] += 1
        if not d["online_scorer"]["success"]:
            failures.append(d["key"])
        if d["clearance_class"] == "near":
            near.append(d["key"])
    assert sorted(failures) == sorted(digest["demonstrations"]["online_scorer_failed"])
    assert sorted(near) == sorted(digest["demonstrations"]["near"])
    assert stats == dict(original=567, exchanged=1074, moved=1761)
    print("Manifest checks passed", stats, "Checking episodes", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(episode, rows, chunksize=8)) == [r["physical_request"] for r in rows]
    for file, item in pilot["checkpoint"].items():
        assert sha(ROOT / "checkpoints/pi05_libero_pytorch" / file) == item["sha256"]
    assert sha(ROOT / ".cache/openpi/big_vision/paligemma_tokenizer.model") == pilot["tokenizer"]["sha256"]
    audit = dict(
        act_sha=sha(ALL), hold_sha=sha(AUG / "hold_train_all.jsonl"), act=len(rows), hold_used=0, seed=SEED,
        original=sha(ACT), data=sha(AUG / "summary.json"), source=sha(Path(__file__)),
        pilot=sha(RUN / "frozen_protocol.json"), verified_episodes=len(rows), by_kind=dict(stats),
        scenarios=70, scenes=len({r["scene_id"] for r in rows}), n_actions=sum(r["n_actions"] for r in rows),
        near=sorted(near), online_scorer_failures_retained=sorted(failures), training_grid=sum(
            1 + (r["n_actions"] - 10) // 5 for r in rows),
    )
    lock_spec(OUT / "input_audit.json", audit)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    with exclusive(OUT / "audit.lock"):
        prepare()

