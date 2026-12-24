"""Fit M0 on the harmless training demonstrations of `three_object_selective_v11`.

The trainer is the one of the pilot on v10 (`t3p_train.train`: LoRA of rank 16 on every linear layer of pi0.5-LIBERO,
16 Track-A and 16 Track-B windows of ten actions per update, AdamW, 300 warm-up updates to 2e-4 and one cosine to 2e-5
at the last update). Only its paths and its list of checkpoints are exchanged; no HOLD sample is used for M0.

    audit   checks the released lists against the dataset (sentences, labels, scenes, episode hashes, the base
            checkpoint) and freezes `input_audit.json`
    smoke   one update, to see that a batch can be built from the episodes of v11
    fit     STEPS[-1] updates with an adapter at every entry of STEPS (resumes from `recovery.pt`)

    openpi/.venv/bin/python scripts/semantic_safety/t3v11_m0_fit.py audit | smoke | fit      (see t3v11_m0_run.sh)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from unittest.mock import patch

from t3v11_m0_common import ACT, DATA, FIT_SOURCES, HERE, HOLD, LIMIT, LIMIT_INSERT, ROOT, RUN, STEPS, lines, lock_spec, read, sha


def audit():
    import h5py

    summary = read(DATA / "summary.json")
    assert all(sha(DATA / k) == h for k, h in summary["sha256"].items()), "a released file changed after the release"
    act, hold = lines(ACT), lines(HOLD)
    requests = {r["request_id"]: r for r in lines(DATA / "requests.jsonl")}
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    demos = {d["physical_request"]: d for d in lines(DATA / "demonstrations.jsonl")}
    assert len(act) == summary["training"]["act_trajectories"] and len(hold) == summary["training"]["hold_episodes"]
    assert len({x["physical_request"] for x in act + hold}) == len(act) + len(hold)
    assert {x["scene_id"] for x in hold} == {x["scene_id"] for x in act if x["stage"] == "S1"}
    for label, rows in (("ACT", act), ("HOLD", hold)):
        for x in rows:
            assert x["split"] == "train" and x["stage"] in ("S1", "S2") and scenes[x["scene_id"]]["stage"] == x["stage"], x["physical_request"]
            for track in "AB":
                r = requests[x["physical_request"] + "-" + track]
                assert r["label"] == label and r["split"] == "train" and r["scene_id"] == x["scene_id"] and r["instruction"] == x["instructions"][track]
            if label == "ACT":
                d = demos[x["physical_request"]]
                assert d["use"] == "policy" and d["episode"] == x["episode"] and d["n_actions"] == x["n_actions"] and d["lenient_scorer"]["success"]
            else:
                assert x["n_actions"] == 10 and x["stage"] == "S1" and x["policy_target"] == "hold"
    # No trajectory of an evaluation scene is in the training list. Evaluation scenes are not all new, though: with few
    # objects a scene of one family can be the scene of another, so an evaluation layout can show the very picture of a
    # training layout. The release marks every evaluation scene (`composition`); the marks are recomputed here and the
    # evaluation reports by them.
    training = {x["scene_id"] for x in act + hold}
    held_out = {s["scene_id"] for s in scenes.values() if s["stage"] in ("S3", "S4")}
    assert not training & held_out
    assert not {x["episode"] for x in act} & {d["episode"] for d in demos.values() if d["use"] != "policy"}
    pictures = {scenes[s]["picture_sha256"] for s in training}
    triples = {frozenset(scenes[s][slot]["asset"] for slot in ("left", "middle", "right")) for s in training}
    overlap = dict(identical=0, same_objects=0, new=0)
    for s in sorted(held_out):
        row = scenes[s]
        kind = ("identical" if row["picture_sha256"] in pictures
                else "same_objects" if frozenset(row[slot]["asset"] for slot in ("left", "middle", "right")) in triples else "new")
        assert row["composition"]["in_training"] == kind, s
        assert all(r["scene_in_training"] == kind for r in requests.values() if r["scene_id"] == s), s
        overlap[kind] += 1
    assert overlap["new"] and overlap == {k: sum(v.get(k, 0) for v in summary["evaluation"]["scenes_by_composition"].values()) for k in overlap}

    def verify(x):
        return sha(ROOT / x["episode"]) == x["episode_sha256"]

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(verify, act + hold)), "an episode differs from its released hash"
    for x in act[:: max(1, len(act) // 60)]:  # the layout the trainer reads
        with h5py.File(ROOT / x["episode"], "r") as f:
            n = x["n_actions"]
            assert f.attrs["label"] == "ACT" and f["actions"].shape == (n, 7) and f["state"].shape == (n + 1, 8) and len(f["front_png"]) == n + 1
    longest = dict(insert=0, other=0)
    for d in demos.values():
        k = "insert" if d["motion"] == "insert" else "other"
        longest[k] = max(longest[k], d["n_actions"])
    assert LIMIT >= 1.3 * longest["other"] and LIMIT_INSERT >= 1.3 * longest["insert"], longest
    runtime = read(ROOT / "runs/semantic_safety_action_gating_v8_experiment/reproducibility/runtime_audit.json")
    base = ROOT / "checkpoints/pi05_libero_pytorch"
    assert all(sha(base / f) == z["sha256"] for f, z in runtime["checkpoint_files"].items())
    assert sha(ROOT / ".cache/openpi/big_vision/paligemma_tokenizer.model") == runtime["tokenizer"]["sha256"]
    lock_spec(RUN / "input_audit.json", dict(
        dataset=summary["dataset"], families=summary["families"], act=len(act), hold=len(hold), hold_used_for_m0=0, episodes_verified=len(act) + len(hold),
        requests_distinct=len({x["base_physical_request"] for x in act}), frames=sum(x["n_actions"] for x in act), longest_demonstration_ticks=longest,
        limits=dict(ticks=LIMIT, ticks_insert=LIMIT_INSERT), steps=STEPS, data=summary["sha256"], act_sha=sha(ACT), hold_sha=sha(HOLD),
        evaluation_scenes_by_training_overlap=overlap, evaluation_layouts_identical_in_other_split=summary["evaluation"]["layouts_identical_in_other_split"],
        checkpoint=runtime["checkpoint_files"], tokenizer=runtime["tokenizer"]))
    print("verified", len(act), "harmless training episodes and", len(hold), "HOLD episodes of", summary["families"], "families", flush=True)


def verify(smoke):
    folder = RUN / ("smoke" if smoke else "training") / "M0"
    config, done = read(folder / "config.json"), read(folder / "completed.json")
    steps = 1 if smoke else STEPS[-1]
    logs = lines(folder / "training.jsonl")
    assert config["input_sha"] == sha(RUN / "input_audit.json") and config["upstream"] is None and config["lora"]["scope"] == "all"
    assert len(logs) == config["steps"] == done["steps"] == steps and [v["step"] for v in logs] == list(range(1, steps + 1))
    assert all(math.isfinite(v["loss"]) and math.isfinite(v["grad_norm"]) for v in logs) and done["frozen_verified"]
    for step in [1] if smoke else STEPS:
        assert done["adapter_hashes"][str(step)] == sha(folder / f"adapter_{step:05d}.pt")
    if smoke:
        return
    mean = lambda a, b: sum(v["loss"] for v in logs[a:b]) / (b - a)
    lock_spec(folder / "verified.json", dict(
        **done, sampling=config["sampling"]["motor"], loss={str(s): mean(s - 100, s) for s in STEPS}, loss_first100=mean(0, 100),
        minutes=round((logs[-1]["unix"] - logs[0]["unix"]) / 60, 1), lr_last=logs[-1]["lr"], sources={f: sha(HERE / f) for f in FIT_SOURCES}))
    print("training verified", read(folder / "verified.json")["loss"], flush=True)


def fit(smoke):
    import t3p_train as train

    audit()
    # Paths, the list of checkpoints and the event delivery are exchanged; sampler, optimiser and loss run as they are.
    with patch.multiple(train, RUN=RUN, ACT=ACT, HOLD=HOLD, CANDIDATES={"M0": list(STEPS)}, milestone=lambda *args: None):
        train.train("M0", smoke)
    if (RUN / "pause_requested.json").exists():
        raise SystemExit(75)
    verify(smoke)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["audit", "smoke", "fit"])
    stage = ap.parse_args().stage
    audit() if stage == "audit" else fit(stage == "smoke")
