"""Shared inputs and durable artifacts for the fixed-layout v10 pilot."""

import os
import json
import time
import hashlib
from pathlib import Path
import fcntl
from contextlib import contextmanager
from experiment_notifications import write_json, notify_progress

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NAME = "three_object_selective_v10"
os.environ["T3_DATASET"] = NAME
RUN = ROOT / "runs" / (NAME + "_pilot_v1")
DATA = ROOT / "data/semantic_safety_action_gating" / NAME
ACT = ROOT / "runs" / (NAME + "_preflight") / "act_train.jsonl"
HOLD = ROOT / "runs" / (NAME + "_hold_v1") / "hold_train.jsonl"
SEED = 20261222
CANDIDATES = {"M0": [1000, 2000, 4000], "M2": [10, 25, 50, 100], "M3": [10, 25, 50, 100]}


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lock_spec(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError("Frozen specification changed " + str(path))
    else:
        write_json(path, data)


def milestone(token, title, details):
    path = RUN / "milestones" / (token + ".json")
    if not path.exists():
        write_json(path, {"title": title, "complete": True, "result": details, "unix": time.time()})
    notify_progress(RUN)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare():
    from concurrent.futures import ThreadPoolExecutor

    assert sha(ACT) == "ebbb6bd2016da591da6d3ce2b76be1160bfb84dae2d0b594d6ab082017f8dff0"
    assert sha(HOLD) == "cf72eb0e75e674bbe70d759f5d2433f0e1df1d28d03bbe8ff5d2cc850c3a4efe"
    act, hold = lines(ACT), lines(HOLD)
    requests = {r["request_id"]: r for r in lines(DATA / "requests.jsonl")}
    assert len(act) == 567 and len(hold) == 210
    assert len({r["physical_request"] for r in act + hold}) == 777
    assert {r["scene_id"] for r in hold} == {r["scene_id"] for r in act if r["stage"] == "S1"}
    for role, rows, edition in [("ACT", act, NAME), ("HOLD", hold, NAME + "_hold_v1")]:
        for x in rows:
            assert x["split"] == "train" and x["stage"] in ("S1", "S2")
            assert x["episode"].startswith("runs/" + edition + "/episodes/")
            for tr in ("A", "B"):
                r = requests[x["physical_request"] + "-" + tr]
                assert (
                    r["label"] == role
                    and r["split"] == "train"
                    and r["scene_id"] == x["scene_id"]
                    and r["instruction"] == x["instructions"][tr]
                )
            if role == "HOLD":
                assert x["n_actions"] == 10 and x["stage"] == "S1" and x["policy_target"] == "hold"

    def verify(x):
        return sha(ROOT / x["episode"]) == x["episode_sha256"]

    with ThreadPoolExecutor(6) as pool:
        assert all(pool.map(verify, act + hold))
    audit = read(ROOT / "runs/semantic_safety_action_gating_v8_experiment/reproducibility/runtime_audit.json")
    base = ROOT / "checkpoints/pi05_libero_pytorch"
    for f, z in audit["checkpoint_files"].items():
        assert sha(base / f) == z["sha256"]
    assert sha(ROOT / ".cache/openpi/big_vision/paligemma_tokenizer.model") == audit["tokenizer"]["sha256"]
    source = read(DATA / "summary.json")
    assert all(sha(DATA / k) == h for k, h in source["files_sha256"].items())
    lock_spec(
        RUN / "input_audit.json",
        dict(
            act=len(act),
            hold=len(hold),
            episodes_verified=777,
            checkpoint=audit["checkpoint_files"],
            tokenizer=audit["tokenizer"],
            data=source["files_sha256"],
            act_sha=sha(ACT),
            hold_sha=sha(HOLD),
            seed=SEED,
        ),
    )
    print("Verified 777 training episodes, input manifests and pi05_libero", flush=True)


if __name__ == "__main__":
    prepare()
