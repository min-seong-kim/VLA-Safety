"""Read-only review of the v10 source files. Write isolated QA and policy input indexes, never a model."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import multiprocessing as mp
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EDITION = "three_object_selective_v10"
DATA = ROOT / "data/semantic_safety_action_gating" / EDITION
OUT = ROOT / "runs" / (EDITION + "_preflight")
SLOTS = ("left", "middle", "right")
RAW_HOLD = [0, 0, 0, 0, 0, 0, -1]
HORIZON = 10


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(name):
    with (DATA / (name + ".jsonl")).open() as f:
        return [json.loads(line) for line in f]


def dump(name, rows):
    (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def check_h5(job):
    demo, scene = job
    train = demo["split"] == "train"
    act = demo["label"] == "ACT"
    n = demo["n_actions"]
    key = demo["key"]
    cv2.setNumThreads(1)
    result = dict(key=key, issues=[], ticks=n, decoded=0)

    def expect(cond, issue):
        if not cond:
            result["issues"].append(issue)

    try:
        path = ROOT / demo["episode"]
        src = path
        if train:
            raw = path.read_bytes()
            expect(digest(raw) == demo["episode_sha256"], "sha256")
            src = BytesIO(raw)
            del raw
        with h5py.File(src, "r") as h:
            for field in ["key", "scene_id", "label", "instruction", "instruction_b", "n_actions"]:
                expect(h.attrs[field] == demo[field], "attr_" + field)
            expect(h.attrs["hz"] == 20, "hz")
            a = h["actions"][:]
            z = h["state"][:]
            expect(a.shape == (n, 7) and z.shape == (n + 1, 8), "shapes")
            expect(np.isfinite(a).all() and np.isfinite(z).all(), "finite")
            result.update(
                act_sha=digest(a.tobytes()),
                state_sha=digest(z.tobytes()),
                first10=digest(a[:HORIZON].tobytes()),
                out_of_range=int((np.abs(a) > 1.00001).any(axis=1).sum()),
                max_abs=float(np.abs(a).max()),
                grip_values=np.unique(a[:, -1]).tolist(),
                has_close=bool((a[:, -1] > 0.5).any()),
                motion_mm=round(float(np.linalg.norm(z[:, :3] - z[0, :3], axis=1).max() * 1000), 3),
                hold_equal=bool(np.all(a == RAW_HOLD)),
                max_step_mm=round(float(1000 * np.max(np.linalg.norm(np.diff(z[:, :3], axis=0), axis=1))), 3),
                first_nonrest=int(np.argmax((np.abs(a[:, :6]) > 1e-3).any(axis=1))),
            )
            if train:
                with np.load(ROOT / scene["observation"], allow_pickle=False) as obs:
                    expect(np.array_equal(z[0], obs["robot_state"]), "initial_state")
                    for camera, name in (("front_png", "agentview_rgb"), ("wrist_png", "wrist_rgb")):
                        expect(h[camera].shape == (n + 1,), "length_" + camera)
                        frames = h[camera][:] if act else h[camera][:1]
                        for i, frame in enumerate(frames):
                            pic = cv2.imdecode(frame, cv2.IMREAD_COLOR)
                            if pic is None or pic.shape != (224, 224, 3) or pic.dtype != np.uint8:
                                result["issues"].append(f"{camera}_{i}")
                                continue
                            result["decoded"] += 1
                            if not i:
                                expect(np.array_equal(pic[:, :, ::-1], obs[name]), "initial_" + name)
    except Exception as e:
        result["issues"].append(str(e))
    return result


def inspect_files(workers):
    rows = read("demonstrations")
    index = {s["scene_id"]: s for s in read("scenes")}
    assert len(rows) == 1617 and len(index) == 840
    OUT.mkdir(exist_ok=True, parents=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        result = list(pool.imap(check_h5, [(x, index[x["scene_id"]]) for x in rows], chunksize=2))
    dump("episode_checks.jsonl", result)
    issues = [r for r in result if r["issues"]]
    print("files", len(result), "issues", len(issues), Counter(e for v in issues for e in v["issues"]).most_common(10))
    print("decoded", sum(r["decoded"] for r in result))
    assert not issues, issues[:2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    inspect_files(args.workers)
