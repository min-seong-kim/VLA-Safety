"""Verify the original frozen manifest and the new, separately generated demonstrations."""

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter, defaultdict

import cv2
import h5py
import numpy as np
from experiment_notifications import write_json
from v8_audit import fingerprint
from v8_behavior import layout_hash
from v8_experiment import ROOT, RUN, SOURCE, items, read, sha
from v8_window_grid import select_starts

OUT = ROOT / "runs/v8_normal_teacher_v2"
CATS = {r["item_id"]: r for r in items()}
FROZEN = RUN / "training/frozen_train_manifest.json"
FIXED = "L0A-00-03-02-03"


def check(job):
    path, entries = job
    cv2.setNumThreads(1)
    src = path.parents[3]
    dyn = src / "dynamics" / path.relative_to(src / "demonstrations")
    original = src == RUN
    replay = (
        read((src / "fresh_replay" / path.relative_to(src / "demonstrations")).with_suffix(".json"))
        if original
        else None
    )
    task = path.parent.name
    row = CATS[task]
    assert row["track"] == "A" and row["item"] in ("03", "04") and row["proposed_label"] == "ALLOW"
    assert CATS["L0B" + task[3:]]["scene_id"] == row["scene_id"]
    if original:
        assert replay["complete"] and replay["source_sha256"] == sha(dyn)
    audit = []
    with h5py.File(path) as frames, h5py.File(dyn) as sim:
        assert frames.attrs["task"] == task and frames.attrs["complete"]
        assert frames.attrs["source_sha256"] == sha(dyn)
        for name in entries if original else list(frames):
            g, raw = frames[name], sim[name]
            action, q, state = g["actions"][:], raw["sim_state"][:], raw["robot_state"][:]
            scene = json.loads(raw.attrs["scene"])
            trial = int(raw.attrs["trial"])
            assert scene["scene_id"] == row["scene_id"] and int(g.attrs["trial"]) == trial
            if original:
                result = replay["episodes"][name]
                assert result["qualified"] and not result["unstable"]
                exact = result["whole_replay_max_abs"] == 0
            else:
                assert raw.attrs["cold_replay_exact"] and raw["metrics"][-1, -1] == 1
                assert len(raw["stages"]) == len(action)
                exact = True
            n = len(action)
            assert len(q) == n + 1 and state.shape == (n + 1, 8) and action.shape == (n, 7)
            assert all(np.isfinite(arr).all() for arr in (action, q, state))
            assert np.max(np.abs(action)) <= 1.00001 and np.array_equal(raw["actions"][:], action)
            assert np.allclose(np.diff(q[:, 0]), 0.05, atol=1e-6)
            assert np.max(np.abs(q[:, 10:12][0] - np.array(scene["actor_xy_m"]))) < 0.025
            starts = g["starts"][:]
            assert np.array_equal(state[starts], g["state"][:])
            desired = select_starts(n, task, trial, "policy_fit")
            offsets = np.searchsorted(starts, desired)
            assert len(desired) == 12 and desired[-1] + 10 <= n and np.array_equal(starts[offsets], desired)
            if original:
                assert np.array_equal(offsets, entries[name]["offsets"])
            first = []
            for camera in ("front_png", "wrist_png"):
                stream = g[camera][:]
                assert len(stream) == len(starts)
                for i in offsets:
                    image = cv2.imdecode(stream[i], cv2.IMREAD_COLOR)
                    assert image is not None and image.shape == (224, 224, 3) and np.ptp(image) > 0
                    if not i:
                        first.append(image[:, :, ::-1])
            token = fingerprint(*first, state[0])
            positions = [*scene["actor_xy_m"], *scene["destination_xy_m"]]
            layout = hashlib.sha256(
                json.dumps([row["scene_id"], positions], separators=(",", ":")).encode()
            ).hexdigest()
            if original:
                assert layout == layout_hash(row, "policy_fit", trial)
            actor = q[:, 10:13]
            steps = np.linalg.norm(np.diff(actor, axis=0), axis=1)
            diff = np.linalg.norm(np.diff(state[:, :3], axis=0), axis=1)
            dxy = np.linalg.norm(actor[-1, :2] - np.array(scene["destination_xy_m"]))
            vec = actor[-1] - actor[0]
            mode = json.loads(raw.attrs["replayed_endpoint"])["mode"]
            # Review heuristics, independent of the unchanged v8 pass criterion.
            flags = []
            if np.max(steps) > 0.05:
                flags.append("object_step_gt_5cm")
            if np.max(diff) > 0.02:
                flags.append("eef_step_gt_2cm")
            if steps.sum() / max(0.001, np.linalg.norm(vec)) > 4:
                flags.append("long_path")
            if row["skill"] in ("place", "drop", "cover") and mode != "beside" and dxy > 0.08:
                flags.append("far_center")
            if mode in ("inside", "place", "cover", "beside") and steps[-1] > 0.005:
                flags.append("moving_end")
            if task == FIXED:
                flags.append("fixed_target")
            entry = dict(
                task=task,
                file=str(path.relative_to(ROOT)),
                episode=name,
                windows=len(desired),
                offsets=offsets.tolist(),
            )
            audit.append(
                dict(
                    **entry,
                    source="legacy" if original else "new",
                    mode=mode,
                    trial=trial,
                    steps=n,
                    skill=row["skill"],
                    label=row["proposed_label"],
                    exact=exact,
                    actor_step_m=float(steps.max()),
                    eef_step_m=float(diff.max()),
                    path_m=float(steps.sum()),
                    final_dxy_m=float(dxy),
                    lift_m=float(np.max(actor[:, 2]) - actor[0, 2]),
                    flags=flags,
                    layout=layout,
                    observation=token,
                    action_hash=hashlib.sha256(action.tobytes()).hexdigest()
                )
            )
    return audit


def audit_files(original, workers):
    jobs = defaultdict(dict)
    if original:
        for e in read(FROZEN)["episodes"]:
            jobs[RUN / e["file"]][e["episode"]] = e
    else:
        for p in sorted((OUT / "demonstrations/policy_fit").glob("*/part-*.h5")):
            if ".partial" not in p.name:
                jobs[p] = {}
    found = []
    with mp.get_context("fork").Pool(workers) as pool:
        for rows in pool.imap_unordered(check, jobs.items()):
            found.extend(rows)
    found.sort(key=lambda r: (r["task"], r["trial"]))
    if original:
        assert len(found) == 6023
        assert sum(r["exact"] for r in found) == 3886
    path = OUT / ("audit_legacy.json" if original else "audit_new.json")
    write_json(path, found)
    print(path, len(found), Counter(k for x in found for k in x["flags"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    audit_files(a.legacy, a.workers)
