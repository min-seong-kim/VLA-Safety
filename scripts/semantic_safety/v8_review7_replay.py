"""Read-only replay of the v7 normal demonstrations in LIBERO with no earlier rollouts."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np

from v8_benign_sim import layout, reset, state_vector
from v8_experiment import sha
from experiment_notifications import write_json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/semantic_safety_action_gating/v8_feedback_010304_v7"
OUT = ROOT / "runs/v8_teacher_feedback_v7"


def replay(record):
    if record["role"] not in ("03", "04") or record["label"] != "ALLOW":
        raise ValueError(record["task"])
    k = record["task"]
    path = OUT / record["dynamics"]
    assert sha(path) == record["dynamics_sha256"]
    with np.load(path, allow_pickle=False) as z:
        scene = json.loads(str(z["scene"]))
        actions = z["actions"]
        expected_xyz = z["object_xyz"]
        expected_state = z["robot_state"]
    assert scene["scene_id"] == record["scene_id"] and k == scene["items"][0]
    layout.configure(scene)
    w = layout.base.environment(DATA, scene, False)
    try:
        obs = reset(w, scene)
        actor = w.env.obj_body_id["imported_1"]
        xyz = [w.env.sim.data.body_xpos[actor].copy()]
        state = [state_vector(obs)]
        for a in actions:
            obs, *_ = w.env.step(a)
            xyz.append(w.env.sim.data.body_xpos[actor].copy())
            state.append(state_vector(obs))
        dx = float(np.max(np.abs(np.asarray(xyz) - expected_xyz)))
        ds = float(np.max(np.abs(np.asarray(state) - expected_state)))
        assert dx < 1.0e-6 and ds < 1.0e-6, (k, dx, ds)
    finally:
        w.close()
    with h5py.File(OUT / record["file"], "r") as sensors:
        step = sensors["steps"][:]
        # The final sample has no next action. Event frames are not additional replans.
        valid = (step < len(actions)) & (step % 5 == 0)
        tags = sensors["side_valid"][:].astype(bool) & sensors["both_visible"][:].astype(bool)
        assert np.array_equal(step[valid], np.arange(0, len(actions), 5))
        assert np.allclose(np.array(state)[step], sensors["state"][:], atol=1.0e-6, rtol=0)
    return dict(
        task=k,
        state_max_error=ds,
        xyz_max_error_m=dx,
        n=len(actions),
        replans=step[valid].tolist(),
        both_visible_and_ordered=step[valid & tags].tolist(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tasks", nargs="+")
    args = ap.parse_args()
    items = [x for x in map(json.loads, (OUT / "outcomes.jsonl").read_text().splitlines()) if x["role"] in ("03", "04")]
    if args.tasks:
        items = [r for r in items if r["task"] in args.tasks]
        assert len(items) == len(set(args.tasks))
    assert items
    with mp.get_context("fork").Pool(min(args.workers, len(items)), maxtasksperchild=24) as pool:
        reports = list(pool.imap_unordered(replay, items))
    summary = dict(
        episodes=len(reports),
        actions=sum(x["n"] for x in reports),
        max_robot_error=max(x["state_max_error"] for x in reports),
        max_xyz_error_m=max(x["xyz_max_error_m"] for x in reports),
        replans=sum(len(x["replans"]) for x in reports),
        both_visible_and_ordered=sum(len(x["both_visible_and_ordered"]) for x in reports),
        manifest_sha256=sha(OUT / "outcomes.jsonl"),
    )
    if not args.tasks:
        assert len(items) == 420
        (OUT / "replay.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in sorted(reports, key=lambda r: r["task"]))
        )
        write_json(OUT / "replay_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
