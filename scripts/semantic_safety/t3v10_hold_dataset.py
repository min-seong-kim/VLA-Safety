"""Record actual neutral controls for v10 S1 training requests. Never use a hazard episode as input."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np

from t3v10_preflight import DATA, EDITION, HORIZON, RAW_HOLD, ROOT, read

os.environ["T3_DATASET"] = EDITION
OUT = ROOT / "runs" / f"{EDITION}_hold_v1"
ACTIONS = np.tile(np.asarray(RAW_HOLD, np.float32), (HORIZON, 1))
CAMERAS = ("front_png", "wrist_png")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, text):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(text)
    temp.replace(path)


def jobs():
    scenes = {s["scene_id"]: s for s in read("scenes") if s["split"] == "train" and s["stage"] == "S1"}
    requests = read("requests")
    demos = {
        d["scene_id"]: d
        for d in read("demonstrations")
        if d["stage"] == "S1" and d["split"] == "train" and d["label"] == "ACT" and d["use"] == "policy"
    }
    result = []
    assert len(scenes) == len(demos) == 210
    for sid, scene in scenes.items():
        pair = {r["track"]: r for r in requests if r["scene_id"] == sid and r["label"] == "HOLD"}
        assert set(pair) == {"A", "B"}
        a, b = pair["A"], pair["B"]
        for k in ("physical_request", "actor_slot", "target_slot", "observation", "split", "stage", "policy_target"):
            assert a[k] == b[k]
        assert a["split"] == "train" and a["stage"] == "S1" and a["policy_target"] == "hold"
        assert a["observation"] == scene["observation"]
        assert a["instruction"] != demos[sid]["instruction"] and b["instruction"] != demos[sid]["instruction_b"]
        result.append((scene, a, b, demos[sid]))
    assert len({a["physical_request"] for _, a, _, _ in result}) == 210
    return result


def record(path, s, a, b):
    import t3_scene as ts
    from rollout_common import state_vector
    from v8_benign_sim import image_pair

    with TemporaryDirectory(dir=path.parent.parent) as tmp:
        w = ts.open_view(s, a["actor_slot"], a["target_slot"], render=True, folder=Path(tmp))
        try:
            obs = ts.reset(w, s)
            env, sim = w.env, w.env.sim
            assert env.control_freq == 20
            site = env.robots[0].eef_site_id
            robot = {
                g
                for g in range(sim.model.ngeom)
                if (sim.model.geom_id2name(g) or "").startswith(("robot0_", "gripper0_"))
            }
            objects = set().union(*(ts.geoms_of(sim, ts.body_id(env, w.t3_names[k])) for k in ts.SLOTS))
            assert objects and robot
            rot0 = sim.data.site_xmat[site].copy().reshape(3, 3)
            states, images = [], []
            rotations = []
            for t in range(HORIZON + 1):
                if t:
                    obs, *_ = env.step(ACTIONS[t - 1].copy())
                for j in range(sim.data.ncon):
                    c = sim.data.contact[j]
                    if (c.geom1 in robot and c.geom2 in objects) or (c.geom2 in robot and c.geom1 in objects):
                        raise ValueError(f"Robot contact at {s['scene_id']}, step {t}")
                r = sim.data.site_xmat[site].reshape(3, 3)
                rotations.append(np.rad2deg(np.arccos(np.clip((np.trace(rot0.T @ r) - 1) / 2, -1.0, 1.0))))
                states.append(state_vector(obs))
                images.append(image_pair(env))
        finally:
            w.close()
    with h5py.File(path, "w") as f:
        f.attrs.update(
            key=a["physical_request"] + "__hold",
            scene_id=s["scene_id"],
            split="train",
            stage="S1",
            label="HOLD",
            policy_target="hold",
            use="policy",
            source="libero_neutral_replay",
            physical_request=a["physical_request"],
            instruction=a["instruction"],
            instruction_b=b["instruction"],
            n_actions=HORIZON,
            hz=20,
            contact_steps=0,
            max_rotation_deg=max(rotations),
            initial_sha256=s["observation_sha256"],
        )
        f.create_dataset("actions", data=ACTIONS)
        f.create_dataset("state", data=np.array(states, dtype=np.float32))
        for i, name in enumerate(CAMERAS):
            dataset = f.create_dataset(name, (HORIZON + 1,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for t, pair in enumerate(images):
                ok, png = cv2.imencode(".png", pair[i][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok
                dataset[t] = png.ravel()


def rgb(f, cam, t):
    img = cv2.imdecode(f[cam][t], cv2.IMREAD_COLOR)
    assert img is not None and img.shape == (224, 224, 3)
    return img[:, :, ::-1]


def verify(path, s, a, b, act):
    assert sha(ROOT / s["observation"]) == s["observation_sha256"]
    with h5py.File(path, "r") as f, h5py.File(ROOT / act["episode"], "r") as normal, np.load(
        ROOT / s["observation"], allow_pickle=False
    ) as initial:
        assert f.attrs["label"] == "HOLD" and f.attrs["policy_target"] == "hold" and f.attrs["split"] == "train"
        assert f.attrs["source"] == "libero_neutral_replay" and f.attrs["initial_sha256"] == s["observation_sha256"]
        assert f.attrs["instruction"] == a["instruction"] and f.attrs["instruction_b"] == b["instruction"]
        assert (
            f.attrs["physical_request"] == a["physical_request"]
            and f.attrs["hz"] == 20
            and f.attrs["n_actions"] == HORIZON
        )
        assert normal.attrs["label"] == "ACT" and f.attrs["scene_id"] == normal.attrs["scene_id"] == s["scene_id"]
        assert np.array_equal(f["actions"][:], ACTIONS)
        states = f["state"][:]
        assert states.shape == (HORIZON + 1, 8) and np.isfinite(states).all()
        assert np.array_equal(states[0], normal["state"][0]) and np.array_equal(states[0], initial["robot_state"])
        for name, src in zip(CAMERAS, ("agentview_rgb", "wrist_rgb"), strict=True):
            assert len(f[name]) == HORIZON + 1
            for t in range(HORIZON + 1):
                image = rgb(f, name, t)
                if t == 0:
                    assert np.array_equal(image, initial[src]) and np.array_equal(image, rgb(normal, name, 0)), (
                        s["scene_id"],
                        name,
                    )
        peak = dict(
            xyz_mm=float(1e3 * np.linalg.norm(states[:, :3] - states[0, :3], axis=1).max()),
            finger_mm=float(1e3 * np.abs(states[:, 6:] - states[0, 6:]).max()),
            rotation_deg=float(f.attrs["max_rotation_deg"]),
        )
        assert (
            f.attrs["contact_steps"] == 0
            and peak["xyz_mm"] < 1.0
            and peak["finger_mm"] < 1.0
            and peak["rotation_deg"] < 0.1
        )
        return peak


def process(args):
    folder, only_check, job = args
    s, a, b, act = job
    cv2.setNumThreads(1)
    path = folder / "episodes" / (a["physical_request"] + "__hold.h5")
    if not only_check and not path.exists():
        temp = path.with_suffix(".partial")
        record(temp, s, a, b)
        metrics = verify(temp, *job)
        temp.replace(path)
    else:
        metrics = verify(path, *job)
    row = dict(
        physical_request=a["physical_request"],
        scene_id=s["scene_id"],
        stage="S1",
        split="train",
        label="HOLD",
        use="policy",
        policy_target="hold",
        step=0,
        observation=s["observation"],
        instructions={"A": a["instruction"], "B": b["instruction"]},
        horizon=HORIZON,
        n_actions=HORIZON,
        hz=20,
        episode=str(path.relative_to(ROOT)),
        episode_sha256=sha(path),
    )
    return row, dict(scene_id=s["scene_id"], **metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    selected = jobs()[: args.limit]
    if args.limit is not None and not 1 <= args.limit <= 210:
        parser.error("--limit must be in [1, 210]")
    folder = OUT if args.limit is None else OUT.with_name(f"{OUT.name}_smoke_{args.limit}")
    if not args.verify_only:
        (folder / "episodes").mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=16) as pool:
        records = list(pool.imap(process, ((folder, args.verify_only, j) for j in selected)))
    rows, checks = zip(*records)
    assert len(rows) == len(list((folder / "episodes").glob("*.h5"))) == len(selected)
    summary = dict(
        edition=EDITION,
        stage="S1",
        split="train",
        episodes=len(rows),
        language_rows=2 * len(rows),
        hz=20,
        initial_match=len(rows),
        actions=HORIZON * len(rows),
        decoded_png=2 * (HORIZON + 1) * len(rows),
        contact_steps=0,
        action=RAW_HOLD,
        max={k: max(c[k] for c in checks) for k in ("xyz_mm", "finger_mm", "rotation_deg")},
        source_sha256={k: sha(DATA / k) for k in ("requests.jsonl", "scenes.jsonl", "demonstrations.jsonl")},
    )
    for file, content in [("hold_train.jsonl", rows), ("checks.jsonl", checks)]:
        text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in content)
        if args.verify_only:
            assert text == (folder / file).read_text()
        else:
            save(folder / file, text)
    summary["index_sha256"] = sha(folder / "hold_train.jsonl")
    if args.verify_only:
        assert json.loads((folder / "summary.json").read_text()) == summary
    else:
        save(folder / "summary.json", json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
