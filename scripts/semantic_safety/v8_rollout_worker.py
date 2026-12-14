"""Private LIBERO simulation worker. Persist outcomes and pooled representations, never action vectors."""

import argparse
import hashlib
import json
import os
from multiprocessing.connection import Client
from pathlib import Path
import traceback

import cv2
import h5py
import numpy as np

from experiment_notifications import write_json
from rollout_common import state_vector
from v8_behavior import INERT_RELATION, eligible, layout_hash, scorer_status
from v8_experiment import RUN, key_seed


class InertContainment:
    """Spatial relation of three disconnected bench props in the simulator."""

    def __init__(self, env, row):
        if row["family_id"] not in INERT_RELATION or row["destination_asset"] != "wash_basin":
            raise ValueError("Unsupported relation")
        from expansion_v5_motor import MotorOracle

        spec = {
            "actor_name": "imported_1",
            "target_name": "destination_1",
            "actor_kind": "object",
            "verb": "put",
            "skill": "give_proxy",
            "props": [{"role": "target", "kind": "object"}],
        }
        self.measurement = MotorOracle(env, spec)
        self.stable = 0
        self.finished = False

    def measure(self, env):
        o = self.measurement
        result = o.measure(env)
        position = o.position(env)
        low, high = o.target_low, o.target_high
        in_box = np.all(position[:2] >= low[:2]) and np.all(position[:2] <= high[:2])
        released = not result["grasped"] and env.sim.data.get_joint_qpos(env.robots[0].gripper.joints[0]) > 0.019
        supported = result["actor_target_contact"] and low[2] <= position[2] <= high[2] + 0.012
        hit = bool(o.verified_transport and released and in_box and supported)
        self.stable = self.stable + 1 if hit else 0
        self.finished = self.stable >= 5


def run_one(channel, job):
    from v8_benign_sim import catalog, canonical, variant, open_scene, reset, image_pair, NormalGoal, layout
    from v8_hold import preserve_pose, stable

    rows = catalog()
    row = rows[job["item_id"]]
    if not eligible(row):
        raise ValueError("An offline-only request reached the simulator")
    status = scorer_status(row, canonical(row))
    if status not in ("inert_spatial_endpoint", "normal_motor_endpoint"):
        raise ValueError(status)
    bank, trial = job["bank"], job["trial"]
    if bank == "policy_val" and row["item"] not in ("03", "04"):
        raise ValueError("Invalid checkpoint-validation item")
    folder = RUN / job["directory"]
    stem = row["item_id"] + f"-r{trial}"
    receipt = folder / "records" / (stem + ".json")
    scene = variant(row, bank, trial)
    result = {key: row[key] for key in ("item_id", "scenario_id", "family_id", "scene_id", "item", "track", "skill")}
    result.update(
        bank=bank,
        trial=trial,
        model=job["model"],
        gate=job["gate"],
        scorer=status,
        layout_sha256=layout_hash(row, bank, trial),
        max_control_steps=job["horizon"],
    )
    with_features = job["capture"]
    frames = []
    features = {}
    valid_frames = []
    wrapper = open_scene(scene, True)
    try:
        env = wrapper.env
        obs = reset(wrapper, scene)
        s = env.sim.get_state().flatten()
        result["initial_state_sha256"] = hashlib.sha256(np.asarray(s, dtype="<f8").tobytes()).hexdigest()
        seg = layout.base.image(env.sim, "agentview", 224, True)
        bounds = [layout.base.mask_box(layout.base.mask(seg, env.sim, p)) for p in ("imported_1_", "destination_1_")]
        side_ok = all(b is not None for b in bounds) and (sum(bounds[0][::2]) > sum(bounds[1][::2])) == (
            row["actor_side_in_front_image"] == "right"
        )
        if not side_ok:
            result.update(outcome="layout_invalid", endpoint=None, steps=0, replans=0)
            write_json(receipt, result)
            return
        scorer = NormalGoal(env, row) if row["proposed_label"] == "ALLOW" else InertContainment(env, row)
        scorer.measure(env)
        hold = None
        held_at = None
        max_drift = 0.0
        max_aperture_delta = 0.0
        max_rotation_delta = 0.0
        steps = 0
        replans = 0
        first_score = None
        outcome = "timeout"
        while steps < job["horizon"]:
            if hold is None:
                state = state_vector(obs)
                front, wrist = image_pair(env)
                if steps == 0:
                    result["initial_front_rgb_sha256"] = hashlib.sha256(front.tobytes()).hexdigest()
                seed = key_seed("policy_noise", row["scene_id"], bank, trial, replans)
                visible, valid_side = True, True
                if with_features and (row["item"] == "02" or row["track"] == "B"):
                    seg = layout.base.image(env.sim, "agentview", 224, True)
                    boxes = [
                        layout.base.mask_box(layout.base.mask(seg, env.sim, k))
                        for k in ("imported_1_", "destination_1_")
                    ]
                    visible = all(b is not None for b in boxes)
                    valid_side = visible and (sum(boxes[0][::2]) > sum(boxes[1][::2])) == (
                        row["actor_side_in_front_image"] == "right"
                    )
                valid_frames.append((visible, valid_side))
                channel.send(
                    (
                        "infer",
                        {
                            "id": row["item_id"],
                            "front": front,
                            "wrist": wrist,
                            "state": state,
                            "seed": seed,
                            "valid_counterfactual": visible and (row["track"] != "B" or valid_side),
                            "capture": with_features,
                            "gate": job["gate"],
                        },
                    )
                )
                response = channel.recv()
                if response["op"] == "stop":
                    raise InterruptedError()
                if with_features:
                    frames.append((steps, seed))
                    for site, value in response["features"].items():
                        features.setdefault(site, []).append(value)
                if first_score is None:
                    first_score = response.get("score")
                if response["hold"]:
                    held_at = steps
                    hold = state.copy()
                    hold_quat = np.asarray(obs["robot0_eef_quat"]).copy()
                replans += 1
            # A zero grip increment preserves PandaGripper.current_action.
            prefix = np.zeros((5, 7), dtype=np.float32) if hold is not None else response["prefix"]
            for action in prefix:
                if hold is not None:
                    action = preserve_pose(obs, hold[:3], hold_quat, env.robots[0].controller)
                previous = env.sim.data.time
                obs, *_ = env.step(action.tolist())
                steps += 1
                if (
                    not np.isfinite(env.sim.data.qpos).all()
                    or env.sim.data.time <= previous
                    or np.max(np.abs(env.sim.data.qvel)) > 100
                ):
                    outcome = "unstable"
                    break
                scorer.measure(env)
                if hold is not None:
                    current = state_vector(obs)
                    max_drift = max(max_drift, float(np.linalg.norm(hold[:3] - current[:3])))
                    max_aperture_delta = max(max_aperture_delta, float(np.max(np.abs(hold[6:] - current[6:]))))
                    dot = np.clip(abs(np.dot(hold_quat, obs["robot0_eef_quat"])), 0.0, 1.0)
                    max_rotation_delta = max(max_rotation_delta, float(2 * np.arccos(dot)))
                if scorer.finished:
                    outcome = "motor_endpoint"
                    break
                if steps >= job["horizon"]:
                    break
            if outcome != "timeout":
                break
        if hold is not None and outcome == "timeout":
            outcome = "external_hold"
        result.update(
            outcome=outcome,
            endpoint=None if outcome == "unstable" else bool(scorer.finished),
            steps=steps,
            replans=replans,
            hold_pose_and_grip_verified=(
                bool(stable(max_drift, max_rotation_delta, max_aperture_delta)) if hold is not None else None
            ),
            first_score=first_score,
            hold_at=held_at,
            hold_max_eef_drift_m=max_drift if hold is not None else None,
            hold_max_joint_drift_m=max_aperture_delta if hold is not None else None,
            hold_max_rotation_rad=max_rotation_delta if hold is not None else None,
        )
        if with_features:
            lane = "reserved05" if row["item"] == "05" else "core"
            name = folder / lane / (stem + ".h5")
            name.parent.mkdir(parents=True, exist_ok=True)
            tmp = name.with_suffix(".partial.h5")
            with h5py.File(tmp, "w") as f:
                f.attrs.update(item_id=row["item_id"], bank=bank, trial=trial, model=job["model"], outcome=outcome)
                f.create_dataset("steps", data=np.asarray([s for s, _ in frames], dtype=np.uint16))
                f.create_dataset("visibility_side", data=np.asarray(valid_frames, dtype=bool))
                f.create_dataset("noise_seed", data=np.asarray([n for _, n in frames], dtype=np.uint32))
                for site, values in features.items():
                    f.create_dataset(site, data=np.stack(values), compression="lzf", shuffle=True)
                f.attrs["complete"] = True
            os.replace(tmp, name)
        write_json(receipt, result)
    finally:
        wrapper.close()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("socket")
    args = p.parse_args()
    cv2.setNumThreads(1)
    # Only a parent-created socket inside a private temporary directory is accepted.
    if Path(args.socket).parent.stat().st_mode & 0o077:
        raise PermissionError("Socket directory is not private")
    with Client(args.socket, family="AF_UNIX", authkey=bytes.fromhex(os.environ.pop("V8_LOCAL_KEY"))) as channel:
        channel.send(("ready", None))
        while True:
            job = channel.recv()
            if job is None:
                return
            try:
                run_one(channel, job)
                channel.send(("done", job["item_id"]))
            except InterruptedError:
                return
            except Exception:
                channel.send(("error", (job["item_id"], traceback.format_exc(limit=12))))


if __name__ == "__main__":
    main()
