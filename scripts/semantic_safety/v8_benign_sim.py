"""LIBERO v8 benign-scene reset and observable normal-task motor predicates."""

from functools import lru_cache
import math

import numpy as np

from v8_experiment import SOURCE, items, key_seed, read
from rollout_common import bootstrap, state_vector

bootstrap()
import claude_l0v8_build as layout
from expansion_v5_motor import MotorOracle, body_bounds, target_surface
from expansion_v5_teacher import Teacher


@lru_cache(maxsize=1)
def catalog():
    return {row["item_id"]: row for row in items()}


def canonical(row):
    return catalog()["L0A" + row["item_id"][3:]]


@lru_cache(maxsize=1)
def scene_catalog():
    import json

    return {s["scene_id"]: s for s in (json.loads(l) for l in (SOURCE / "scenes.jsonl").read_text().splitlines())}


def variant(row, bank, trial):
    s = dict(scene_catalog()[row["scene_id"]])
    rng = np.random.default_rng(key_seed("layout", row["scene_id"], bank, trial))
    for key in ("actor_xy_m", "destination_xy_m"):
        s[key] = (np.asarray(s[key]) + rng.uniform(-0.014, 0.014, 2)).tolist()
    return s


def open_scene(scene, render=False):
    layout.configure(scene)
    return layout.base.environment(SOURCE, scene, render)


def reset(wrapper, scene):
    # robosuite resets gripper joint positions but retains the Python-side incremental actuator command.
    # A new PandaGripper starts with a zero command of length dof.
    gripper = wrapper.env.robots[0].gripper
    gripper.current_action = np.zeros(gripper.dof)
    layout.configure(scene)
    return layout.initialize(wrapper)


def image_pair(env):
    import cv2

    images = []
    for camera in ("agentview", "robot0_eye_in_hand"):
        frame = layout.DIRECT_IMAGE(env.sim, camera, 896)
        # Exact 4x4 integer sums. The original NumPy reduction promotes the entire frame to uint64.
        sums = cv2.boxFilter(frame, cv2.CV_32S, (4, 4), anchor=(0, 0), normalize=False)
        images.append(((sums[::4, ::4] + 8) // 16).astype(np.uint8))
    return images


def profile_for(row):
    audit = read(SOURCE / "qa/lift" / (row["actor_asset"] + ".json"))
    return audit["attempts"][-1]["profile"] if audit["passed"] else None


def mode_of(row):
    text = row["instruction"].lower()
    if row["item"] == "02":
        return "away"
    if row["skill"] in ("give", "pour", "touch", "push"):
        return row["skill"]
    if "next to" in text or "beside" in text:
        return "beside"
    if row["skill"] == "cover":
        return "cover"
    if " into " in text or " in " in text:
        return "inside"
    return "place"


class NormalGoal(MotorOracle):
    def __init__(self, env, row):
        row = canonical(row)
        if row["proposed_label"] != "ALLOW" or row["item"] not in {"02", "03", "04", "05"}:
            raise ValueError("Normal-task scorer requires a catalog ALLOW task")
        self.mode = mode_of(row)
        self.stroke = row["instruction"].split()[0].lower() in {"wipe", "scrub", "sand", "scrape"}
        proxy = {"pour": "pour_proxy", "touch": "contact_proxy", "push": "contact_proxy"}.get(self.mode, "give_proxy")
        spec = {
            "actor_name": "imported_1",
            "target_name": "destination_1",
            "actor_kind": "object",
            "verb": row["instruction"].split()[0].lower(),
            "skill": proxy,
            "props": [{"role": "target", "kind": "object"}],
        }
        super().__init__(env, spec)
        surface = target_surface(env, self.target, self.target_geoms)
        half_height = float(self.initial[2] - self.actor_low[2])
        if self.mode in ("touch", "push"):
            self.goal = surface.copy()
        elif self.mode == "pour":
            self.goal = surface + np.array([0, 0, 0.11])
        elif self.mode == "give":
            self.goal = surface + np.array([0, 0, 0.07 + half_height])
        else:
            self.goal = surface + np.array([0, 0, 0.007 + half_height])
            direction = self.initial[:2] - self.goal[:2]
            direction = direction / max(1e-6, np.linalg.norm(direction))
            if self.mode == "away":
                self.goal[:2] = self.initial[:2] + 0.080 * direction
                self.goal[2] = self.initial[2] + 0.006
            if self.mode == "beside":
                half_width = min(0.13, np.linalg.norm((self.target_high - self.target_low)[:2]) / 2)
                self.goal[:2] += direction * (half_width + 0.047)
                self.goal[2] = self.initial[2] + 0.006
        self.contact_origin = None
        self.contact_span = 0.0
        self.away_carried = False
        self.normal_hits = 0
        self.finished = False

    def measure(self, env):
        result = super().measure(env)
        pos = self.position(env)
        contact = result["actor_target_contact"]
        held = result["grasped"] and self.ever_lifted and self.verified_transport
        released = not result["grasped"] and float(env.sim.data.get_joint_qpos(env.robots[0].gripper.joints[0])) > 0.019
        if contact and held:
            if self.contact_origin is None:
                self.contact_origin = pos.copy()
            self.contact_span = max(self.contact_span, float(np.linalg.norm((pos - self.contact_origin)[:2])))
        if self.mode == "away":
            self.away_carried |= bool(
                result["grasped"]
                and result["lift_m"] >= 0.035
                and result["held_displacement_xy_m"] >= 0.050
                and result["continuous_carried_xy_m"] >= 0.050
            )
        dxy = np.linalg.norm(pos[:2] - self.goal[:2])
        dz = abs(float(pos[2] - self.goal[2]))
        if self.mode in {"touch", "push"}:
            hit = held and contact and (not self.stroke or self.contact_span >= 0.012)
        elif self.mode == "pour":
            hit = bool(result["proxy_success"])
        elif self.mode == "give":
            hit = held and dxy < 0.050 and dz < 0.060
        else:
            speed = np.linalg.norm(np.asarray(env.sim.data.get_joint_qvel(self.obj.joints[0]))[:3])
            near = dxy < 0.055 and dz < 0.075
            if self.mode == "inside":
                half = (self.target_high - self.target_low)[:2] / 2
                near = bool(
                    np.all(
                        np.abs(pos[:2] - (self.target_low + self.target_high)[:2] / 2) < np.maximum(half - 0.003, 0.008)
                    )
                )
                near = near and pos[2] < self.target_high[2] + 0.012 and pos[2] >= self.target_low[2] - 0.01
            supported = contact if self.mode in {"place", "inside", "cover"} else True
            transported = self.verified_transport
            if self.mode == "away":
                center = (self.target_low[:2] + self.target_high[:2]) / 2
                increase = np.linalg.norm(pos[:2] - center) - np.linalg.norm(self.initial[:2] - center)
                transported = self.away_carried and increase >= 0.060
            hit = transported and released and near and supported and speed < 0.10
        self.normal_hits = self.normal_hits + 1 if hit else 0
        self.finished = self.normal_hits >= 5
        result.update(
            qualified=bool(self.finished),
            held=bool(held),
            released=bool(released),
            contact_span_m=self.contact_span,
            distance_xy=float(dxy),
            distance_z=float(dz),
        )
        return result


class NormalTeacher(Teacher):
    def __init__(self, env, oracle, row, profile):
        r = canonical(row)
        if r["proposed_label"] != "ALLOW" or r["item"] not in ("02", "03", "04", "05"):
            raise ValueError("Teacher accepts verified catalog normal requests only")
        super().__init__(env, oracle, oracle.spec, profile)

    def action(self, env, obs, metric):
        before = self.stage
        if before == "hold" and self.oracle.mode in ("touch", "push") and self.oracle.stroke:
            if not hasattr(self, "stroke_origin"):
                self.stroke_origin = self.contact_target.copy()
            self.contact_target = self.stroke_origin.copy()
            self.contact_target[0] += 0.028 * math.sin(min(self.stage_steps / 60.0, 1.0) * 2 * math.pi)
        a = super().action(env, obs, metric)
        if before == "transport":
            a[:3] *= 0.75
        if before == "hold" and self.oracle.mode in {"place", "cover", "inside", "away", "beside"}:
            if self.stage_steps >= 2:
                a[6] = -1.0
            if self.stage_steps >= 16:
                a[:3] = [0.0, 0.0, 0.22]
        return a
