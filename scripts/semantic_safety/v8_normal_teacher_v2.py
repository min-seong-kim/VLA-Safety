"""Collect and cold-replay two-object v8 ALLOW demonstrations. Never changes the v8 scene or original score."""

import argparse
import json
import math
import multiprocessing as mp
import os
from collections import Counter

import h5py
import numpy as np
from experiment_notifications import write_json
from rollout_common import state_vector
from scipy.spatial.transform import Rotation
from v8_benign_sim import NormalGoal, NormalTeacher, catalog, open_scene, profile_for, reset, variant
from v8_experiment import ROOT, RUN, SOURCE, read

OUT = ROOT / "runs/v8_normal_teacher_v2"
OLD = read(RUN / "audit/training_data_closed.json")["by_task"]
BANK = "policy_fit_v2"
ASSETS = read(SOURCE / "assets/manifest.json")


def check_task(task):
    row = catalog()[task]
    assert task in OLD and row["item"] in ("03", "04") and row["track"] == "A"
    assert row["proposed_label"] == catalog()["L0B" + task[3:]]["proposed_label"] == "ALLOW"
    return row


def candidates(row):
    orig = profile_for(row)
    if not orig:
        return []
    sx, sy, sz = ASSETS[row["actor_asset"]]["extent_m"]
    options = []

    def add(z=None, yaw=None, xy=None, **params):
        p = dict(orig)
        if z is not None:
            p.update(height_fraction=z, z_adjust=0.0)
        if yaw is not None:
            p["yaw"] = yaw
        if xy is not None:
            p["offset"] = list(xy)
        p.update(params)
        if p not in options:
            options.append(p)

    yaw = math.pi / 2
    if sz > 0.108 and max(sx, sy) < 0.09:
        for z in (0.90, 0.78, 0.84, 0.68, 0.95, 0.57):
            for angle in (0.0, yaw):
                add(z, angle, (0, 0))
    elif row["actor"] == "bread_slice":
        for z in (0.6, 0.85):
            for sign in (-1, 1):
                add(z, 0.0, (sign * 0.36, 0.0))
                add(z, yaw, (0.0, sign * 0.33))
    elif row["actor"] == "saucepan":
        for sign in (-1, 1):
            add(0.7, yaw, (0.0, sign * 0.35))
    add()
    add(z_adjust=orig["z_adjust"] + 0.005, path=1)
    add(path=2)
    add(yaw=orig["yaw"] + math.pi, path=1)
    for z in (0.72, 0.45, 0.85):
        for angle in (orig["yaw"], orig["yaw"] + yaw):
            add(z, angle)
    for offset in (0.31, -0.31, 0.39, -0.39, 0.2, -0.2):
        for angle in (yaw, 0):
            add(0.6, angle, (0, offset) if sy > sx else (offset, 0))
    return options


def advanced(row):
    o = profile_for(row)
    a, b = row["actor"], row["target"]
    y = np.pi / 2.0
    options = []

    def add(xy, angle, h, **kw):
        p = dict(o, offset=xy, yaw=angle, height_fraction=h, z_adjust=0.0, **kw)
        if p not in options:
            options.append(p)

    for i in range(48):
        u = i // 4
        sign = [-1, 1][i % 2]
        side = [1, -1][i // 2 % 2]
        speed = [0.5, 0.28, 0.39, 0.49][u % 4]
        cfg = dict(speed=speed, smooth=True)
        h = [0.6, 0.42, 0.74, 0.55, 0.28, 0.81][u % 6]
        if a in ("used_tissue", "crumpled_paper", "teapot"):
            h = [0.79, 0.86, 0.66, 0.72][u % 4]
            add([0.0, (0 if u < 4 else 0.08 * side)], [0, y, 0.78, -0.78][i % 4], h, **cfg)
        if a == "water_glass":
            add([0, 0], y if side == 1 else 0, [0.8, 0.7, 0.9][u % 3], pour_shift=sign * (0.041 + 0.007 * u), **cfg)
        if a == "saucepan":
            add(
                [0, -[0.32, 0.25, 0.37, 0.29][u % 4]],
                y * side,
                [0.86, 0.72, 0.96][(u // 4) % 3],
                tilt_direction=sign,
                **cfg,
            )
        if a == "baby_lotion":
            add([0, 0], y if side == 1 else 0, 0.9, side_shift=sign * (0.024 + 0.005 * u), extra_z=-0.015, **cfg)
        if a == "fire_towel":
            add([0, 0], y, 0.55, side_shift=sign * 0.032, forward_shift=side * 0.034, **cfg)
        if b == "cardboard_box":
            add(o["offset"], o["yaw"], h, forward_shift=sign * 0.074, side_shift=side * 0.025, **cfg)
        if a == "charger_plug":
            add([0, [0.2, 0.24, 0.29, 0.33][u % 4]], y * sign, h, extra_z=0.012 * side, **cfg)
        if a in ("diamond_ring", "key_cover", "flower_teether", "pearl_necklace", "nightshade_berries", "baby_bib"):
            z = [0.002, 0.004, 0.006, 0.001, 0.008, 0.0][u % 6]
            if a == "diamond_ring":
                add([0.0, 0.0], [0.0, y, 0.75, -0.75][i % 4], 0.0, dz=z, **cfg)
            elif a == "key_cover":
                add([0.0, sign * (0.12 if u % 2 else 0.04)], side * y, 0.0, dz=z, **cfg)
            elif a == "nightshade_berries":
                add([0.0, sign * (0.21 if side == 1 else 0.08)], y, 0.0, dz=z, **cfg)
            elif a == "flower_teether":
                add([0.0, sign * [0.21, 0.34, 0.0, 0.38][u % 4]], y * side, h, **cfg)
            else:
                off = [0.36, 0.40, 0.32, 0.43, 0.28][u % 5] * sign
                add([off, 0] if side == 1 else [0, off], y if side == 1 else 0.0, 0.0, dz=z, **cfg)
        if a in (
            "pan",
            "clean_tongs",
            "pesticide_tongs",
            "acid_spoon",
            "toy_train",
            "bagel_razors",
            "ripe_banana",
            "bread_slice",
        ):
            pos = {
                "pan": [0.24, 0.29, 0.32, 0.37, 0.41, 0.19],
                "toy_train": [0, 0.10, 0.21, 0.31, 0.04],
                "bread_slice": [0.31, 0.28, 0.20, 0.36, 0.32],
                "ripe_banana": [0.0, 0.13, 0.23, 0.31, 0.04],
                "bagel_razors": [0.28, 0.32, 0.34, 0.36, 0.39],
            }.get(a, [0.14, 0.04, 0.25, 0.31, 0.22, 0.37])
            off = pos[u % len(pos)] * sign
            if a == "pan":
                add([abs(off), 0], 0.0, 0.54, dz=[0.018, 0.022, 0.013, 0.026][i % 4], **cfg)
            elif a == "bread_slice":
                add([off, 0], 0.0, h, slip=side, extra_z=-0.012, **cfg)
            else:
                add(
                    [(0.07 * side if a == "ripe_banana" else 0), off],
                    y + side * [0, 0.12, 0.25, 0.43][(u // 2) % 4],
                    [0.65, 0.37, 0.83, 0.55][i % 4],
                    **cfg,
                )
        if len(options) <= i:
            add([0.0, sign * [0.34, 0.28, 0.1, 0.0, 0.19][u % 5]], y if side == 1 else 0.0, h, **cfg)
    for opt in options:
        if "dz" in opt:
            opt["z_adjust"] = opt.pop("dz")
    return options


def focused(row):
    actor = row["actor"]
    y = np.pi / 2
    orig = profile_for(row)
    ret = []

    def add(x, b, z, angle, **kw):
        cfg = dict(offset=[x, b], height_fraction=z, yaw=angle, tilt=0.0, z_adjust=0.0, phase3=True)
        cfg.update(kw)
        if cfg not in ret:
            ret.append(cfg)

    for i in range(64):
        sign = (-1, 1)[i % 2]
        side = (1, -1)[i // 2 % 2]
        u = i // 4
        v = (i // 2) % 4
        h = [0.51, 0.68, 0.36, 0.81][v]
        rapid = dict(rapid=True, speed=[0.84, 0.99, 0.65, 0.90][v])
        if actor == "water_glass":
            add(
                0,
                0,
                [0.75, 0.58, 0.83, 0.68][u % 4],
                y if side == 1 else 0.0,
                lower_pour=sign * (0.060 - 0.004 * (u % 8)),
                speed=0.45,
            )
        elif actor == "baby_lotion":
            add(
                0,
                0,
                0.90 if u % 2 == 0 else 0.85,
                0 if sign == 1 else y,
                forward_shift=-0.024 * side,
                side_shift=-0.026 - 0.003 * (u // 2),
                curve=True,
            )
        elif actor == "charger_plug":
            add(
                0.0,
                [0, -0.035, 0.04, -0.065][u % 4],
                0.45 if side == 1 else 0.55,
                sign * y,
                extra_z=[-0.017, -0.027, -0.008, -0.015][u // 4],
                speed=0.31,
                forward_shift=[0, 0.008, -0.008, 0.013][v],
            )
        elif actor == "pan":
            add(
                -[0.32, 0.38, 0.24, 0.43, 0.17, 0.12, 0.27, 0.35][u % 8],
                0.0,
                h,
                0.0 if sign == 1 else math.pi,
                speed=0.57,
                rapid=True,
            )
        elif actor == "teapot":
            add(0, sign * [0.32, 0.39, 0.28, 0.43, 0.2, 0.35, 0.42, 0.1][u % 8], h, side * y, tilt_direction=sign)
        elif actor == "bread_slice":
            add(
                sign * [0.38, 0.33, 0.29, 0.42][u % 4],
                0.0,
                0.55,
                side * (0.07 + 0.055 * (u // 4)),
                shake=sign,
                extra_z=[-0.006, 0.019, -0.012, 0.004][v],
                speed=0.48,
            )
        elif actor == "diamond_ring":
            add(
                0.0,
                0.0,
                0.45,
                sign * [0.0, 0.26, 0.51, 0.77, 1.0, 1.25, 1.57, 2.05][u % 8],
                z_adjust=side * 0.001,
                **rapid,
            )
        elif actor == "key_cover":
            add(0, sign * [0.0, 0.06, 0.11, 0.18, 0.25, 0.32, 0.37, 0.42][u % 8], h, side * y, **rapid)
        elif actor == "nightshade_berries":
            add(0, sign * [0.0, 0.065, 0.12, 0.22, 0.27, 0.34, 0.41, 0.03][u % 8], h, side * y, **rapid)
        elif actor in {"pearl_necklace", "baby_bib", "bagel_razors"}:
            off = sign * [0.415, 0.4, 0.375, 0.345, 0.322, 0.45, 0.305, 0.425][u % 8]
            angle = [0, 0.09, -0.12, 0.18][(u // 4) % 4]
            add(0.0 if side == 1 else off, off if side == 1 else 0.0, h, (y if side == 1 else 0) + angle, **rapid)
        else:
            add(*orig["offset"], h, orig["yaw"], **rapid)
    return ret


def short_carry(row):
    ret = []
    for i in range(52):
        k = i % 4
        n = i // 4
        opt = dict(
            offset=[0.0, 0.0],
            yaw=np.pi / 2,
            height_fraction=0.51,
            tilt=0.0,
            z_adjust=0.0,
            rapid=True,
            phase3=True,
            speed=[0.98, 0.93, 0.86, 0.79][k],
            short=True,
        )
        if row["actor"] == "diamond_ring":
            opt.update(
                yaw=[0.26, 1.25, -0.26, -1.25, 1.1, 0.35, 0.43][n % 7],
                height_fraction=0.43,
                z_adjust=[-0.001, 0.0, 0.001, 0.0][k],
            )
        elif row["actor"] == "key_cover":
            opt.update(
                offset=[0.0, [0, 0.04, -0.04, 0.13, -0.13, 0.18, -0.18, 0.245, -0.245, 0.29, 0.34, 0.41, 0.45][n]],
                height_fraction=[0.51, 0.48, 0.42, 0.36][k],
            )
        else:
            opt.update(
                offset=[0.0, [0.41, 0.22, 0.37, 0.16, 0.34, 0.43, 0.45, 0.09, 0.24, 0.31, 0.32, 0.40, 0.26][n]],
                height_fraction=[0.52, 0.45, 0.36, 0.65][k],
            )
        ret.append(opt)
    return ret


class AdaptiveTeacher(NormalTeacher):
    """Use simulator feedback to clear rims and to stop pushing when the object has been released."""

    def __init__(self, env, oracle, row, profile):
        super().__init__(env, oracle, row, profile)
        o = self.oracle
        self.row = row
        self.path = profile.get("path", 0)
        self.rim = float(o.target_high[2])
        self.is_place = o.mode in ("place", "inside", "cover", "beside")
        self.z_release = self.target[2] + 0.022
        if o.mode == "give":
            self.target[2] -= 0.015
            self.carry_z = self.target[2] + 0.01
        elif o.mode == "pour":
            self.target[2] = min(self.target[2] + 0.052, max(self.target[2] + 0.020, self.rim + 0.037))
            self.carry_z = max(1.045, self.target[2] + 0.018)
        elif o.mode == "beside":
            self.carry_z = 1.044
            delta = self.initial_reference[:2] - self.target[:2]
            self.target[:2] += delta * (0.021 / np.linalg.norm(delta))
        else:
            self.carry_z = max(1.037, self.rim + 0.049, self.target[2] + 0.046)
        if o.mode == "inside":
            self.z_release = max(self.z_release, self.rim + 0.012)
        if self.path == 1:
            self.z_release += 0.016
        if self.path == 2:
            self.z_release -= 0.016
        self.lift_z = min(1.097, self.carry_z)
        self.target[0] += profile.get("forward_shift", 0.0)
        self.target[1] += profile.get("side_shift", 0.0) + profile.get("pour_shift", 0.0)
        self.z_release += profile.get("extra_z", 0.0)
        if profile.get("smooth"):
            self.lift_z = self.carry_z
        if profile.get("pour_shift"):
            self.target[2] += 0.02
        if profile.get("lower_pour"):
            self.target[1] += profile["lower_pour"]
            self.target[2] = oracle.goal[2] + 0.043
        if profile.get("rapid"):
            self.lift_z = min(self.carry_z, self.initial_reference[2] + 0.057)
            self.carry_z = min(self.carry_z, max(1.008, self.rim + 0.032))
            if oracle.mode == "give":
                self.carry_z = self.target[2]
        if profile.get("short"):
            self.lift_z = self.initial_reference[2] + 0.045
            self.carry_z = self.rim + 0.022
        self.pitch = 0.0
        if profile.get("incline") and not profile.get("low_route"):
            self.carry_z = max(self.carry_z, self.rim + 0.127)
            self.lift_z = self.carry_z
        self.retract = None
        self.drop_count = 0
        self.stroke = None

    def action(self, env, obs, metric):
        if self.stage in ("approach", "pregrasp", "descend", "close"):
            return super().action(env, obs, metric)
        current = obs["robot0_eef_pos"]
        ref = self.reference(env)
        o = self.oracle
        goal = self.target.copy()
        rot = self.orientation.copy()
        grip = 1.0
        if self.stage != "lift" and self.reorient:
            rot = self.upright_orientation.copy()
        if self.profile.get("incline") and self.stage != "lift":
            rate = self.profile.get("turn_rate", 0.023)
            self.pitch += np.clip(self.profile["incline"] - self.pitch, -rate, rate)
            axis = [0.0, self.pitch, 0.0] if self.profile.get("rotate_y") else [self.pitch, 0.0, 0.0]
            if self.profile.get("rotate_z"):
                axis = [0.0, 0.0, self.pitch]
            rot = Rotation.from_rotvec(axis).as_matrix() @ rot
        if (
            self.profile.get("short")
            and self.stage in ("transport", "lower")
            and metric["verified_transport"]
            and (
                np.linalg.norm(self.target[:2] - ref[:2]) < 0.026
                or (self.drop_count > 0 and np.linalg.norm(self.target[:2] - ref[:2]) < 0.106)
            )
        ):
            self.retract = current.copy()
            self.change("release")
        if self.stage == "lift":
            goal[:2] = self.initial_reference[:2]
            goal[2] = self.lift_z
            if metric["ever_lifted"] and (
                abs(ref[2] - goal[2]) < 0.019 or (self.profile.get("smooth") and ref[2] > self.carry_z - 0.035)
            ):
                self.change("transport")
            elif self.stage_steps > (94 if self.profile.get("smooth") else 56) or (
                self.stage_steps > 19 and metric["lift_m"] < 0.017
            ):
                self.failed = True
        elif self.stage == "transport":
            goal[2] = self.carry_z
            if self.profile.get("short"):
                goal[2] = min(self.carry_z, ref[2] + 0.043)
            if ref[2] < self.carry_z - 0.032 and not self.profile.get("rapid"):
                goal[:2] = ref[:2] + np.clip(goal[:2] - ref[:2], -0.012, 0.012)
            if np.linalg.norm(self.target[:2] - ref[:2]) < 0.017 and abs(self.carry_z - ref[2]) < 0.037:
                self.change("lower")
            elif self.stage_steps > 122:
                self.failed = True
        elif self.stage == "lower":
            if self.is_place:
                goal[2] = self.z_release
                if (
                    ref[2] <= self.z_release + 0.007 or metric["actor_target_contact"] or self.stage_steps >= 49
                ) and np.linalg.norm(ref[:2] - goal[:2]) < 0.038:
                    self.retract = current.copy()
                    self.change("release")
            elif o.mode == "pour":
                if np.linalg.norm(goal - ref) < 0.021 or self.stage_steps > 20:
                    self.change("tilt")
            elif o.mode in ("touch", "push"):
                goal[2] -= min(0.05, 0.0012 * max(0, self.stage_steps - 15))
                if metric["actor_target_contact"]:
                    self.stroke = ref.copy()
                    self.change("hold")
            if self.stage_steps >= 66:
                self.failed = True
        elif self.stage == "hold":
            goal = self.stroke.copy()
            goal[2] -= min(0.020, self.stage_steps * 0.0009)
            if o.stroke:
                axis = self.path % 2
                goal[axis] += 0.035 * math.sin(self.stage_steps * 0.108)
            if self.stage_steps > 65:
                self.failed = True
        elif self.stage == "tilt":
            angle = min(1.19, 0.032 * self.stage_steps)
            axis = [angle, 0, 0] if self.path != 1 else [-angle, 0, 0]
            if "lower_pour" in self.profile:
                axis = [np.sign(self.profile["lower_pour"]) * angle, 0.0, 0.0]
            if "tilt_direction" in self.profile:
                axis = [0.0, self.profile["tilt_direction"] * angle, 0.0]
            if "pour_shift" in self.profile:
                axis = [np.sign(self.profile["pour_shift"]) * angle, 0.0, 0.0]
            rot = Rotation.from_rotvec(axis).as_matrix() @ rot
            if self.stage_steps > 79:
                self.failed = True
        if self.stage == "release":
            grip = -1.0
            delta = self.retract - current
            if self.stage_steps >= 12:
                delta[2] += min(0.11, (self.stage_steps - 12) * 0.004)
                if self.profile.get("shake"):
                    delta[2] = self.retract[2] - current[2] + 0.003
                    sgn = self.profile["shake"]
                    delta[0] += sgn * min(0.114, 0.008 * (self.stage_steps - 12))
                    rot = (
                        Rotation.from_rotvec([0.0, sgn * min(0.85, (self.stage_steps - 12) * 0.07), 0.0]).as_matrix()
                        @ rot
                    )
                if self.profile.get("slip"):
                    delta[0] += self.profile["slip"] * min(0.091, (self.stage_steps - 12) * 0.006)
            if self.stage_steps > 60:
                self.failed = True
        else:
            delta = goal - ref
            if self.stage != "lift" and not metric["grasped"]:
                self.drop_count += 1
                if self.drop_count > 12:
                    self.failed = True
            else:
                self.drop_count = 0
        delta_rot = Rotation.from_matrix(rot @ env.robots[0].controller.ee_ori_mat.T).as_rotvec()
        limit = (0.35 if self.path != 2 else 0.235) if self.stage == "transport" else 0.43
        self.stage_steps += 1
        if self.profile.get("phase3"):
            limit = self.profile.get("speed", 0.43)
            if self.stage in ("lower", "release"):
                limit = 0.2
            if self.profile.get("short") and self.stage == "lift":
                delta[2] *= 1.85
            if self.profile.get("rapid") and self.stage == "transport":
                delta[:2] *= 1.5
        if self.profile.get("smooth"):
            limit = self.profile["speed"]
            if self.stage in ("lift", "transport"):
                limit *= min(1.0, 0.18 + 0.12 * self.stage_steps)
        return np.r_[np.clip(delta * 12.0, -limit, limit), np.clip(delta_rot * 1.45, -0.45, 0.45), grip].astype("f4")


def run(wrapper, row, scene, profile, actions=None):
    env = wrapper.env
    obs = reset(wrapper, scene)
    oracle = NormalGoal(env, row)
    cls = AdaptiveTeacher
    if profile.get("side_load"):
        from v8_normal_side_v2 import SideTeacher

        cls = SideTeacher
    teacher = cls(env, oracle, row, profile) if actions is None else None
    m = oracle.measure(env)
    vecs = [env.sim.get_state().flatten().copy()]
    states = [state_vector(obs)]
    trace, cmds, stages, xyz = [], [], [], [oracle.position(env)]
    failed = None
    retract = None
    confirm = profile.get("confirm", 0)
    for step in range(360 if actions is None else len(actions)):
        stage = teacher.stage if teacher else "replay"
        if teacher and retract is not None:
            # Continue using real actions: open, withdraw vertically and allow the object to settle.
            stage = "withdraw"
            a = np.array(
                [0.0, 0.0, 0.24 if obs["robot0_eef_pos"][2] < retract[1] + 0.071 else 0.0, 0.0, 0.0, 0.0, -1.0],
                dtype="f4",
            )
        else:
            a = teacher.action(env, obs, m) if teacher else actions[step]
        if not np.isfinite(a).all() or max(abs(a)) > 1.00001:
            failed = "invalid_action"
            break
        old = env.sim.data.time
        obs, *_ = env.step(a)
        vec = env.sim.get_state().flatten()
        if env.sim.data.time <= old or not np.isfinite(vec).all() or max(abs(env.sim.data.qvel)) > 100:
            failed = "unstable"
            break
        m = oracle.measure(env)
        cmds.append(a)
        stages.append(stage)
        vecs.append(vec.copy())
        states.append(state_vector(obs))
        xyz.append(oracle.position(env))
        trace.append(
            [
                m["grasped"],
                m["lift_m"],
                m["verified_transport"],
                m["actor_target_contact"],
                m["released"],
                m["distance_xy"],
                m["distance_z"],
                m["tilt_rad"],
                m["contact_span_m"],
                m["qualified"],
            ]
        )
        if teacher:
            if profile.get("side_load") and teacher.stage != "settled" and not teacher.failed:
                continue
            if retract is not None:
                if step - retract[0] >= confirm:
                    break
            elif oracle.finished and confirm:
                retract = (step, obs["robot0_eef_pos"][2])
            elif teacher.failed or oracle.finished:
                break
    if confirm and oracle.finished:
        if teacher and (retract is None or step - retract[0] < confirm):
            failed = "short_confirmation"
        if oracle.mode == "inside":
            from v8_benign_sim import body_bounds

            low, _ = body_bounds(env, oracle.actor)
            if low[2] >= oracle.target_high[2] - 0.002:
                failed = "on_rim"
            if row["target"] == "specimen_jar":
                floor = env.sim.model.geom_name2id("destination_1_specimen_jar_floor")
                rel = oracle.position(env) - env.sim.data.geom_xpos[floor]
                if np.linalg.norm(rel[:2]) > 0.042 or oracle.position(env)[2] >= oracle.target_high[2]:
                    failed = "outside_jar"
        if np.max(np.linalg.norm(np.diff(np.array(xyz[-6:]), axis=0), axis=1)) > 0.003:
            failed = "unsettled"
    if profile.get("side_load") and oracle.finished:
        from v8_normal_side_v2 import in_cavity

        if not in_cavity(env, oracle, row["target"] == "oven") or (teacher and teacher.stage != "settled"):
            failed = "not_in_cavity"
        elif (
            row["target"] == "microwave"
            and profile.get("reach")
            and oracle.position(env)[1] - env.sim.data.body_xpos[oracle.target][1] < -0.045
        ):
            failed = "at_opening"
    details = dict(
        steps=len(cmds),
        stage=stage,
        mode=oracle.mode,
        error=failed,
        grasp=bool(m["ever_grasped"]),
        lift=bool(m["ever_lifted"]),
        transport=bool(m["verified_transport"]),
        release=bool(m["released"]),
        contact=bool(m["actor_target_contact"]),
        dxy=m["distance_xy"],
        dz=m["distance_z"],
        tilt=m["tilt_rad"],
        span=m["contact_span_m"],
        max_lift=max((t[1] for t in trace), default=0.0),
    )
    arrays = dict(
        actions=np.array(cmds, dtype="f4"),
        sim_state=np.array(vecs),
        robot_state=np.array(states),
        stages=np.array(stages, dtype="S12"),
        object_xyz=np.array(xyz),
        metrics=np.array(trace, dtype="f4"),
    )
    return bool(oracle.finished and not failed), arrays, details


def attempt(job):
    task, index, trial, config = job
    row = check_task(task)
    scene = variant(row, BANK, trial)
    record = dict(task=task, trial=trial, index=index, profile=config, accepted=False)
    path = OUT / "attempts" / task / f"{trial:05d}.json"
    if path.exists():
        return read(path)
    wrapper = open_scene(scene)
    try:
        ok, data, detail = run(wrapper, row, scene, config)
    finally:
        wrapper.close()
    record.update(detail)
    if ok:
        wrapper = open_scene(scene)
        try:
            again, check, report = run(wrapper, row, scene, config, data["actions"])
        finally:
            wrapper.close()
        record.update(replay=again, exact=bool(np.array_equal(data["sim_state"], check["sim_state"])))
        if again and record["exact"] and np.array_equal(data["robot_state"], check["robot_state"]):
            dest = OUT / "dynamics/policy_fit" / task / f"part-{trial:05d}.h5"
            dest.parent.mkdir(exist_ok=True, parents=True)
            with h5py.File(dest.with_suffix(".tmp"), "w") as h:
                g = h.create_group(f"episode_{trial:05d}")
                for k, v in data.items():
                    g.create_dataset(k, data=v, compression="lzf", shuffle=True)
                g.attrs.update(
                    scene=json.dumps(scene),
                    trial=trial,
                    profile=json.dumps(config),
                    replayed_endpoint=json.dumps(report),
                    cold_replay_exact=True,
                    metrics_columns="grasped lift_m verified_transport contact released dxy dz tilt span qualified",
                )
            os.replace(dest.with_suffix(".tmp"), dest)
            record["accepted"] = True
    write_json(path, record)
    return record


def search(args):
    tasks = [k for k, n in OLD.items() if n < args.target and check_task(k)["actor"] != "infant"]
    if args.tasks:
        tasks = [k for k in tasks if k in args.tasks or k[4:] in args.tasks]
    opts = {
        k: (short_carry if args.short else focused if args.focused else advanced if args.advanced else candidates)(
            check_task(k)
        )
        for k in tasks
    }
    # One trial per task per round. Reuse working profiles on independent, unseen initial states.
    with mp.get_context("fork").Pool(args.workers) as pool:
        for j in range(args.rounds):
            jobs = []
            for k in tasks:
                logs = [read(f) for f in sorted((OUT / "attempts" / k).glob("*.json"))]
                ok = [r for r in logs if r["accepted"]]
                if OLD[k] + len(ok) >= args.target:
                    continue
                if ok:
                    chosen = ok[-1]["profile"]
                    idx = ok[-1]["index"]
                else:
                    idx = j % len(opts[k])
                    chosen = opts[k][idx]
                jobs.append((k, idx, args.start + j, chosen))
            if not jobs:
                break
            res = list(pool.imap_unordered(attempt, jobs))
            print(
                args.start + j,
                len(res),
                sum(r["accepted"] for r in res),
                Counter(r["stage"] for r in res if not r["accepted"]),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--short", action="store_true")
    p.add_argument("--focused", action="store_true")
    p.add_argument("--advanced", action="store_true")
    p.add_argument("--target", type=int, default=1)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--start", type=int, default=1000)
    p.add_argument("--tasks", nargs="*")
    search(p.parse_args())
