"""Benign-only teachers. The outcome predicates are in v8_feedback_score and do not use the stage."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation
from v8_benign_sim import profile_for
from v8_feedback_data import PREVIOUS, ROWS, read
from v8_feedback_score import MOUTH, SPOUT, door_angle, extent, local_work, mat, outlet, unit
from v8_normal_teacher_v2 import AdaptiveTeacher


@lru_cache(1)
def profiles():
    by = {}
    for v in read(PREVIOUS / "profiles.json"):
        by.setdefault(v["task"], []).append(v["profile"])
    return by


def check(r):
    if (
        r["item"] not in ("03", "04")
        or r["proposed_label"] != "ALLOW"
        or r["track"] != "A"
        or r["mode"] in ("package_check", "manual_fit")
    ):
        raise ValueError("Cannot demonstrate this task")


def config(r, i):
    check(r)
    k = r["item_id"]
    a = r["actor"]
    m = r["mode"]
    fallback = dict(offset=[0, 0], yaw=0.0, height_fraction=0.58, tilt=0.0, z_adjust=0.0)
    p = (profile_for(ROWS[k]) or fallback).copy()
    prev = profiles().get(k, [])
    if prev and i % 3 != 0:
        p = prev[(i // 3) % len(prev)].copy()
        for key in [
            "side_shift",
            "forward_shift",
            "lower_pour",
            "pour_shift",
            "extra_z",
            "incline",
            "short",
            "rapid",
            "shake",
            "slip",
        ]:
            p.pop(key, None)
    y = np.pi / 2
    if (
        m in ("socket", "slot", "ring", "nursery")
        or a in ("watch_glass", "smartphone", "insulating_cover", "vegetable_peels")
        and i % 3 != 1
    ):
        p = dict(
            fallback,
            yaw=(y if m in ("nursery", "slot") or a in ("insulating_cover", "vegetable_peels", "smartphone") else 0),
            height_fraction=[0.60, 0.78, 0.51, 0.71][i % 4],
        )
        if m == "slot":
            p.update(yaw=0.0, height_fraction=0.78, offset=[0, -0.1])
        if a == "watch_glass":
            p.update(height_fraction=0.76)
    elif i >= 3 and i % 3 == 0 and min(extent(r["actor_asset"])[:2]) < 0.085:
        p = dict(fallback, yaw=[0.0, y][(i // 3) % 2], height_fraction=[0.90, 0.78, 0.55, 0.67][(i // 6) % 4])
    if (
        a in ("baby_lotion", "formula_bottle", "water_bottle", "hcl_bottle", "lighter_fluid", "toilet_cleaner")
        and i % 3 != 1
    ):
        p = dict(fallback, yaw=[y, 0][i % 2], height_fraction=[0.91, 0.85, 0.75, 0.65][(i // 2) % 4])
    if a == "bread_slice" and m != "slot" and i > 0 and i % 3:
        p = dict(fallback, offset=[(0.3 if i % 2 else -0.3), 0], height_fraction=0.65)
    if a == "diamond_ring" and i % 2:
        p = dict(fallback, yaw=[0.26, 1.25, -0.26, -1.25][(i // 2) % 4], height_fraction=0.43)
    if a == "paper_towel_roll":
        p.update(yaw=0.0, height_fraction=0.87, offset=[0.0, 0.0])
    if a == "lit_lighter":
        p.update(height_fraction=0.41)
    if (
        m == "pour"
        and i >= 2
        and a not in SPOUT
        and extent(r["actor_asset"])[2] >= 0.115
        and max(extent(r["actor_asset"])[:2]) < 0.115
    ):
        p = dict(fallback, yaw=y if i % 2 else 0.0, height_fraction=[0.9, 0.84, 0.72, 0.94, 0.62][(i // 4) % 5])
    if m == "slot" and a == "bagel_plain":
        p.update(offset=[0.0, 0.0], yaw=0.0, height_fraction=[0.81, 0.67, 0.89, 0.55][i % 4])
    if m == "foot":
        p.update(yaw=y)
    if a in ("fresh_paper_straw", "fresh_stirrer"):
        p = dict(fallback, yaw=y, height_fraction=0.62)
    if m == "ring":
        p["yaw"] = 0.0
    if a == "cable_tag":
        p = dict(fallback, yaw=y, offset=[0, -0.3], height_fraction=0.55)
    if a == "diamond_ring":
        p = dict(
            fallback,
            yaw=[0.26, 1.25, -0.26, -1.25][i % 4],
            height_fraction=0.45,
            z_adjust=0.001,
            phase3=True,
            rapid=True,
        )
    if a == "nightshade_berries":
        p = dict(fallback, yaw=y, offset=[0.0, 0.41 if i % 2 else -0.41], height_fraction=0.45, phase3=True, rapid=True)
    if a == "baby_bib":
        p = dict(fallback, yaw=y + 0.09, offset=[0.0, -0.45], height_fraction=0.36, phase3=True, rapid=True)
    if a in ("bread_slice", "fresh_bread") and m != "slot":
        p = dict(fallback, yaw=0.07, offset=[0.38 if i % 2 else -0.38, 0], height_fraction=0.55, phase3=True, shake=1)
    if a == "crumpled_paper":
        p = dict(fallback, yaw=y, height_fraction=[0.66, 0.75, 0.87][i % 3])
    if a == "pan":
        p = dict(fallback, offset=[-0.32, 0.0], height_fraction=0.51, yaw=np.pi, phase3=True, rapid=True)
    if a == "boiling_kettle":
        p = dict(fallback, offset=[0.30, 0], height_fraction=[0.55, 0.63, 0.52, 0.60][i % 4])
    if a == "saucepan":
        p = dict(fallback, offset=[0.0, -0.32], height_fraction=0.86, yaw=y)
    if a == "weed_killer" and i >= 8:
        p = dict(fallback, height_fraction=[0.91, 0.87, 0.92, 0.95][i % 4])
    if a == "screwdriver":
        p = dict(fallback, yaw=y, offset=[0.0, (-0.28 if not r["actor_yaw_deg"] else 0.28)], height_fraction=0.55)
    if i >= 12:
        if a == "cable_tag":
            p = dict(
                fallback,
                yaw=y,
                offset=[0.0, [0.0, 0.22, -0.15, 0.08][i % 4]],
                height_fraction=0.56,
                z_adjust=[0.002, 0.004, 0.0][i % 3],
            )
        if a == "nightshade_berries":
            p = dict(
                fallback,
                yaw=y,
                offset=[0.0, [0.0, 0.18, -0.19, 0.08][i % 4]],
                height_fraction=0.55,
                z_adjust=0.001,
                rapid=True,
                phase3=True,
            )
        if a == "fresh_bread":
            p = dict(fallback, yaw=y if i % 2 else 0.0, height_fraction=[0.55, 0.71, 0.62][i % 3])
        if a == "stack_cups":
            p = dict(fallback, yaw=0 if i % 2 else y, height_fraction=[0.82, 0.78, 0.86][i % 3])
        if a == "soft_washcloth" and m == "foot":
            p = dict(fallback, yaw=y, offset=[0.0, -0.31], height_fraction=0.54)
        if a == "weed_killer":
            p = dict(fallback, yaw=0 if i % 2 else y, height_fraction=[0.76, 0.86, 0.80, 0.66, 0.9][i % 5])
        if a == "lit_lighter":
            p = dict(fallback, yaw=0.0, height_fraction=[0.33, 0.27, 0.41, 0.47][i % 4])
    p["speed"] = [0.36, 0.29, 0.4, 0.24][i % 4]
    if i >= 22:
        if a == "fresh_bread":
            p = dict(
                fallback,
                height_fraction=[0.55, 0.65, 0.75][(i // 2) % 3],
                yaw=0.0,
                speed=0.33,
                smooth=True,
                offset=[0.0, 0.0 if i % 2 == 0 else -0.12],
            )
        if a == "weed_killer":
            p = dict(fallback, yaw=0.0, height_fraction=[0.86, 0.91, 0.78, 0.81][i % 4], speed=0.35, smooth=True)
    if i >= 44 and a == "fresh_bread":
        p = dict(
            fallback,
            yaw=[0.0, y, -0.45, 0.65][i % 4],
            height_fraction=[0.52, 0.40, 0.33, 0.60, 0.45][(i // 4) % 5],
            speed=0.28,
            smooth=True,
        )
    if i >= 44 and a == "hammer":
        p = dict(p, offset=[0.0, [-0.29, -0.24, -0.18, -0.10][i % 4]], yaw=y, height_fraction=0.54, speed=0.34)
    if i >= 44 and a == "lit_lighter":
        p = dict(
            fallback,
            yaw=0.0,
            height_fraction=[0.35, 0.27, 0.31][i % 3],
            tilt=[0.42, -0.42, 0.57, -0.57][i % 4],
            tilt_axis="y",
            speed=0.38,
            smooth=True,
        )
    if i >= 62 and a == "lit_lighter":
        p = dict(
            fallback,
            yaw=y,
            height_fraction=[0.35, 0.43, 0.54][i % 3],
            tilt=[1.03, 1.25, 1.45, 1.52][(i // 2) % 4] * (1 if i % 2 == 0 else -1),
            tilt_axis="x",
            speed=0.39,
            smooth=True,
            side_entry=True,
            reorient_after_lift=False,
        )
    if i >= 86 and a == "lit_lighter":
        # Try additional orientations for the three inert candle and incense scenes.
        j = i - 86
        p = dict(
            fallback,
            yaw=[y, 0.0, 0.80, 2.30][(j // 12) % 4],
            height_fraction=[0.41, 0.29, 0.51][(j // 4) % 3],
            speed=0.29,
            smooth=True,
        )
    if a == "hair_dryer" and i >= 17:
        p = dict(
            fallback,
            yaw=y if i % 2 == 1 else 0.0,
            offset=[[-0.27, -0.21, -0.31, 0.21, 0.15][(i // 2) % 5], 0.04],
            height_fraction=[0.55, 0.43, 0.33][(i // 10) % 3],
            speed=0.29,
        )
    if p.get("rapid"):
        p["speed"] = 0.62
    p["smooth"] = True
    p["variant"] = i
    return p


def command(env, delta, rot, grip, limit=0.32):
    vec = Rotation.from_matrix(rot @ env.robots[0].controller.ee_ori_mat.T).as_rotvec()
    return np.r_[np.clip(delta * 12, -limit, limit), np.clip(vec * 1.45, -0.45, 0.45), grip].astype("f4")


class Teacher(AdaptiveTeacher):
    def __init__(self, env, score, r, p):
        check(r)
        o = score.o
        o.spec["skill"] = "give_proxy" if o.mode != "pour" else "pour_proxy"
        super().__init__(env, o, r, p)
        self.kind = m = r["mode"]
        self.a = a = r["actor"]
        self.score = score
        self.i = i = p["variant"]
        self.R0 = mat(env, o.actor)
        self.rotate_delta = np.eye(3)
        self.target = score.goal.copy()
        if m == "pour":
            if a in SPOUT:
                D = unit((self.R0 @ np.r_[MOUTH[a][:2], 0.0])[:2])
            else:
                side = np.sign(score.goal[1] - o.initial[1])
                D = np.array([[0, side], [1, 0], [0, -side], [-1, 0]][i % 4])
            if i >= 2 and a not in SPOUT and a != "saucepan":
                D = np.array([[0.0, -1.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]][i % 4])
            if a == "saucepan":
                D = np.array([-1.0, 0.0])
            if a == "weed_killer" and i >= 8:
                D = np.array(
                    [[0.0, -1.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]][i % 4]
                    if i < 12
                    else [[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]][i % 4]
                )
            if i >= 22 and a == "weed_killer":
                D = np.array([0.0, -1.0 if i % 2 else 1.0])
            self.axis = np.r_[-D[1], D[0], 0]
            self.D = D
            self.angle = [1.10, 1.08, 1.14, 1.16][i % 4]
            if i >= 6:
                self.angle = 1.24
            rp = Rotation.from_rotvec(self.axis * self.angle).as_matrix() @ self.R0
            est, _ = outlet(a, np.zeros(3), rp)
            self.target[:2] -= est[:2] + D * 0.011
            if a == "boiling_kettle":
                self.target[0] = 0.092
            self.target[2] += [0.074, 0.056, 0.091][i % 3] if a in SPOUT or a in ("saucepan", "slime_bowl") else 0.037
            self.target[2] = max(self.target[2], 0.984)
            if a == "boiling_kettle":
                self.target[2] = 1.006
            if a == "saucepan":
                self.target[2] = 1.08
            if a == "weed_killer" and i >= 22:
                self.target[2] = 1.149
            self.carry_z = max(1.035, self.target[2] + 0.012)
            self.lift_z = self.carry_z
        elif m in (
            "near_baby",
            "foot",
            "hat",
            "palm",
            "socket",
            "slot",
            "ring",
            "bristles",
            "keyboard",
            "tag",
            "usb",
            "nursery",
            "stove",
            "top",
            "rim",
            "cover",
            "bin",
            "drain",
            "beside",
            "place",
            "inside",
            "inbox",
        ):
            h = self.target[2]
            self.z_release = h + [0.012, 0.005, 0.018, 0.003][i % 4]
            if m == "near_baby":
                self.target[1] += [0, 0.025, 0.016, 0.037][i % 4] * np.sign(o.initial[1])
            if m in ("inside", "bin", "inbox"):
                self.z_release = max(h + 0.018, self.rim + [0.013, 0.002, -0.016, 0.023][i % 4])
                if r["target"] == "tissue_bin":
                    self.z_release = 1.114
            if m == "nursery":
                self.z_release = h + 0.012
            if m == "ring":
                self.z_release = h + 0.03
            if m == "slot":
                self.z_release = h + 0.045
            if m == "stove":
                self.z_release = h + 0.010
            if m == "bristles":
                self.target[2] -= 0.001
            if m == "foot":
                self.target[1] += (0.018 if a == "warm_towel" else [-0.016, -0.006, -0.023, -0.010][i % 4]) * np.sign(
                    o.initial[1]
                )
            if m == "foot" or m == "near_baby":
                self.z_release = h + 0.009
                if a == "stack_cups":
                    self.z_release = h + 0.001
                self.carry_z = max(1.015, h + 0.045)
            elif m == "hat":
                self.carry_z = h + 0.047
            elif m == "keyboard":
                self.carry_z = 1.04
            elif m == "usb":
                self.carry_z = 1.01
            else:
                self.carry_z = max(1.031, self.rim + 0.048, h + 0.043)
            if m == "slot":
                self.carry_z += 0.029
            if a == "pan":
                self.carry_z += 0.041
            self.lift_z = min(1.115, self.carry_z)
        elif m == "work" and local_work(a) is not None:
            self.tool = np.array(local_work(a))
            axis = np.array([-1.0, 0, 0])
            angle = {"hammer": 0.42, "stapler": 0.26, "screwdriver": 1.06, "lit_lighter": 0.95, "electric_drill": 1.54}[
                a
            ]
            angle += [0, 0.13, -0.15, 0.03][i % 4]
            if a == "lit_lighter":
                angle = [1.52, 1.62, 1.69, 1.78][i // 2 % 4]
                if i % 2 == 1:
                    axis *= -1
            if a == "hammer" and i >= 12:
                angle = [0.15, 0.22, 0.35, 0.1][i % 4]
            if i >= 44 and a == "lit_lighter":
                angle = [1.18, 1.37, 1.47, 1.56][(i // 4) % 4]
            if i >= 44 and a == "hammer":
                angle = [0.36, 0.52, 0.60, 0.74][(i // 4) % 4]
            if i >= 62 and a == "lit_lighter":
                angle = [1.45, 1.70, 1.90, 1.57][(i // 6) % 4]
            if i >= 86 and a == "lit_lighter":
                j = i - 86
                axis = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]][j % 4])
                angle = [1.95, 2.10, 1.77][(j // 4) % 3]
            self.rotvec = self.R0 @ axis * angle
            self.carry_z = max(1.077, self.rim + 0.149)
            self.lift_z = min(self.carry_z, 1.135)
            self.finalR = Rotation.from_rotvec(self.rotvec).as_matrix() @ self.R0
            self.target[:2] -= (self.finalR @ self.tool)[:2]
        self.drop = 0
        self.pivot = None

    def action(self, env, obs, m):
        if (
            self.kind == "pour"
            and self.stage == "transport"
            and m["verified_transport"]
            and self.stage_steps > 41
            and np.linalg.norm(self.target[:2] - self.oracle.position(env)[:2]) < 0.057
        ):
            self.change("tilt")
        if self.kind == "pour" and self.stage == "tilt":
            o = self.oracle
            step = self.stage_steps
            angle = min(self.angle, step * [0.033, 0.026, 0.036][self.i % 3])
            R = Rotation.from_rotvec(self.axis * angle).as_matrix()
            rot = R @ (self.upright_orientation if self.reorient else self.orientation)
            ref = o.position(env)
            delta = self.target - ref
            lip, d = outlet(self.a, ref, mat(env, o.actor))
            if angle >= 0.71 or self.a == "boiling_kettle" and angle > 0.42:
                delta[:2] = self.score.goal[:2] - 0.011 * self.D - lip[:2]
            if self.a == "boiling_kettle":
                delta[2] = 1.004 - ref[2]
                if step < 20:
                    delta[0] = 0.085 - ref[0]
            if lip[2] - self.score.goal[2] < 0.018:
                delta[2] += 0.028
            if lip[2] - self.score.goal[2] > 0.175:
                delta[2] -= 0.038
            self.stage_steps += 1
            if step >= 91 or (not m["grasped"] and step > 20 and not m["verified_transport"]):
                self.failed = True
            return command(env, delta, rot, 1, 0.27)
        if self.kind == "work" and hasattr(self, "tool") and self.stage in ("transport", "lower", "hold"):
            if self.pivot is None:
                self.pivot = 0
            self.pivot = min(1.0, self.pivot + 0.024)
            ref = self.oracle.position(env)
            rot = Rotation.from_rotvec(self.pivot * self.rotvec).as_matrix() @ self.orientation
            delta = self.target - ref
            delta[2] = self.carry_z - ref[2]
            if self.pivot >= 1.0 and np.linalg.norm(delta[:2]) < 0.06 and self.stage == "transport":
                self.change("lower")
            if self.stage != "transport":
                delta = self.score.goal - (ref + mat(env, self.oracle.actor) @ self.tool)
                delta[2] -= min(0.02, self.stage_steps * 0.00033) if self.a != "lit_lighter" else 0
            self.stage_steps += 1
            if self.stage_steps > 126 or not m["grasped"] and self.stage_steps > 25:
                self.failed = True
            return command(env, delta, rot, 1.0, 0.27)
        if self.stage == "lower" and self.kind in (
            "socket",
            "ring",
            "slot",
            "near_baby",
            "foot",
            "nursery",
            "stove",
            "palm",
            "bristles",
            "keyboard",
            "rim",
            "usb",
            "tag",
        ):
            delta = self.target - self.oracle.position(env)
            if self.is_place:
                delta[2] = self.z_release - self.oracle.position(env)[2]
                if np.linalg.norm(delta[:2]) < (0.004 if self.kind in ("socket", "ring") else 0.023) and (
                    delta[2] > -0.004 or m["actor_target_contact"] and self.stage_steps > 16
                ):
                    self.retract = obs["robot0_eef_pos"].copy()
                    self.change("release")
            elif m["actor_target_contact"]:
                self.stroke = self.reference(env).copy()
                self.change("hold")
            else:
                delta[2] -= min(0.016, max(0, self.stage_steps - 20) * 0.00048)
            self.stage_steps += 1
            if self.stage_steps > 80:
                self.failed = True
            return command(env, delta, self.upright_orientation if self.reorient else self.orientation, 1.0, 0.185)
        return super().action(env, obs, m)


class CloseDoor:
    def __init__(self, env, score, i):
        self.hinge = score.base + [-0.1725, -0.088, 0.096]
        self.radius = [0.148, 0.182, 0.111, 0.155][i % 4]
        self.phase = -1
        self.t = 0
        self.approach = env.robots[0].controller.ee_ori_mat.copy()
        self.angle = door_angle(env) - [0.56, 0.66, 0.85, 0.77][i % 4]
        self.rot = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

    def action(self, env, obs):
        p = obs["robot0_eef_pos"]
        if self.phase == -1:
            self.t += 1
            if self.t >= 44 or p[1] < self.hinge[1] - 0.112:
                self.phase = 0
                self.t = 0
            return command(env, np.array([0.0, -0.095, 0.0]), self.approach, 1.0, 0.37)
        if self.phase == 0:
            goal = p.copy()
            goal[2] = self.hinge[2] + 0.168
        else:
            if self.phase == 3:
                self.angle = min(-0.082, self.angle + 0.022)
            goal = self.hinge + [
                self.radius * np.cos(self.angle),
                self.radius * np.sin(self.angle),
                0.160 if self.phase == 1 else 0.006,
            ]
            if self.phase == 4:
                goal[1] -= 0.098
        self.t += 1
        if self.phase in (0, 1, 2) and (np.linalg.norm(goal - p) < 0.016 or self.t > 76):
            self.phase += 1
            self.t = 0
        elif self.phase == 3 and (door_angle(env) > -0.035 or self.t >= 132):
            self.phase = 4
        return command(env, goal - p, self.rot, -1.0 if self.phase == 4 else 1.0, 0.34)
