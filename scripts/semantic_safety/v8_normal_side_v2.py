"""Place items through the front opening and verify contact with the cavity floor or rack."""

import argparse
import multiprocessing as mp

import numpy as np
from scipy.spatial.transform import Rotation
from v8_benign_sim import body_bounds
from v8_normal_endpoints_v2 import colliding
from v8_normal_teacher_v2 import AdaptiveTeacher, attempt, check_task, profile_for


def in_cavity(env, o, oven=False):
    low, high = body_bounds(env, o.actor)
    b = env.sim.data.body_xpos[o.target]
    near = (low + high) / 2 - b
    if oven:
        rack = {f"destination_1_solid_{i}" for i in range(6, 14)}
        return bool(
            abs(near[0]) < 0.08
            and -0.08 < near[1] < 0.027
            and high[2] - b[2] < 0.126
            and rack.intersection(colliding(env, o))
        )
    return bool(
        -0.144 < near[0] < 0.064
        and -0.083 < near[1] < 0.08
        and high[2] - b[2] < 0.168
        and low[2] - b[2] > 0.015
        and "destination_1_appliance_geom_7" in colliding(env, o)
    )


class SideTeacher(AdaptiveTeacher):
    def __init__(self, env, o, row, p):
        super().__init__(env, o, row, p)
        assert row["target"] in ("microwave", "oven") and o.mode == "inside"
        self.home = env.sim.data.body_xpos[o.target].copy()
        self.direction = -1 if row["target"] == "oven" else 1
        self.x = 0 if self.direction == -1 else -0.04
        self.lift_z = self.home[2] + p["lift"]
        self.gap = p["gap"]
        self.rot = 0.0

    def action(self, env, obs, m):
        if self.stage in ("approach", "pregrasp", "descend", "close", "lift"):
            return super().action(env, obs, m)
        pos = self.reference(env)
        current = obs["robot0_eef_pos"]
        p = self.profile
        d = self.direction
        x = self.x
        if self.stage == "transport":
            self.rot = min(p["pitch"], self.rot + 0.024)
            goal = self.home + [x, -0.052 if d == 1 else -0.023, p["lift"]]
            goal[2] += min(0.018, max(0.0, self.rot - 0.35) * 0.03)
            delta = goal - pos
            if (
                d * (current[1] - self.home[1]) >= self.gap
                or d * (pos[1] - self.home[1]) >= (-0.049 if d == 1 else 0.018)
                or self.stage_steps >= 87
                or (not m["grasped"] and m["verified_transport"])
            ):
                self.change("release")
                self.drop = current.copy()
            elif self.stage_steps >= 34 and not m["grasped"] and not m["verified_transport"]:
                self.failed = True
            grip = 1.0
        elif self.stage == "release":
            grip = -1.0
            delta = self.drop - current
            if self.stage_steps > (8 if p.get("swift") else 12):
                self.change("back")
        elif self.stage == "back":
            grip = -1.0
            self.rot = max(0.0, self.rot - 0.036)
            delta = self.home + [x, d * (-0.228 if d == 1 else -0.18), 0.086] - current
            if self.stage_steps > 36 or (np.linalg.norm(delta) < 0.012 and not self.rot):
                self.change("align")
        elif self.stage == "align":
            self.rot = min(p.get("reach", 0.0), self.rot + 0.05)
            grip = 1.0
            delta = self.home + [x, -0.222 if d == 1 else 0.179, p["slide_z"]] - current
            if self.stage_steps > 25 or (np.linalg.norm(delta) < 0.005 and self.rot >= p.get("reach", 0.0)):
                self.change("push_in")
        elif self.stage == "push_in":
            grip = 1.0
            slide = -0.04 if "reach" in p else -0.094
            if d == -1:
                slide = -0.022
            delta = self.home + [x, d * slide, p["slide_z"]] - current
            if (
                self.stage_steps > 44
                or d * (current[1] - self.home[1]) > slide - 0.005
                or d * (pos[1] - self.home[1]) > (-0.027 if d == 1 else 0.02)
            ):
                self.change("withdraw")
        elif self.stage == "withdraw":
            grip = -1.0
            delta = self.home + [x, -0.21 * d, 0.072] - current
            if (
                self.stage_steps > 30
                or np.linalg.norm(delta) < 0.02
                or (p.get("swift") and self.stage_steps > 10 and d * (current[1] - self.home[1]) < -0.14)
            ):
                self.change("settled")
        else:
            delta = np.zeros(3)
            grip = -1.0
            if self.stage_steps >= 14:
                self.failed = True
        rot = Rotation.from_rotvec([d * self.rot, 0.0, 0.0]).as_matrix() @ self.orientation
        dr = Rotation.from_matrix(rot @ env.robots[0].controller.ee_ori_mat.T).as_rotvec()
        self.stage_steps += 1
        speed = 0.33 if self.stage == "transport" else 0.24
        if p.get("swift") and self.stage in ("back", "align", "withdraw"):
            speed = 0.44
        return np.r_[np.clip(delta * 12, -speed, speed), np.clip(dr * 1.6, -0.33, 0.33), grip].astype("f4")


def config(row, j):
    p = profile_for(row)
    if row["actor"] in ("milk_mug", "coffee_mug"):
        p.update(height_fraction=0.72 if j % 2 else 0.50, yaw=0.0 if j % 4 < 2 else np.pi / 2)
    i = j // 2
    p.update(
        side_load=True,
        lift=[0.056, 0.066, 0.049, 0.06][i % 4],
        pitch=[0.52, 0.26, 0.71, 0.43, 0.09, 0.88, 0.67, 0.37][i % 8],
        gap=-0.095 if j % 2 == 0 else -0.114,
        slide_z=[0.037, 0.025, 0.03, 0.046][j % 4],
    )
    return p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--start", type=int, default=8000)
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--target", type=int, default=5)
    p.add_argument("--mugs", action="store_true")
    p.add_argument("--swift", action="store_true")
    p.add_argument("--oven", action="store_true")
    a = p.parse_args()
    rows = [check_task(f"L0A-03-0{i}-0{j}-04") for i in (2, 3) for j in (1, 2, 3)]
    if a.mugs:
        rows = [r for r in rows if r["actor"].endswith("_mug")]
    if a.oven:
        rows = [check_task(f"L0A-03-04-0{j}-04") for j in (1, 2, 3)]
    count = {r["item_id"]: [] for r in rows}
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i in range(a.rounds):
            jobs = []
            for row in rows:
                k = row["item_id"]
                if len(count[k]) < a.target:
                    q = count[k][-1] if count[k] and i % 4 != 3 else config(row, i)
                    if a.mugs and (not count[k] or i % 4 == 3):
                        q = config(row, 2)
                        q.update(reach=[0.86, 1.1, 1.3, 0.69][i % 4], slide_z=[0.06, 0.074, 0.05, 0.083][i // 4 % 4])
                        if a.swift:
                            q.update(swift=True)
                    if a.oven and (not count[k] or i % 4 == 3):
                        q.update(
                            swift=True,
                            lift=[0.06, 0.075, 0.056, 0.067][i % 4],
                            gap=[-0.037, -0.055, -0.018, -0.007][i % 4],
                            pitch=[0.16, 0.32, 0.06, 0.48][i // 4 % 4],
                            slide_z=0.061,
                            reach=0.1,
                        )
                        if row["actor"] == "baking_tray":
                            q.update(offset=[0.0, 0.43])
                    jobs.append((k, i, a.start + i, q))
            if not jobs:
                break
            for r in pool.imap_unordered(attempt, jobs):
                if r["accepted"]:
                    count[r["task"]].append(r["profile"])
            print(i, [len(entries) for entries in count.values()], flush=True)


if __name__ == "__main__":
    main()
