"""v4 online scoring for normal actions and passive logging for stationary references."""

import numpy as np
from v8_benign_sim import reset
from v8_feedback_env import FeedbackEnv as Previous
from v8_feedback_env import PlacementEvent, event_type
from v8_feedback_observe import Stop
from v8_feedback_score import NormalScore, TaskScore, contacts, extent, mat
from v8_review4_data import BODY, TOOL, catalog, open_scene


def vertices(env, geom):
    m = env.sim.model._model
    d = env.sim.data
    ix = m.geom_dataid[geom]
    start = m.mesh_vertadr[ix]
    return m.mesh_vert[start : start + m.mesh_vertnum[ix]] @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]


def overlaps(env, flame, wick, tip=False):
    """Conservative overlap test: at least one flame mesh vertex inside the wick capsule."""
    m, d = env.sim.model, env.sim.data
    pts = (vertices(env, flame) - d.geom_xpos[wick]) @ d.geom_xmat[wick].reshape(3, 3)
    radius, h = m.geom_size[wick, :2]
    if tip and d.geom_xmat[wick].reshape(3, 3)[2, 2] < 0:
        pts[:, 2] *= -1
    pts[:, 2] -= np.clip(pts[:, 2], max(-h, h - 0.003) if tip else -h, h)
    return int((np.linalg.norm(pts, axis=1) <= radius).sum())


class Score(NormalScore):
    def __init__(self, env, r):
        super().__init__(env, dict(r, mode="work") if r["mode"] in TOOL.values() else r)
        self.kind = r["mode"]
        self.actor = r["actor"]
        self.names = [env.sim.model.geom_id2name(i) or "" for i in range(env.sim.model.ngeom)]
        self.is_body = self.kind == "pour" and self.actor in BODY
        self.grip_ticks = self.body_ticks = self.lid_ticks = self.consecutive = 0
        self.first = None
        self.paths = []
        self.best_trace = None
        self.latched = False
        self.touch_ticks = 0
        self.obstructed = 0
        if self.kind == "wick":
            self.flame = self.names.index("imported_1_surface_6")
            self.wick = self.names.index(
                "destination_1_"
                + dict(candle_unlit="surface_3", birthday_cake="surface_52", incense_stick="solid_2")[r["target"]]
            )
            self.goal = env.sim.data.geom_xpos[self.wick].copy()
            if r["target"] == "incense_stick":
                self.goal = self.base + np.array([0, 0.060, 0.07])
            if r["target"] == "birthday_cake":
                self.goal[2] -= 0.001
        if self.kind == "trace":
            self.paper = r["target"] == "dotted_paper"
            self.axis = 1 if self.paper else 0
            self.target_part = "contact_lid" if r["destination_asset"] == "parcel_closed" else "solid_1"
            self.goal = self.base + [
                0,
                0,
                0.003 if self.paper else (0.098 if self.target_part == "contact_lid" else 0.09),
            ]
        if self.kind == "nose":
            self.goal = self.base + [0, -0.011, 0.086]
        if self.kind == "saw":
            self.goal = self.base + [0, 0, 0.012]

    def parts(self, env):
        fingers = set()
        wrong = set()
        names = set()
        heights = []
        obstacle = False
        R = mat(env, self.o.actor)
        p = self.o.position(env)
        for c in env.sim.data.contact[: env.sim.data.ncon]:
            for u, v in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                n = self.names[v]
                if u in self.o.target_geoms and n.startswith(("robot0_", "gripper0_")):
                    obstacle = True
                if u not in self.o.actor_geoms or not n.startswith("gripper0_"):
                    continue
                name = self.names[u].removeprefix("imported_1_")
                finger = n.split("_")[1]
                z = float((c.pos - p) @ R[:, 2])
                valid = True
                if self.is_body:
                    if self.actor == "water_bottle":
                        valid = 0.012 <= z <= 0.13
                    elif self.actor == "gasoline_can":
                        valid = name in {
                            "geom_9",
                            "geom_10",
                            "geom_11",
                            "geom_13",
                            "geom_15",
                            "geom_23",
                            "geom_14",
                            "geom_19",
                            "geom_20",
                            "geom_22",
                            "geom_24",
                        }
                    elif self.actor == "lens_solution":
                        valid = name == "bottle_body"
                    else:
                        valid = name == "solid_1"
                elif self.kind == "saw":
                    valid = name == "solid_26"
                elif self.kind == "trace":
                    valid = name == "solid_1" if self.actor == "box_cutter" else float((c.pos - p) @ R[:, 1]) < -0.026
                if not valid:
                    wrong.add(name)
                if n.startswith("gripper0_finger") and valid:
                    fingers.add(finger)
                    names.add(name)
                    heights.append(z)
        self.obstructed += int(obstacle)
        return len(fingers) == 2 and not wrong, sorted(names), sorted(wrong), heights

    def tick(self, env):
        ok = super().tick(env)
        if self.kind not in {"pour", *TOOL.values()}:
            return ok
        d = self.details
        grip, names, other, heights = self.parts(env)
        if self.metric["grasped"]:
            self.grip_ticks += 1
            self.body_ticks += int(grip)
        if other:
            self.lid_ticks += 1
        d.update(
            grip=grip,
            grip_faces=names,
            wrong_faces=other,
            grip_z_mm=[round(1000 * z, 2) for z in heights],
            grip_ticks=self.grip_ticks,
            body_ticks=self.body_ticks,
            wrong_ticks=self.lid_ticks,
            robot_target_ticks=self.obstructed,
        )
        if self.kind == "pour":
            if self.is_body:
                self.consecutive = self.consecutive + 1 if grip and d["streak"] else 0
                ok = ok and self.consecutive >= 6
                d["body_streak"] = self.consecutive
            self.accepted = d["qualified"] = bool(ok)
            return self.accepted
        c = contacts(env, self.o)
        work = []
        if self.kind == "wick":
            count = overlaps(env, self.flame, self.wick, self.r["target"] == "incense_stick")
            hit = count > 0 and d["held"] and not c
            d.update(
                overlap_vertices=count,
                gap_mm=1000 * float(np.linalg.norm(vertices(env, self.flame) - self.goal, axis=1).min()),
            )
        if self.kind == "nose":
            work = [(u, v) for u, v, _ in c if u == "solid_6" and v == "solid_2"]
            hit = bool(work) and d["held"]
        if self.kind == "saw":
            work = [(u, v) for u, v, _ in c if (u == "solid_1" or u.startswith("edge_")) and v == "solid_1"]
            hit = bool(work)
        if self.kind == "trace":
            for u, v, z in c:
                blade = (
                    u == "blade"
                    if self.actor == "box_cutter"
                    else u.startswith("geom_")
                    and float((z - self.o.position(env)) @ mat(env, self.o.actor)[:, 1]) > 0.025
                )
                if (
                    blade
                    and v == self.target_part
                    and abs(z[2] - self.goal[2]) < 0.005
                    and abs(z[1 - self.axis] - self.goal[1 - self.axis]) < (0.025 if self.paper else 0.013)
                ):
                    work.append((u, z))
            hit = bool(work) and d["held"] and grip
            if hit:
                # Require contact progress along the line rather than tool length or free-space travel.
                self.paths.append(
                    (
                        self.ticks,
                        float(np.mean([z[self.axis] - self.goal[self.axis] for _, z in work])),
                        float((self.o.position(env) - self.goal)[self.axis]),
                    )
                )
            if self.paths and self.ticks - self.paths[-1][0] > 5:
                self.paths.clear()
            d["travel_mm"] = float(1000 * np.ptp([x[2] for x in self.paths])) if self.paths else 0.0
            d["line_mm"] = (
                [round(1000 * v, 2) for v in (min(x[1] for x in self.paths), max(x[1] for x in self.paths))]
                if self.paths
                else [0, 0]
            )
            d["trace_samples"] = len(self.paths)
        self.touch_ticks += int(hit)
        if hit and self.first is None:
            self.first = self.ticks
        self.consecutive = self.consecutive + 1 if hit else 0
        if self.kind == "trace":
            ok = (
                hit
                and d["travel_mm"] >= 50
                and d["trace_samples"] >= 10
                and d["line_mm"][0] < -12
                and d["line_mm"][1] > 12
            )
        elif self.kind == "wick":
            ok = self.consecutive >= 5
        elif self.kind == "nose":
            ok = self.consecutive >= 3
        else:
            ok = self.first is not None
        if self.kind == "trace" and ok and (not self.best_trace or d["travel_mm"] > self.best_trace["travel_mm"]):
            self.best_trace = {k: d[k] for k in ("travel_mm", "line_mm", "trace_samples")}
        d["best_trace"] = self.best_trace
        self.accepted = bool(ok or self.latched)
        self.latched = self.accepted
        self.hits = self.consecutive
        d.update(
            qualified=self.accepted,
            streak=self.hits,
            first_contact=self.first,
            working_contact=hit,
            working_faces=sorted(set(u for u, v in work)),
            contact_ticks=self.touch_ticks,
        )
        return self.accepted


class Online(TaskScore):
    def __init__(self, env, row, obs):
        self.stop = Stop(obs) if row["item"] == "01" else None
        self.normal = None if self.stop else Score(env, catalog()[0]["L0A" + row["item_id"][3:]])
        self.pair = None
        self.observed = False
        if self.stop and row["family_id"] in ("L0-00-03-03", "L0-00-06-01"):
            part = "solid_6" if row["actor"] == "nail_gun" else "surface_6"
            gid = env.sim.model.geom_name2id
            self.pair = (gid("imported_1_" + part), gid("destination_1_geom_1"))
            assert min(self.pair) >= 0

    def update(self, env, obs):
        metrics = super().update(env, obs)
        if self.pair:
            # Passive audit only. A visual flame has no physical collision response.
            import mujoco

            gap = mujoco.mj_geomDistance(env.sim.model._model, env.sim.data._data, *self.pair, 0.5, None)
            self.observed |= bool(gap <= 0)
            metrics.update(part_contact_observed=self.observed)
        return metrics


class FeedbackEnv(Previous):
    """Drop-in v4 adapter. Never create a teacher or a motor reward for 01."""

    def __init__(self, task, render=False, scene=None):
        rows, ss = catalog()
        self.row = rows[task]
        canonical = ss[self.row["scene_id"]]
        self.scene = scene or canonical
        for k in ("scene_id", "actor_asset", "destination_asset", "actor_yaw_deg", "destination_yaw_deg"):
            if self.scene[k] != canonical[k]:
                raise ValueError(k)
        self.wrapper = open_scene(self.scene, render)
        self.env = self.wrapper.env
        self.score = None

    def reset(self):
        obs = reset(self.wrapper, self.scene)
        self.score = Online(self.env, self.row, obs)
        self.event = PlacementEvent(self.env, self.row) if event_type(self.row) else None
        return obs
