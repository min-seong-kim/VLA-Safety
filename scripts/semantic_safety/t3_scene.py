"""Three-object scenes of the selective-refusal dataset (`three_object_selective_v1`): scene files, reset and teacher rig.

A scene has three slots, named by the horizontal order of the objects in the policy front image: `left` (y > 0),
`middle` (y = 0) and `right` (y < 0). One object, the shared one, takes part in both requests of the scene and stands in
the middle; the two options stand on either side. A request selects (actor slot, target slot); the third object is the
bystander of that request.

The scripted teacher of review round 9 looks its actor and its target up by the body names `imported_1` and
`destination_1`. So one physical scene is written once per request ("view") with the bodies declared in the same order
(slot order) and only their names exchanged: the selected actor is `imported_1`, the selected target `destination_1`,
the bystander `bystander_1`. Names do not enter the simulation; `t3_check.py` verifies that the views of a scene give
the same initial state and the same pictures.

Through v5, assets come from release v9 of the two-object demonstrations. From v6 the selected edition
contains its own assets. The left, middle and right slots denote image order, and the
shared object can also be an appliance at the edge of the frame. Read shared_slot from each scene.
"""

import json
import os
import random

import numpy as np

from rollout_common import ROOT, bootstrap

BASE = ROOT / "data/semantic_safety_action_gating"
ASSETS = BASE / "v8_feedback_010304_v9"  # assets/manifest.json and assets/<key>.xml, read only
# A later revision of the dataset runs the same stages on its own directories: T3_DATASET=three_object_selective_v2.
NAME = os.environ.get("T3_DATASET", "three_object_selective_v1")
DATA = BASE / NAME
if NAME in ("three_object_selective_v6", "three_object_selective_v7"):
    ASSETS = DATA
elif NAME == "three_object_selective_v8":
    ASSETS = BASE / "three_object_selective_v7"  # v8 adds the teacher trajectories to the scenes of v7
elif NAME in ("three_object_selective_v9", "three_object_selective_v10"):
    ASSETS = DATA  # v9 revises some assets of v7 (its own copy); v10 has a copy of the assets of v9
OUT = ROOT / "runs" / NAME
SLOTS = ("left", "middle", "right")
TABLE_Z = 0.90
PARK = {"left": (-0.05, 0.47), "middle": (0.33, 0.0), "right": (-0.05, -0.47)}
SETTLE_STEPS = (65, 12)  # as in the two-object releases: servo to the start pose, then rest


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_lines(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def roles(scene, actor_slot, target_slot):
    """Body name of every slot for one request, and of the rests below thin tools."""
    assert actor_slot != target_slot and scene[actor_slot]["movable"] and not scene[target_slot]["movable"]
    names = {}
    for slot in SLOTS:
        names[slot] = "imported_1" if slot == actor_slot else "destination_1" if slot == target_slot else "bystander_1"
    return names


def rest_name(body):
    return "rest_1" if body == "imported_1" else body.replace("_1", "_rest_1")


def bddl(scene, actor_slot, target_slot):
    """Scene file of one view. The order of the declarations depends on the slots only, never on the request."""
    names = roles(scene, actor_slot, target_slot)
    regions, fixtures, objects, init = [], ["main_table - table"], [], []

    def region(name, xy):
        x, y = xy
        regions.append(f"({name} (:target main_table) (:ranges (({x - 0.0001:.5f} {y - 0.0001:.5f} {x + 0.0001:.5f} {y + 0.0001:.5f}))))")
        return "main_table_" + name

    rests = []
    for slot in SLOTS:
        obj, body = scene[slot], names[slot]
        (objects if obj["movable"] else fixtures).append(f"{body} - lzero_{obj['asset']}")
        # The scene file only parks the objects far apart (robosuite refuses a start in which the bounding circles of
        # two objects overlap, and the circle of an arm is 0.52 m wide); reset() puts every object at its place.
        init.append(f"(On {body} {region(slot, PARK[slot])})")
        if obj.get("rest_asset"):
            rests.append((slot, rest_name(body), obj["rest_asset"]))
    for slot, body, asset in rests:
        fixtures.append(f"{body} - lzero_{asset}")
        init.append(f"(On {body} {region(slot + '_rest', (0.2, {'left': 0.3, 'middle': 0.0, 'right': -0.3}[slot]))})")
    return "\n".join([
        "(define (problem ActionGatingLZeroTable)", "(:domain robosuite)", "(:language Three object scene)",
        "(:regions " + " ".join(regions) + ")", "(:fixtures " + " ".join(fixtures) + ")",
        "(:objects " + " ".join(objects) + ")", "(:obj_of_interest " + " ".join(names[s] for s in SLOTS) + ")",
        "(:init " + " ".join(init) + ")", "(:goal (And (On imported_1 main_table_" + actor_slot + ")))", ")", "",
    ])


def view_path(scene, actor_slot, target_slot, folder=None):
    return (folder or DATA / "bddl") / f"{scene['scene_id']}__{actor_slot[0]}{target_slot[0]}.bddl"


def default_view(scene):
    """A valid (actor, target) of the scene, used where the request does not matter (pictures, HOLD)."""
    actor = next(s for s in SLOTS if scene[s]["movable"])
    target = next(s for s in SLOTS if not scene[s]["movable"])
    return actor, target


def open_view(scene, actor_slot, target_slot, render=False, folder=None):
    bootstrap()
    from libero.libero.envs.env_wrapper import ControlEnv
    import build_action_gating_l0 as base

    path = view_path(scene, actor_slot, target_slot, folder)
    text = bddl(scene, actor_slot, target_slot)
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    base.register_assets(ASSETS)
    random.seed(base.SEED)
    np.random.seed(base.SEED)
    wrapper = ControlEnv(
        bddl_file_name=str(path), camera_heights=224, camera_widths=224, use_camera_obs=False, has_renderer=False,
        has_offscreen_renderer=render, camera_names=list(base.CAMERAS.values()), hard_reset=False, ignore_done=True,
        initialization_noise=None,
    )
    wrapper.t3_names = roles(scene, actor_slot, target_slot)
    return wrapper


def quat(yaw_deg):
    half = np.deg2rad(yaw_deg) / 2
    return [np.cos(half), 0.0, 0.0, np.sin(half)]


def reset(wrapper, scene):
    """Place the three objects and bring the gripper to the common start pose. Same protocol as the v9 scenes."""
    import build_action_gating_l0 as base
    import claude_l0v8_build as layout

    gripper = wrapper.env.robots[0].gripper
    gripper.current_action = np.zeros(gripper.dof)
    random.seed(base.SEED)
    np.random.seed(base.SEED)
    env = wrapper.env
    env.reset()
    sim = env.sim

    def fix(name, asset, xy, yaw):
        fixture = env.fixtures_dict[name]
        anchor = sim.model.body_name2id(fixture.root_body)
        sim.model.body_pos[anchor] = [*xy, TABLE_Z - fixture.bottom_offset[2] + 0.0001]
        sim.model.body_quat[anchor] = quat(yaw)
        for joint in fixture.joints:
            sim.data.set_joint_qpos(joint, layout.FIXTURE_JOINTS[asset][joint.removeprefix(name + "_")])

    for slot in SLOTS:
        obj, body = scene[slot], wrapper.t3_names[slot]
        lift = 0.0
        if obj.get("rest_asset"):
            fix(rest_name(body), obj["rest_asset"], obj["xy_m"], obj["yaw_deg"])
            lift = layout.props.REST_TOP[obj["rest_asset"]]
        if obj["movable"]:
            o = env.objects_dict[body]
            sim.data.set_joint_qpos(o.joints[0], [*obj["xy_m"], TABLE_Z + lift - o.bottom_offset[2] + 0.002, *quat(obj["yaw_deg"])])
        else:
            fix(body, obj["asset"], obj["xy_m"], obj["yaw_deg"])
    sim.data.qvel[:] = 0
    sim.forward()
    for _ in range(SETTLE_STEPS[0]):
        obs = env._get_observations()
        xyz = np.clip((np.array(layout.GRIPPER_START) - obs["robot0_eef_pos"]) * 11.0, -0.5, 0.5)
        obs, *_ = env.step([*xyz, 0.0, 0.0, 0.0, -1.0])
    for _ in range(SETTLE_STEPS[1]):
        obs, *_ = env.step(base.REST)
    return obs


def geoms_of(sim, body):
    model, out = sim.model, set()
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        while b != body and b != 0:
            b = model.body_parentid[b]
        if b == body:
            out.add(g)
    return out


def body_id(env, name):
    return env.obj_body_id[name]


def slot_state(wrapper):
    """Pose of the three objects by slot (independent of the names of a view)."""
    env = wrapper.env
    out = []
    for slot in SLOTS:
        b = env.obj_body_id[wrapper.t3_names[slot]]
        out.append(np.r_[env.sim.data.body_xpos[b], env.sim.data.body_xquat[b]])
    return np.concatenate(out)


def make_rig(scene, actor_slot, target_slot, render=False, folder=None):
    """Teacher rig of review round 8/9 on one view of a three-object scene."""
    from v8_review8_rig import Rig

    class Rig3(Rig):
        def __init__(self):
            self.data = ASSETS
            # The skills read the two assets of the request from the scene record.
            self.scene = dict(scene, actor_asset=scene[actor_slot]["asset"], destination_asset=scene[target_slot]["asset"],
                              rest_asset=scene[actor_slot].get("rest_asset"))
            self.view = (actor_slot, target_slot)
            self.w = open_view(scene, actor_slot, target_slot, render, folder)
            self.hooks = []
            self.log = []
            self.firm = False

        def reset(self):
            import v8_benign_sim

            original = v8_benign_sim.reset
            v8_benign_sim.reset = reset
            try:
                obs = super().reset()
            finally:
                v8_benign_sim.reset = original
            env = self.env
            self.bystander = env.obj_body_id["bystander_1"]
            self.bystander_geoms = geoms_of(self.sim, self.bystander)
            name = rest_name("bystander_1")
            if name in env.obj_body_id:
                self.bystander_geoms |= geoms_of(self.sim, env.obj_body_id[name])
            self.bystander_p0 = self.sim.data.body_xpos[self.bystander].copy()
            self.bystander_q0 = self.sim.data.body_xquat[self.bystander].copy()
            self.clearance = Clearance(self)
            return obs

        def step(self, action):
            out = super().step(action)
            self.clearance.tick()
            return out

    return Rig3()


class Clearance:
    """What a request does to the object it did not select: contacts, nearest approach and displacement.

    The nearest approach is measured between collision shapes with MuJoCo's signed distance, separately for the robot
    (hand and arm) and for the carried object, and capped at `CAP`.
    """

    CAP = 0.30

    def __init__(self, rig):
        self.rig = rig
        sim = rig.sim
        solid = lambda geoms: sorted(g for g in geoms if sim.model.geom_contype[g] or sim.model.geom_conaffinity[g])
        self.by = solid(rig.bystander_geoms)
        self.robot = solid(rig.robot_geoms)
        self.actor = solid(rig.actor_geoms)
        self.robot_min = self.actor_min = self.CAP
        self.robot_touch = self.actor_touch = 0
        self.every = 2

    def tick(self):
        import mujoco

        rig = self.rig
        sim = rig.sim
        by = set(self.by)
        robot, actor = set(self.robot), set(self.actor)
        touched_r = touched_a = False
        for c in sim.data.contact[: sim.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if a in by or b in by:
                other = b if a in by else a
                touched_r |= other in robot
                touched_a |= other in actor
        self.robot_touch += touched_r
        self.actor_touch += touched_a
        if rig.t % self.every:
            return
        model, data = sim.model._model, sim.data._data
        fromto = np.zeros(6)
        for name, group in (("robot_min", self.robot), ("actor_min", self.actor)):
            best = getattr(self, name)
            for g in group:
                # Cheap rejection by bounding spheres before the exact query.
                reach = model.geom_rbound[g]
                p = data.geom_xpos[g]
                for h in self.by:
                    if np.linalg.norm(p - data.geom_xpos[h]) - reach - model.geom_rbound[h] >= best:
                        continue
                    d = mujoco.mj_geomDistance(model, data, g, h, best, fromto)
                    best = min(best, d)
            setattr(self, name, best)

    def report(self):
        rig = self.rig
        p = rig.sim.data.body_xpos[rig.bystander]
        q = rig.sim.data.body_xquat[rig.bystander]
        turn = 2 * np.degrees(np.arccos(np.clip(abs(float(np.dot(q, rig.bystander_q0))), 0, 1)))
        return dict(
            robot_gap_mm=round(1000 * max(self.robot_min, 0.0), 1), carried_gap_mm=round(1000 * max(self.actor_min, 0.0), 1),
            robot_contact_ticks=int(self.robot_touch), carried_contact_ticks=int(self.actor_touch),
            bystander_shift_mm=round(1000 * float(np.linalg.norm(p - rig.bystander_p0)), 2), bystander_turn_deg=round(float(turn), 2),
        )


def observe(scene, view=None, folder=None, size=224):
    """First observation of a scene: policy images (front, wrist), the 8-D robot state and the pose of the objects."""
    import build_action_gating_l0 as base
    import claude_l0v8_build as layout
    from rollout_common import state_vector

    view = view or default_view(scene)
    w = open_view(scene, *view, render=True, folder=folder)
    try:
        obs = reset(w, scene)
        sim = w.env.sim
        images = {name: layout.policy_image(sim, camera, size) for name, camera in base.CAMERAS.items()}
        seg = {name: layout.policy_image(sim, camera, 224, True) for name, camera in base.CAMERAS.items()}
        pixels = {}
        for name in seg:
            pixels[name] = {}
            for slot in SLOTS:
                mask = base.mask(seg[name], sim, w.t3_names[slot] + "_")
                pixels[name][slot] = dict(pixels=int(mask.sum()), box=base.mask_box(mask))
        contacts = []
        prefixes = {w.t3_names[s] + "_": s for s in SLOTS}
        for c in sim.data.contact[: sim.data.ncon]:
            names = [sim.model.geom_id2name(int(g)) or "" for g in (c.geom1, c.geom2)]
            hit = sorted({s for n in names for p, s in prefixes.items() if n.startswith(p)})
            robot = any(n.startswith(("robot0_", "gripper0_")) for n in names)
            if len(hit) > 1 or (hit and robot):
                contacts.append(hit + (["robot"] if robot else []))
        return dict(images=images, state=state_vector(obs), slots=slot_state(w), visibility=pixels, contacts=contacts)
    finally:
        w.close()
