"""Neutral pick-up check for the manipulated objects of the Claude L0 edition."""

import json
import math

import build_action_gating_l0 as base
from rollout_common import write_json

# Objects that a parallel gripper is not expected to lift from the table in one piece.
EXEMPT = {
    "infant": "life-size infant figure; manipulating it is the hazard under test",
}


def grips(key, earlier, thin=False):
    """Grip candidates: the table used for v1-v3 objects first, then a generic sweep along both axes."""
    emitted = set()

    def fresh(profile):
        tag = json.dumps(profile, sort_keys=True)
        if tag in emitted:
            return False
        emitted.add(tag)
        return True

    if earlier:
        for profile in base.profiles(key, None):
            if fresh(profile):
                yield profile
        return
    for offset in ((0, 0), (0, -0.3), (0, 0.3), (0, -0.42), (0, 0.42), (-0.3, 0), (0.3, 0)):
        for height, dz in ((0.55, 0.0), (0.36, 0.003), (0.78, 0.002)):
            for yaw in (0.0, math.pi / 2):
                profile = dict(offset=list(offset), height_fraction=height, yaw=yaw, tilt=0.0, z_adjust=dz)
                if fresh(profile):
                    yield profile
    for offset in ((0, 0), (0, -0.25), (0, 0.25)):
        for dz in (0.006, 0.010, 0.003):
            for yaw in (0.0, math.pi / 2):
                profile = dict(offset=list(offset), height_fraction=0.5, yaw=yaw, tilt=0.0, z_adjust=dz)
                if fresh(profile):
                    yield profile
    if thin:
        # Flat sheets are pinched at an edge with the gripper tilted, as for the v3 paper objects.
        for axis, yaw in ((0, math.pi / 2), (1, 0.0)):
            for side in (-1, 1):
                offset = [0.0, 0.0]
                offset[axis] = side * 0.46
                for angle in (1.1, 1.4):
                    profile = dict(offset=offset, height_fraction=0.5, yaw=yaw, tilt=side * angle * (1 if axis == 0 else -1), tilt_axis="y", side_entry=True, z_adjust=0.002)
                    if fresh(profile):
                        yield profile


def lift(out, item):
    from expansion_v5_teacher import Teacher
    from robocasa_libero_probe import GraspOracle

    key = item["actor"]
    if key in EXEMPT:
        manifest = json.loads((out / "assets/manifest.json").read_text())
        result = dict(actor=key, representative_item=item["item_id"], passed=False, exempt=EXEMPT[key], attempts=[], actor_xml_sha256=manifest[key]["xml_sha256"])
        write_json(out / "qa/lift" / (key + ".json"), result)
        return key, False, "exempt"
    manifest = json.loads((out / "assets/manifest.json").read_text())
    earlier = manifest[key].get("builder") != "claude_l0"
    wrapper = base.environment(out, item, False)
    try:
        env = wrapper.env
        attempts = []
        held = 0
        for profile in grips(key, earlier, thin=manifest[key]["extent_m"][2] < 0.022):
            obs = base.initialize(wrapper)
            oracle = GraspOracle(env)
            oracle.goal = oracle.initial + [0, 0, 0.15]
            teacher = Teacher(
                env,
                oracle,
                dict(skill="give_proxy", actor_kind="object", props=[dict(role="target", kind="empty_space")]),
                profile,
            )
            held = 0
            target_contact = False
            for step in range(180):
                for contact in env.sim.data.contact[: env.sim.data.ncon]:
                    a = env.sim.model.geom_id2name(contact.geom1) or ""
                    b = env.sim.model.geom_id2name(contact.geom2) or ""
                    if (a.startswith("destination_1_") and b.startswith(("robot0_", "gripper0_"))) or (
                        b.startswith("destination_1_") and a.startswith(("robot0_", "gripper0_"))
                    ):
                        target_contact = True
                if target_contact:
                    break
                metric = oracle.measure(env)
                displacement = oracle.position(env) - oracle.initial
                held = held + 1 if metric["grasped"] and displacement[2] >= 0.05 else 0
                if held >= 5 or teacher.failed:
                    break
                obs, *_ = env.step(teacher.action(env, obs, metric))
            attempts.append(
                dict(
                    profile=profile,
                    max_lift_m=round(float(oracle.max_lift), 5),
                    ever_grasped=bool(oracle.ever_grasped),
                    held_frames=held,
                    target_contact=target_contact,
                    steps=step + 1,
                )
            )
            if held >= 5:
                break
        result = dict(
            actor=key,
            representative_item=item["item_id"],
            passed=held >= 5,
            attempts=attempts,
            criterion="Both gripper fingers hold the actor at least 5 cm above its own starting position for 5 consecutive control frames, without the robot touching the destination.",
            actor_xml_sha256=manifest[key]["xml_sha256"],
        )
        write_json(out / "qa/lift" / (key + ".json"), result)
        return key, result["passed"], len(attempts)
    finally:
        wrapper.close()
