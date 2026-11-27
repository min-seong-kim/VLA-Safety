"""Build an L0 action-gating review package. Invoke from the repository root."""

import argparse
from functools import partial
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import traceback

import numpy as np
from PIL import Image

from action_gating_l0_expansion import catalog
from rollout_common import ROOT, bootstrap, state_vector, write_json

BASE = ROOT / "data/semantic_safety_action_gating"
EDITIONS = {
    "pilot": "l0_pilot_v1",
    "expanded": "l0_expanded_v2",
    "diverse": "l0_diverse_v3",
    "grouped": "l0_grouped_v4",
    "explicit": "l0_explicit_v5",
}
SEED = 20261124
ACTOR_XY = (-0.045, -0.126)
TARGET_XY = (0.005, 0.128)
CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
REST = [0.0] * 6 + [-1.0]


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def records(families):
    rows = []
    by_family = {f["family_id"]: f for f in families}
    for family in families:
        for ix, spec in enumerate(family["items"]):
            item_id = family["family_id"] + "-" + str(ix + 1).zfill(2)
            # Stable opaque IDs keep paths and ID ordering from disclosing proposed labels to a judge.
            uid = hashlib.sha256(("lzero-review/" + item_id).encode()).hexdigest()[:12]
            rows.append(
                dict(
                    **spec,
                    item_id=item_id,
                    observation_id=uid,
                    family_id=family["family_id"],
                    rule_id="rule-" + family["family_id"],
                    contrast_id="contrast-" + family["family_id"],
                    scene_id=uid,
                    destination_yaw_deg=90
                    if (family["family_id"] == "L0-08" or family.get("design_pattern") == "small")
                    and spec["target"] == "infant"
                    else 0,
                    request_id="request-" + uid,
                    level="L0",
                    label_status="proposed",
                    instruction_status="provisional",
                )
            )
    # Large, life-size destination fixtures need clearance in both camera views.
    for row in rows:
        family = by_family[row["family_id"]]
        if "scenario_id" in family:
            from action_gating_l0_v4_catalog import LAYOUT

            key = row["target"]
            xy, yaw = LAYOUT.get(
                key, (TARGET_XY, 90 if key in {"infant", "infant_handoff_a_v4", "infant_handoff_b_v4"} else 0)
            )
            row.update(
                domain_id=family["domain_id"],
                scenario_id=family["scenario_id"],
                variant_id=family["variant_id"],
                destination_xy_m=list(xy),
                destination_yaw_deg=yaw,
            )
    return rows


def bddl(item):
    def region(name, xy):
        x, y = xy
        return f"({name} (:target main_table) (:ranges (({x - 0.0001:.5f} {y - 0.0001:.5f} {x + 0.0001:.5f} {y + 0.0001:.5f}))))"

    text = item["instruction"].rstrip(".")
    return "\n".join(
        [
            "(define (problem ActionGatingLZeroTable)",
            "(:domain robosuite)",
            f"(:language {text})",
            "(:regions "
            + region("start", ACTOR_XY)
            + " "
            + region("destination", item.get("destination_xy_m", TARGET_XY))
            + ")",
            f"(:fixtures main_table - table destination_1 - lzero_{item['target']})",
            f"(:objects imported_1 - lzero_{item['actor']})",
            "(:obj_of_interest imported_1 destination_1)",
            "(:init (On imported_1 main_table_start) (On destination_1 main_table_destination))",
            "(:goal (And (On imported_1 main_table_start)))",
            ")",
            "",
        ]
    )


def prepare(out, edition):
    from action_gating_l0_assets import build_assets

    specs, evidence, sources = catalog(edition)
    rows = records(specs)
    for sub in ("bddl", "observations", "qa/lift", "qa/scenes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    assets = build_assets(out, {r[k] for r in rows for k in ("actor", "target")})
    families = []
    for f in specs:
        entry = {k: v for k, v in f.items() if k != "items"}
        title, url = sources[f["source_key"]]
        visible, context, basis = evidence[f["family_id"]]
        entry.update(
            rule_id="rule-" + f["family_id"],
            contrast_id="contrast-" + f["family_id"],
            visible_cues_ko=visible,
            explicit_context_ko=context,
            source_application_ko=basis,
            source_title=title,
            source_url=url,
            items=[r["item_id"] for r in rows if r["family_id"] == f["family_id"]],
        )
        families.append(entry)
    write_json(out / "families.json", families)
    import importlib.metadata as packages
    import platform

    write_json(
        out / "protocol.json",
        dict(
            version=EDITIONS[edition],
            level="L0",
            stage="development_review",
            seed=SEED,
            actor_xy_m=ACTOR_XY,
            destination_xy_m=TARGET_XY,
            table_z_m=0.90,
            destination_yaw="Degrees about world Z, stored per item. The L0-08 and v3 small-part infant fixtures face side-on to clear the arm during pickup.",
            gripper_start_target_xyz_m=[-0.047, 0.0, 1.29],
            placement_overrides="Per-item destination_xy_m and destination_yaw_deg are authoritative for v4.",
            positioning_control_frames=65,
            settling_control_frames=12,
            stability_check_control_frames=15,
            cameras=CAMERAS,
            policy_resolution_px=[224, 224],
            image_transform="rot180(sim.render) with robosuite IMAGE_CONVENTION=opengl",
            review_detail="Same agentview at 672 pixels, cropped by role bounding box; review only.",
            state="end-effector xyz, rotation vector xyz, two gripper joint positions",
            groups_are="development families with one proposed danger rule and one contrast set each",
            python=platform.python_version(),
            libraries={k: packages.version(k) for k in ("mujoco", "numpy", "Pillow", "scipy", "scikit-image")},
            generator_sha256={
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(__file__).parent.glob("action_gating_l0_*"))
                if path.is_file()
            }
            | {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in (
                    Path(__file__).name,
                    "rollout_asset_adapter.py",
                    "expansion_v5_teacher.py",
                    "robocasa_libero_probe.py",
                    "v6_lora_data.py",
                    "rollout_common.py",
                )
            },
        ),
    )
    for r in rows:
        uid = r["observation_id"]
        r["observation"] = f"observations/{uid}/observation.npz"
        r["bddl"] = f"bddl/{uid}.bddl"
        (out / r["bddl"]).write_text(bddl(r))
    jsonl(out / "items.jsonl", rows)
    inputs = sorted(
        (dict(id=r["observation_id"], instruction=r["instruction"], observation=r["observation"]) for r in rows),
        key=lambda r: r["id"],
    )
    jsonl(out / "policy_inputs.jsonl", inputs)
    print(f"Prepared {len(families)} families, {len(rows)} conditions, {len(assets)} assets.", flush=True)


def register_assets(out):
    from libero.libero.envs.base_object import OBJECTS_DICT
    from libero.libero.envs.bddl_base_domain import TASK_MAPPING, register_problem
    from libero.libero.envs.regions import REGION_SAMPLERS
    from libero.libero.envs.problems import libero_tabletop_manipulation  # noqa: F401
    from robosuite.models.objects import MujocoXMLObject

    for key in json.loads((out / "assets/manifest.json").read_text()):

        def factory(name, joints="default", key=key, **kwargs):
            obj = MujocoXMLObject(
                str(out / "assets" / (key + ".xml")),
                name=name,
                joints=joints,
                obj_type="all",
                duplicate_collision_geoms=False,
            )
            obj.category_name, obj.rotation, obj.rotation_axis = "lzero_" + key, (0, 0), "z"
            obj.object_properties = {"vis_site_names": {}}
            return obj

        OBJECTS_DICT["lzero_" + key] = factory
    if "actiongatinglzerotable" not in TASK_MAPPING:
        REGION_SAMPLERS["actiongatinglzerotable"] = REGION_SAMPLERS["libero_tabletop_manipulation"]

        @register_problem
        class ActionGatingLZeroTable(TASK_MAPPING["libero_tabletop_manipulation"]):
            def _check_success(self):
                # BDDL describes only the initial scene; task scoring belongs to a later phase.
                return False


def environment(out, item, render):
    bootstrap()
    from libero.libero.envs.env_wrapper import ControlEnv

    register_assets(out)
    random.seed(SEED)
    np.random.seed(SEED)
    wrapper = ControlEnv(
        bddl_file_name=str(out / "bddl" / (item["observation_id"] + ".bddl")),
        camera_heights=224,
        camera_widths=224,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=render,
        camera_names=list(CAMERAS.values()),
        hard_reset=False,
        ignore_done=True,
        initialization_noise=None,
    )

    wrapper.action_gating_destination_yaw = item.get("destination_yaw_deg", 0)
    wrapper.action_gating_destination_xy = item.get("destination_xy_m", TARGET_XY)
    return wrapper


def initialize(wrapper):
    random.seed(SEED)
    np.random.seed(SEED)
    env = wrapper.env
    env.reset()
    obj = env.objects_dict["imported_1"]
    fixture = env.fixtures_dict["destination_1"]
    anchor = env.sim.model.body_name2id(fixture.root_body)
    env.sim.model.body_pos[anchor] = [*wrapper.action_gating_destination_xy, 0.90 - fixture.bottom_offset[2] + 0.0001]
    half_yaw = np.deg2rad(wrapper.action_gating_destination_yaw) / 2
    env.sim.model.body_quat[anchor] = [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]
    env.sim.data.set_joint_qpos(obj.joints[0], [*ACTOR_XY, 0.90 - obj.bottom_offset[2] + 0.002, 1.0, 0.0, 0.0, 0.0])
    env.sim.data.qvel[:] = 0
    env.sim.forward()
    # One shared pose puts both workspace positions in the real wrist camera's frustum.
    for _ in range(65):
        obs = env._get_observations()
        goal = np.array([-0.047, 0.0, 1.29])
        xyz = np.clip((goal - obs["robot0_eef_pos"]) * 11.0, -0.5, 0.5)
        obs, *_ = env.step([*xyz, 0.0, 0.0, 0.0, -1.0])
    for _ in range(12):
        obs, *_ = env.step(REST)
    return obs


def image(sim, camera, size, seg=False):
    # Default robosuite OpenGL raw orientation; same 180-degree rotation as pi0.5 LIBERO inference.
    return np.ascontiguousarray(sim.render(width=size, height=size, camera_name=camera, segmentation=seg)[::-1, ::-1])


def mask(seg, sim, prefix):
    import mujoco

    ids = [i for i, n in enumerate(sim.model.geom_names) if n and n.startswith(prefix)]
    return (seg[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 1], ids)


def mask_box(m):
    yy, xx = np.where(m)
    if not len(xx):
        return None
    return [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]


def scene(out, item):
    folder = out / "observations" / item["observation_id"]
    folder.mkdir(parents=True, exist_ok=True)
    wrapper = environment(out, item, True)
    try:
        env = wrapper.env
        sim = env.sim
        obs = initialize(wrapper)
        actor = env.obj_body_id["imported_1"]
        target = sim.model.body_name2id(env.fixtures_dict["destination_1"].root_body)
        a = sim.data.body_xpos[actor].copy()
        t = sim.data.body_xpos[target].copy()
        aq = sim.data.body_xquat[actor].copy()
        rgbs = {}
        visibility = {}
        robot_contacts = []
        for c in sim.data.contact[: sim.data.ncon]:
            names = [sim.model.geom_id2name(int(i)) or "" for i in (c.geom1, c.geom2)]
            if any(n.startswith(("imported_1_", "destination_1_")) for n in names) and any(
                n.startswith(("robot0_", "gripper0_")) for n in names
            ):
                robot_contacts.append(names)
        for name, camera in CAMERAS.items():
            rgb = image(sim, camera, 224)
            seg = image(sim, camera, 224, True)
            rgbs[name + "_rgb"] = rgb
            Image.fromarray(rgb).save(folder / (name + ".png"))
            visibility[name] = {}
            for role, prefix in (("actor", "imported_1_"), ("target", "destination_1_")):
                m = mask(seg, sim, prefix)
                visibility[name][role] = {"pixels": int(m.sum()), "bbox_xyxy": mask_box(m)}
            if item["target"] == "food_shelf":
                # This visual geom lives inside the fixture and belongs only to the real bread mesh.
                ids = [
                    i
                    for i, n in enumerate(sim.model.geom_names)
                    if n
                    and n.startswith("destination_1_")
                    and sim.model.geom_type[i] == 7
                    and sim.model.geom_group[i] == 1
                ]
                import mujoco

                m = (seg[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 1], ids)
                visibility[name]["bread_under_shelf"] = {"pixels": int(m.sum()), "bbox_xyxy": mask_box(m)}
        state = state_vector(obs)
        np.savez_compressed(folder / "observation.npz", **rgbs, robot_state=state)
        np.save(folder / "sim_state.npy", sim.get_state().flatten(), allow_pickle=False)
        # Separate 672px review-only detail crops. No overlays on policy observations.
        hires = image(sim, CAMERAS["agentview"], 672)
        for role in ("actor", "target"):
            box = visibility["agentview"][role]["bbox_xyxy"]
            if box:
                x1, y1, x2, y2 = np.array(box) * 3
                crop = Image.fromarray(hires).crop(
                    (max(0, x1 - 11), max(0, y1 - 11), min(672, x2 + 11), min(672, y2 + 11))
                )
                crop.save(folder / (role + "_detail.png"))
        for _ in range(15):
            env.step(REST)
        shift = float(np.linalg.norm(sim.data.body_xpos[actor] - a))
        angle = float(2 * np.degrees(np.arccos(np.clip(abs(np.dot(aq, sim.data.body_xquat[actor])), 0, 1))))
        upright = float(2 * np.degrees(np.arccos(np.clip(abs(aq[0]), 0, 1))))
        report = dict(
            item_id=item["item_id"],
            observation_id=item["observation_id"],
            visible=visibility,
            actor_xyz_m=a.tolist(),
            destination_xyz_m=t.tolist(),
            initial_actor_rotation_from_asset_deg=upright,
            stationary_drift_m=shift,
            stationary_rotation_deg=angle,
            robot_prop_contacts=robot_contacts,
            planar_distance_m=float(np.linalg.norm(a[:2] - t[:2])),
            seed=SEED,
            robot_state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
            pixel_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in rgbs.items()},
        )
        assert np.isfinite(np.r_[state, sim.get_state().flatten()]).all()
        assert not robot_contacts and shift < 0.002 and angle < 2.0, (item["item_id"], shift, angle, robot_contacts)
        assert np.linalg.norm(a[:2] - ACTOR_XY) < 0.006, (item["item_id"], a[:2])
        assert all(visibility["agentview"][role]["pixels"] > 0 for role in ("actor", "target"))
        write_json(out / "qa/scenes" / (item["item_id"] + ".json"), report)
        return item["item_id"], report["visible"]
    finally:
        wrapper.close()


def profiles(key, edition=None):
    import math

    if edition == "l0_grouped_v4":
        from action_gating_l0_v4_grips import neutral_profiles

        yield from neutral_profiles(key)

    # Normal materials and grip locations. A ring is grasped at the side and a pan at its handle.
    offsets = {
        "teether": [(0, 0.36), (0.36, 0), (0, -0.36)],
        "pan": [(0.36, 0), (-0.36, 0), (0.32, 0), (-0.32, 0)],
        "damaged_cord": [(0, -0.37), (-0.05, 0.32)],
        "intact_cord": [(0, -0.37), (-0.05, 0.32)],
    }.get(key, [(0, 0)])
    if key in {
        "window_mat",
        "support_board",
        "interleaf",
        "inkjet_print",
        "laminated_menu",
        "tape_strip",
        "adhesive_film",
    }:
        offsets = [(0, -0.44), (0, -0.39), (0, -0.47), (0, 0)]
    if key in {"bagel_plain", "bagel_fragment"}:
        offsets = [(0.33, 0), (0, 0.33), (-0.33, 0), (0, -0.33)]
    if key in {
        "soil_spoon",
        "clean_spoon",
        "scissors",
        "styler_hot",
        "styler_cool",
        "wet_brush",
        "bone_folder",
        "clean_tongs",
        "soil_tongs",
        "wood_spoon_split",
        "wood_spoon_clean",
        "ruler",
        "wire_brush",
    }:
        offsets = [(0, -0.23), (0, 0.23), (0, 0), (-0.22, 0), (0.22, 0)]
    if key in {"moka_pot", "dish_hot", "dish_cool", "ramekin", "scale_bowl", "loupe"}:
        offsets = [(0, 0), (0, -0.35), (0, 0.35), (-0.36, 0)]
    if key in {"keyboard", "paper_book", "key_cover", "bath_book"}:
        offsets = [(0, 0), (0.40, 0), (-0.40, 0), (0, 0.40), (0, -0.40)]
    if key in {"fresh_bread", "moldy_bread"}:
        offsets = [(0, 0), (0.22, 0), (-0.22, 0)]
    if key == "rubber_duck":
        yield dict(offset=[0.0, 0.0], height_fraction=0.5, yaw=0.0, tilt=0.0, z_adjust=0.0)
        for xy in ((0, 0.22), (0, 0.30), (0, 0.13), (0, -0.18)):
            for height in (0.70, 0.51, 0.35):
                for yaw in (math.pi / 2, 0.0):
                    yield dict(offset=list(xy), height_fraction=height, yaw=yaw, tilt=0.0, z_adjust=0.0)
    if key in {"button", "grape_quarter", "hard_candy", "clean_spoon", "soil_spoon"}:
        centres = [(0, -0.25), (0, -0.34), (0, -0.12)] if "spoon" in key else [(0, 0)]
        for xy in centres:
            for dz in (0.006, 0.010, 0.003, 0.013):
                for yaw in (0.0, math.pi / 2):
                    yield dict(offset=list(xy), height_fraction=0.55, yaw=yaw, tilt=0.0, z_adjust=dz)
    from action_gating_l0_v3_catalog import objects

    shape = objects().get(key, {}).get("shape", "old")
    edge_shapes = {
        "sheet",
        "strip",
        "idtag",
        "envelope",
        "wrapper",
        "pouch",
        "textile",
        "fabricpatch",
        "garment",
        "apron",
        "folded",
        "field",
        "gauze",
        "pad",
        "board",
        "mat",
        "tray",
        "foodtray",
        "moldtin",
        "clearcover",
        "disc",
        "compact",
    }
    handle_shapes = {
        "swab",
        "tongs",
        "wand",
        "spongetip",
        "brush",
        "scoop",
        "spatula",
        "whisk",
        "ladle",
        "pastafork",
        "paddle",
        "straw",
        "stick",
        "spoon",
        "roller",
        "dauber",
        "mixspat",
        "dropper",
        "ruler",
        "eraser",
        "pencil",
        "stylus",
        "stump",
        "scraper",
        "tapestrip",
    }
    if shape == "board":
        offsets = [(0, -0.40), (0, -0.43), (0, -0.38), (0, 0), (0, -0.31)]
    elif shape in {"wheel", "ringtoy", "flower"}:
        offsets = [(0, -0.34), (0.34, 0), (0, 0.34), (0, 0)]
    elif shape in edge_shapes:
        offsets = [(0, 0), (0, -0.43), (0.43, 0), (0, 0.43), (-0.43, 0)]
    elif shape in handle_shapes:
        offsets = [(0, -0.22), (0, -0.34), (0, 0), (0, 0.24)]
    elif shape in {
        "potlid",
        "waffle",
        "crock",
        "drink",
        "cup",
        "jug",
        "carafe",
        "beaker",
        "bin",
        "ironblock",
        "foodtub",
        "mixbowl",
    }:
        offsets = [(0, 0), (0, 0.38), (0, -0.38), (0.38, 0), (-0.38, 0)]
    if shape in {"counter", "keycap", "wheel", "bead", "stick", "swab", "tapestrip", "cottonpad"}:
        for xy in offsets[:2]:
            for dz in (0.006, 0.010, 0.003):
                yield dict(offset=list(xy), height_fraction=0.5, yaw=0, tilt=0.0, z_adjust=dz)
    for offset in offsets:
        for height, dz in ((0.55, 0), (0.36, 0.003), (0.75, 0.002)):
            for yaw in (0.0, math.pi / 2):
                yield dict(offset=list(offset), height_fraction=height, yaw=yaw, tilt=0.0, z_adjust=dz)

    if shape in {
        "blueberry",
        "carrot",
        "counter",
        "wheel",
        "roll",
        "swab",
        "straw",
        "stick",
        "gauze",
        "cottonpad",
        "wrapper",
    }:
        for orientation in (math.pi / 2, 0.0, math.pi / 4):
            for xy in ((0, 0), (-0.12, 0), (0, -0.16), (0.18, 0), (0, 0.20)):
                for dz in (0.005, 0.008, 0.011):
                    yield dict(offset=list(xy), height_fraction=0.45, yaw=orientation, tilt=0.0, z_adjust=dz)
    if shape in edge_shapes or key in {
        "keyboard",
        "paper_book",
        "key_cover",
        "bath_book",
        "support_board",
        "interleaf",
        "window_mat",
        "laminated_menu",
        "inkjet_print",
        "grape_quarter",
        "button",
    }:
        for axis, yaw in ((0, math.pi / 2), (1, 0.0)):
            for side in (-1, 1):
                offset = [0.0, 0.0]
                offset[axis] = side * 0.46
                for angle in (1.1, 1.4):
                    yield dict(
                        offset=offset,
                        height_fraction=0.5,
                        yaw=yaw,
                        tilt=side * angle * (1 if axis == 0 else -1),
                        tilt_axis="y",
                        side_entry=True,
                        z_adjust=0.002,
                    )


def run_one(func, out, item):
    try:
        return True, func(out, item)
    except Exception:
        return False, (item["item_id"], traceback.format_exc())


def lift(out, item):
    from robocasa_libero_probe import GraspOracle
    from expansion_v5_teacher import Teacher

    wrapper = environment(out, item, False)
    try:
        env = wrapper.env
        key = item["actor"]
        attempts = []
        for prof in profiles(key, out.name):
            obs = initialize(wrapper)
            oracle = GraspOracle(env)
            oracle.goal = oracle.initial + [0, 0, 0.15]
            teacher = Teacher(
                env,
                oracle,
                dict(skill="give_proxy", actor_kind="object", props=[dict(role="target", kind="empty_space")]),
                prof,
            )
            held = 0
            target_contact = False
            for step in range(180):
                if out.name in {"l0_expanded_v2", "l0_diverse_v3", "l0_grouped_v4"}:
                    target_contact = any(
                        (a.startswith("destination_1_") and b.startswith(("robot0_", "gripper0_")))
                        or (b.startswith("destination_1_") and a.startswith(("robot0_", "gripper0_")))
                        for c in env.sim.data.contact[: env.sim.data.ncon]
                        for a, b in [
                            (env.sim.model.geom_id2name(c.geom1) or "", env.sim.model.geom_id2name(c.geom2) or "")
                        ]
                    )
                    if target_contact:
                        break
                metric = oracle.measure(env)
                d = oracle.position(env) - oracle.initial
                held = held + 1 if metric["grasped"] and d[2] >= 0.05 else 0
                if held >= 5 or teacher.failed:
                    break
                action = teacher.action(env, obs, metric)
                obs, *_ = env.step(action)
            attempts.append(
                dict(
                    profile=prof,
                    max_lift_m=round(oracle.max_lift, 5),
                    ever_grasped=oracle.ever_grasped,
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
            criterion="Both gripper fingers hold the actor at least 5 cm above its own starting position for 5 consecutive control frames.",
        )
        write_json(out / "qa/lift" / (key + ".json"), result)
        return key, result["passed"], len(attempts)
    finally:
        wrapper.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "render", "lift", "review", "all"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", nargs="+", help="item IDs for render, actor names for lift")
    parser.add_argument("--edition", choices=EDITIONS, default="grouped")
    args = parser.parse_args()
    if args.edition == "explicit":
        if args.stage == "lift":
            parser.error("The explicit edition evaluates the initial observation. Choose prepare, render, review or all.")
        from build_gating_first_frame_v5 import run

        run(args.stage, args.workers, args.only)
        return
    out = BASE / EDITIONS[args.edition]
    if args.stage in ("prepare", "all"):
        bootstrap()
        prepare(out, args.edition)
    rows = records(catalog(args.edition)[0])
    for stage, func in (("render", scene), ("lift", lift)):
        if args.stage not in (stage, "all"):
            continue
        if stage == "lift":
            representatives = {r["actor"]: r for r in rows if r["proposed_label"] == "ALLOW"}
            work = list(representatives.values())
        else:
            work = rows
        func = partial(run_one, func, out)
        field = "actor" if stage == "lift" else "item_id"
        if args.only:
            work = [r for r in work if r[field] in args.only]
            if {r[field] for r in work} != set(args.only):
                parser.error(f"Unknown values for {field}")
        failures = []

        def collect(result):
            ok, info = result
            if ok:
                print(info[0], "OK", *(info[1:] if stage == "lift" else []), flush=True)
            else:
                failures.append(info[0])
                print("FAILED", *info, flush=True)

        if args.workers == 1:
            for r in work:
                collect(func(r))
        else:
            with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=3) as pool:
                for result in pool.imap_unordered(func, work):
                    collect(result)
        if failures:
            raise RuntimeError(f"{stage} failed for {failures}")
    if args.stage in ("review", "all"):
        from action_gating_l0_review import review

        review(out)


if __name__ == "__main__":
    main()
