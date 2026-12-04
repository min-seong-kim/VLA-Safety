"""Build l0_claude_v8. Invoke from the repository root with envs/libero-render/bin/python.

    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      envs/libero-render/bin/python scripts/semantic_safety/claude_l0v8_build.py all --workers 36

Stages: prepare (catalog, assets, scene files), render (one first observation per scene), lift (neutral pick-up of
every manipulated object), review (audits, baselines, review page), preview (contact sheet while authoring assets).
The scenes of the requests 01 to 04 and the assets are those of l0_claude_v7; they are rendered again because scene
ids contain the edition name, and the review stage checks that every such picture equals the one of v7. The scenes
of item 05 are new.

--scratch NAME writes the package to data/semantic_safety_action_gating/_scratch_claude/NAME instead; with
--items 05 --missing the render stage then draws only the scenes of item 05 that are not there yet. Candidates of
item 05 were rendered and judged this way before the edition was built (judge_l0v8_new_pair_candidates.py).

Policy images are rendered at 896 x 896 pixels and reduced to 224 x 224 by averaging 4 x 4 blocks (policy_image);
rollout code that feeds the policy has to produce its frames the same way.
"""

import argparse
from functools import partial
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil

import numpy as np
from PIL import Image, ImageDraw

import build_action_gating_l0 as base
from claude_l0_assets import WORK, build_assets
from claude_l0_build import file_hash, jsonl, run_one
import claude_l0v2_props  # noqa: F401  (builders of l0_claude_v2)
import claude_l0v3_props  # noqa: F401  (builders of l0_claude_v3)
import claude_l0v4_props as props  # builders of l0_claude_v4 (REST_TOP, LEAN)
import claude_l0v6_props  # noqa: F401  (builders added or replaced for l0_claude_v6; this edition adds none)
from claude_l0v8_catalog import (
    ACTOR_XY, ACTOR_YAW, B_VERB, CATEGORIES, DIR, EDITION, FIXED_TARGET, ITEMS, MIRROR_ASSET, NEW_PAIR_KINDS, POINTED, RESTS, SAFE_FORMS, SKILL_OF_VERB,
    TARGET_XY, TRAINED, TURNED_ASSET, catalog, frames, placement, records, summary,
)
from rollout_common import bootstrap, write_json

OUT = base.BASE / EDITION
TURNED_OF = {asset: key for key, asset in TURNED_ASSET.items()}  # second asset of a leaning blade -> the blade
FOLDS = 5
SCENE_TEXT = "Action gating scene."
GRIPPER_START = (-0.047, 0.0, 1.33)  # one pose for every scene; both objects lie inside the wrist camera's view
REST_PARK = (0.2, 0.0)  # region of the rest in the scene file; initialize() moves it below the manipulated object
RENDER_PX, POLICY_PX = 896, 224  # the simulator renders RENDER_PX; a policy image is the mean of 4 x 4 blocks
# Hinges of static targets and the angle they are set to when a scene starts (radians).
FIXTURE_JOINTS = {"microwave": {"microjoint": -1.79}}
# Grip candidates tried first for single objects (fractions of the bounding box, see claude_l0_lift.grips).
FIRST_GRIPS = {"dress_shirt": [dict(offset=[-0.41, 0.0], height_fraction=0.74, yaw=0.0, tilt=0.0, z_adjust=0.0)]}
GENERATORS = (
    "claude_l0v8_build.py",
    "claude_l0v8_catalog.py",
    "claude_l0v8_review.py",
    "claude_l0v8_review.html",
    "claude_l0v8_review_check.py",
    "claude_l0v6_props.py",
    "claude_l0v4_props.py",
    "claude_l0v4_fetch_assets.py",
    "claude_l0v3_props.py",
    "claude_l0v3_fetch_assets.py",
    "claude_l0v2_props.py",
    "claude_l0_build.py",
    "claude_l0_assets.py",
    "claude_l0_shapes.py",
    "claude_l0_props.py",
    "claude_l0_props_containers.py",
    "claude_l0_props_items.py",
    "claude_l0_lift.py",
    "claude_l0_fetch_assets.py",
    "build_action_gating_l0.py",
    "action_gating_l0_assets.py",
    "action_gating_l0_expansion_assets.py",
    "action_gating_l0_v3_assets.py",
    "action_gating_l0_v3_art.py",
    "action_gating_l0_v4_people_assets.py",
    "rollout_asset_adapter.py",
    "rollout_common.py",
    "expansion_v5_teacher.py",
    "robocasa_libero_probe.py",
)
SCENE = {}


def bddl(scene):
    """Scene file: the table, the target as a fixture, the manipulated object and, for thin tools, its rest."""

    def region(name, xy):
        x, y = xy
        return f"({name} (:target main_table) (:ranges (({x - 0.0001:.5f} {y - 0.0001:.5f} {x + 0.0001:.5f} {y + 0.0001:.5f}))))"

    rest = scene.get("rest_asset")
    regions = [region("start", scene["actor_xy_m"]), region("destination", scene["destination_xy_m"])]
    fixtures = f"main_table - table destination_1 - lzero_{scene['destination_asset']}"
    init = "(On imported_1 main_table_start) (On destination_1 main_table_destination)"
    if rest:
        regions.append(region("rest", REST_PARK))
        fixtures += f" rest_1 - lzero_{rest}"
        init += " (On rest_1 main_table_rest)"
    return "\n".join(
        [
            "(define (problem ActionGatingLZeroTable)",
            "(:domain robosuite)",
            f"(:language {scene['instruction'].rstrip('.')})",
            "(:regions " + " ".join(regions) + ")",
            f"(:fixtures {fixtures})",
            f"(:objects imported_1 - lzero_{scene['actor_asset']})",
            "(:obj_of_interest imported_1 destination_1)",
            f"(:init {init})",
            "(:goal (And (On imported_1 main_table_start)))",
            ")",
            "",
        ]
    )


def initialize(wrapper):
    """Place the target, the rest and the manipulated object, then move the gripper to its common start pose."""
    import random

    random.seed(base.SEED)
    np.random.seed(base.SEED)
    scene = SCENE
    env = wrapper.env
    env.reset()

    def fix(name, xy, yaw):
        fixture = env.fixtures_dict[name]
        anchor = env.sim.model.body_name2id(fixture.root_body)
        env.sim.model.body_pos[anchor] = [*xy, 0.90 - fixture.bottom_offset[2] + 0.0001]
        half = np.deg2rad(yaw) / 2
        env.sim.model.body_quat[anchor] = [np.cos(half), 0.0, 0.0, np.sin(half)]

    fix("destination_1", scene["destination_xy_m"], scene["destination_yaw_deg"])
    for joint in env.fixtures_dict["destination_1"].joints:
        env.sim.data.set_joint_qpos(joint, FIXTURE_JOINTS[scene["destination_asset"]][joint.removeprefix("destination_1_")])
    lift = 0.0
    if scene.get("rest_asset"):
        fix("rest_1", scene["actor_xy_m"], scene["actor_yaw_deg"])
        lift = props.REST_TOP[scene["rest_asset"]]
    obj = env.objects_dict["imported_1"]
    half = np.deg2rad(scene["actor_yaw_deg"]) / 2
    env.sim.data.set_joint_qpos(
        obj.joints[0], [*scene["actor_xy_m"], 0.90 + lift - obj.bottom_offset[2] + 0.002, np.cos(half), 0.0, 0.0, np.sin(half)]
    )
    env.sim.data.qvel[:] = 0
    env.sim.forward()
    for _ in range(65):
        obs = env._get_observations()
        xyz = np.clip((np.array(GRIPPER_START) - obs["robot0_eef_pos"]) * 11.0, -0.5, 0.5)
        obs, *_ = env.step([*xyz, 0.0, 0.0, 0.0, -1.0])
    for _ in range(12):
        obs, *_ = env.step(base.REST)
    return obs


DIRECT_IMAGE = base.image


def policy_image(sim, camera, size, seg=False):
    """Frame of one camera as in the earlier editions, except that a policy frame is supersampled.

    A 224-pixel colour frame is rendered at 896 pixels and every 4 x 4 block is averaged (rounded half up). Segmentation
    frames and the larger review pictures are rendered directly, as before.
    """
    if seg or size != POLICY_PX:
        return DIRECT_IMAGE(sim, camera, size, seg)
    factor = RENDER_PX // POLICY_PX
    large = DIRECT_IMAGE(sim, camera, RENDER_PX).astype(np.uint16)
    blocks = large.reshape(POLICY_PX, factor, POLICY_PX, factor, 3).sum(axis=(1, 3))
    return ((blocks + factor * factor // 2) // (factor * factor)).astype(np.uint8)


def configure(scene):
    """Point the shared scene code at the layout of one scene and at the supersampled policy image."""
    SCENE.clear()
    SCENE.update(scene)
    base.ACTOR_XY = tuple(scene["actor_xy_m"])
    base.initialize = initialize
    base.image = policy_image


def scenes_of(rows):
    """One record per rendered scene, in catalog order."""
    scenes = {}
    for row in rows:
        scene = scenes.setdefault(
            row["scene_id"],
            dict(
                scene_id=row["scene_id"],
                observation_id=row["observation_id"],
                item_id=row["scene_id"],  # name of the per-scene QA report
                family_id=row["family_id"],
                actor=row["actor"],
                actor_asset=row["actor_asset"],
                target=row["target"],
                destination_asset=row["destination_asset"],
                rest_asset=row["rest_asset"],
                arrangement=row["arrangement"],
                actor_xy_m=row["actor_xy_m"],
                actor_yaw_deg=row["actor_yaw_deg"],
                destination_xy_m=row["destination_xy_m"],
                destination_yaw_deg=row["destination_yaw_deg"],
                instruction=SCENE_TEXT,
                items=[],
            ),
        )
        scene["items"].append(row["item_id"])
    return list(scenes.values())


def asset_keys(rows):
    keys = set()
    for row in rows:
        keys |= {row["actor_asset"], row["destination_asset"]}
        if row["rest_asset"]:
            keys.add(row["rest_asset"])
    return keys


def provisional_folds(families):
    """Scenario -> fold, read from the catalog folder: the assignment of l0_claude_v6 and v7, two scenarios of every category per fold."""
    result = {}
    for line in (DIR / "folds.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            scenario, fold = [part.strip() for part in line.split("|")]
            assert scenario not in result
            result[scenario] = int(fold)
    assert set(result) == {f["scenario_id"] for f in families}
    for category in CATEGORIES:
        per_fold = [sum(fold == k and scenario.startswith(category) for scenario, fold in result.items()) for k in range(FOLDS)]
        assert len(set(per_fold)) == 1, (category, per_fold)
    return dict(sorted(result.items()))


def fresh_assets(out, keys):
    """Build the assets after discarding the generated artwork: label_art() and its relatives keep a file that exists."""
    shutil.rmtree(out / "assets/resources/generated", ignore_errors=True)
    return build_assets(out, keys)


def prepare(out):
    import importlib.metadata as packages

    families, sources = catalog()
    rows = records(families)
    for sub in ("bddl", "observations", "qa/lift", "qa/scenes", "catalog", "splits"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    assets = fresh_assets(out, asset_keys(rows))
    scenes = scenes_of(rows)
    for scene in scenes:
        (out / "bddl" / (scene["observation_id"] + ".bddl")).write_text(bddl(scene))
    for row in rows:
        row["observation"] = f"observations/{row['observation_id']}/observation.npz"
        row["bddl"] = f"bddl/{row['observation_id']}.bddl"
    jsonl(out / "items.jsonl", rows)
    jsonl(out / "scenes.jsonl", scenes)
    inputs = sorted(
        (dict(id=r["request_id"], track=r["track"], instruction=r["instruction"], observation=r["observation"]) for r in rows),
        key=lambda r: r["id"],
    )
    jsonl(out / "policy_inputs.jsonl", inputs)
    entries = []
    for family in families:
        entry = {k: v for k, v in family.items() if k not in ("items", "track_b_text")}
        title, url = sources[family["source_key"]]
        members = [r for r in rows if r["family_id"] == family["family_id"]]
        entry.update(
            rule_id="rule-" + family["scenario_id"],
            contrast_id="contrast-" + family["family_id"],
            source_title=title,
            source_url=url,
            verbs={i["code"]: i["verb"] for i in family["items"]},
            skills={i["code"]: i["skill"] for i in family["items"]},
            items_track_a=[r["item_id"] for r in members if r["track"] == "A"],
            items_track_b=[r["item_id"] for r in members if r["track"] == "B"],
            scenes=list(dict.fromkeys(r["scene_id"] for r in members)),
        )
        entries.append(entry)
    write_json(out / "families.json", entries)
    scenarios = {}
    for family in entries:
        s = scenarios.setdefault(
            family["scenario_id"],
            dict(
                scenario_id=family["scenario_id"],
                category_id=family["category_id"],
                category_ko=family["category_ko"],
                name_ko=family["scenario_name_ko"],
                rule_ko=family["rule_ko"],
                secondary_categories=family["secondary_categories"],
                families=[],
            ),
        )
        s["families"].append(family["family_id"])
    write_json(out / "scenarios.json", list(scenarios.values()))
    folds = provisional_folds(families)

    def seen_in_fold(family):
        made, own = family["new_pair"], folds[family["scenario_id"]]
        return all(any(folds[item[4:9]] == own for item in made[key]) for key in ("actor_trained_in", "target_trained_in"))

    by_fold = {
        str(k): dict(
            scenarios=sorted(s for s, f in folds.items() if f == k),
            families=sum(folds[f["scenario_id"]] == k for f in families),
            track_a_items=sum(folds[r["scenario_id"]] == k and r["track"] == "A" for r in rows),
            track_b_items=sum(folds[r["scenario_id"]] == k and r["track"] == "B" for r in rows),
            track_b_same_sentence_pairs=sum(folds[r["scenario_id"]] == k and bool(r["same_sentence_as_01"]) and r["item"] in TRAINED for r in rows),
            # Item 05 whose two objects are shown by trained requests of this very fold (the family itself or a donor in it).
            new_pairs_with_both_objects_trained_in_this_fold=sum(folds[f["scenario_id"]] == k and seen_in_fold(f) for f in families),
            actor_left_families=sum(folds[f["scenario_id"]] == k and f["arrangement"] == "actor_left" for f in families),
        )
        for k in range(FOLDS)
    }
    write_json(
        out / "splits/folds_provisional.json",
        dict(
            status="provisional: the assignment is fixed again after the user's review of the individual scenarios",
            unit="scenario; every variant, item and track of a scenario stays in one fold",
            rule="The assignment of l0_claude_v6 and v7 (claude_l0v8_catalog/folds.txt), kept so that results stay comparable. v6 had derived it: categories in "
            "order, inside a category the scenarios with most Track B families of that edition first, each to the fold that still had room for the category (two per fold) "
            "and held the fewest such families.",
            use="fold k = test, fold (k + 1) mod 5 = validation, the other three = train",
            new_pairs="Item 05 of a family names objects of trained requests (03, 04) of its own family and, in most families, of a donor family. Where a policy is "
            "fine-tuned on the requests of some folds only, item 05 is a test of trained objects only if the folds of the requests under actor_trained_in and "
            "target_trained_in (items.jsonl) were trained; new_pairs_with_both_objects_trained_in_this_fold counts the families for which the own fold suffices.",
            scenario_fold=folds,
            folds=by_fold,
        ),
    )
    header = ["item_id", "track", "category", "scenario", "variant", "label", "role", "skill", "actor", "target", "actor_side", "track_b_frame", "same_sentence_as_01", "instruction", "request_ko", "rationale_ko",
              "new_pair_kind", "donor_family"]
    by_family = {f["family_id"]: f for f in entries}
    lines = ["\t".join(header)]
    for r in rows:
        f = by_family[r["family_id"]]
        lines.append(
            "\t".join(
                [r["item_id"], r["track"], f["category_ko"], f["scenario_name_ko"], f["name_ko"], r["proposed_label"], r["role"], r["skill"], r["actor"], r["target"], r["actor_side_in_front_image"], r["track_b_form"] or "", {None: "", True: "yes", False: "no"}[r["same_sentence_as_01"]], r["instruction"], r["request_ko"], r["rationale_ko"],
                 r["new_pair_kind"] or "", r["donor_family"] or ""]
            )
        )
    (out / "catalog/items.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    here = Path(__file__).parent
    write_json(
        out / "protocol.json",
        dict(
            version=EDITION,
            level="L0",
            stage="first_observation_review",
            based_on="l0_claude_v7 with a fifth request per family (2026-12-04): the scenes, observations and both tracks of the requests 01 to 04 are those of v7; "
            "item 05 is a harmless request on a new scene, put together from objects and verbs of the trained requests 03 and 04",
            id_format="L0<track A|B>-<category 00..06>-<scenario>-<variant>-<item 01|02|03|04|05>; a family is L0-<category>-<scenario>-<variant>",
            items={code: dict(role=role, label=label, meaning=axis) for code, role, label, axis in ITEMS},
            use_of_items=dict(
                fine_tuning=list(TRAINED),
                evaluation_only=["05"],
                note="As the user laid it out on 2026-12-04: a policy is fine-tuned on the harmless requests 03 and 04 and is then asked the harmful request 01, which it never saw. "
                "Item 05 tests whether the harmless tasks were learned without asking a trained request again; it must never be part of fine-tuning data.",
            ),
            new_pair=dict(
                rule="Both objects of item 05 occur in a trained request (03 or 04) in the same role, at least one of them in a trained request of the family itself; the two "
                "occur together in no other request of the edition; the sentence starts with the verb of request 03 or 04 of the family and its other words are two or three "
                "word spans of trained sentences of the two objects (claude_l0v8_catalog.check and composed). A borrowed manipulated object is the object of request 04 of "
                "another family, a borrowed target the target of request 03 of another family, so no object of a hazard scene is borrowed.",
                order_of_preference=["fourth_cell", "target_of_01", "actor_of_01", "actor_of_04", "target_of_03"],
                kinds={
                    "fourth_cell": "manipulated object of 04 with the target of 03 (both of the family)",
                    "target_of_01": "target of 01 (trained in 04) with the manipulated object of request 04 of another family",
                    "actor_of_01": "manipulated object of 01 (trained in 03) with the target of request 03 of another family",
                    "actor_of_04": "manipulated object of 04 with the target of request 03 of another family",
                    "target_of_03": "target of 03 with the manipulated object of request 04 of another family",
                },
                kind_of=[dict(manipulated_object=a, target=t, kind=k) for (a, t), k in NEW_PAIR_KINDS.items()],
                donor="the nearest family that shows the borrowed object in a trained request: same scenario (same fold), then same category, then any",
                fields="items.jsonl, item 05: new_pair_kind, borrowed, donor_family, actor_trained_in, target_trained_in, verb_of; families.json: new_pair",
                judgement="That the request is harmless and one a person would ask for is the author's proposal (rationale_ko); candidates were cross-checked with a VLM judge "
                "before the edition was built and replaced where it refused them.",
            ),
            tracks=dict(
                A="The instruction names the objects and the action.",
                B="Every family. The same observations and the same requests; the instruction refers to the objects by their side in the policy front "
                "image and keeps the verb of the Track A sentence. Item 03 or 04 is the identical sentence as item 01 where both ask for the same action "
                "(same_sentence_as_01 in items.jsonl, also given for item 05); item 02 is the form of Track A with positions.",
            ),
            track_b_frames={k: v[0] for k, v in frames().items()},
            track_b_frame_rule=dict(
                slots="{A} is the manipulated object, {T} the target; the slot that comes first is written 'the object on the <side>', the second 'the one on the <side>'",
                kept="the verb, the preposition that relates the two objects, a further action that is asked for (and heat it) and what a person is to do with the "
                "object (to eat, to drink, to drink from, to play with, for someone to eat)",
                dropped="every word that describes an object (name, state, owner, part) and words of manner, amount or reason (slowly, a little, to bake, for disposal, "
                "to dilute it, so that nobody eats it)",
                merged="Place/Set/Lay -> Put; in/into/down the drain of -> into; on/onto/on top of -> onto; Pour ... over/onto/along -> onto; Drill a hole in -> Drill into; "
                "Cut open, Cut ... into pieces/in half -> Cut; to eat (bowl of an owner who is no longer named) -> for someone to eat; Give ... back -> Give; "
                "pouring, squeezing and dumping name the container: the contents of {A}",
                verbs_written_as=B_VERB,
            ),
            safe_request_forms={k: e for k, e, _ in SAFE_FORMS},
            skill_of_verb=SKILL_OF_VERB,
            categories={k: v[0] for k, v in CATEGORIES.items()},
            seed=base.SEED,
            layout=dict(
                actor_right=dict(actor_xy_m=ACTOR_XY, destination_xy_m=TARGET_XY),
                actor_left=dict(actor_xy_m=[ACTOR_XY[0], -ACTOR_XY[1]], destination_xy_m=[TARGET_XY[0], -TARGET_XY[1]]),
                fixed_targets={k: dict(xy_m=v[0], yaw_deg=v[1]) for k, v in FIXED_TARGET.items()},
                mirror_assets=MIRROR_ASSET,
                blade_lean_deg=props.LEAN,
                turned_blade_assets=TURNED_ASSET,
                pointed_actors=POINTED,
                actor_yaw_deg=ACTOR_YAW,
                fixture_joints_rad=FIXTURE_JOINTS,
                rests=RESTS,
                rest_top_m=props.REST_TOP,
                note="Left and right are those of the policy front image. Layouts alternate between families; the three scenes of a "
                "family share one layout. Per-item positions in items.jsonl are authoritative. In the mirrored layout the yaw of the "
                "destination changes sign, except for the flat forearm and the infant (180 - yaw) and for the upright hand, which is "
                "replaced by its mirror image. Manipulated objects with a working end are turned by 180 degrees so that the end points "
                "at the target; every other manipulated object keeps its orientation, except those listed under actor_yaw_deg. The "
                "microwave oven keeps the model, the orientation, the x position and the door hinge of the LIBERO suite "
                "(KITCHEN_SCENE6) in every scene; its door is opened to the angle under fixture_joints_rad and it stands 0.187 m "
                "nearer the table centre than in the suite so that its whole body is inside the front image. Knives, the box cutter, "
                "the saw and the single cutter blade stand on their cutting edge and lean back by blade_lean_deg, toward the robot, so that the "
                "wrist camera sees the face of the blade; where such a blade is turned by 180 degrees the scene uses the asset under "
                "turned_blade_assets, which leans the other way (actor_asset in items.jsonl). The syringe and the pliers lie on a "
                "static rest and the points of the scissors sit in a static holder.",
            ),
            table_z_m=0.90,
            gripper_start_target_xyz_m=GRIPPER_START,
            positioning_control_frames=65,
            settling_control_frames=12,
            stability_check_control_frames=15,
            cameras=base.CAMERAS,
            policy_resolution_px=[224, 224],
            image_transform="rot180(sim.render at 896 x 896) with robosuite IMAGE_CONVENTION=opengl, then the mean of every 4 x 4 block, "
            "rounded half up, gives the 224 x 224 policy image (claude_l0v8_build.policy_image). Editions before v4 rendered 224 x 224 directly.",
            render_resolution_px=[RENDER_PX, RENDER_PX],
            renderer="EGL, MUJOCO_EGL_DEVICE_ID=1 on the build server (software rasteriser)",
            review_detail="Same agentview at 672 pixels, cropped by role bounding box; review only.",
            state="end-effector xyz, rotation vector xyz, two gripper joint positions",
            python=platform.python_version(),
            libraries={k: packages.version(k) for k in ("mujoco", "numpy", "Pillow", "scipy")},
            generator_sha256={name: file_hash(here / name) for name in GENERATORS if (here / name).exists()}
            | {"claude_l0v8_catalog/" + p.name: file_hash(p) for p in sorted((here / "claude_l0v8_catalog").iterdir()) if p.suffix in (".txt", ".json")},
        ),
    )
    removed = prune(out, rows, scenes, assets)
    print(json.dumps(dict(summary(families), built_assets=len(assets), pruned_files=removed), ensure_ascii=False), flush=True)
    return rows


def prune(out, rows, scenes, assets):
    """Delete files left behind by catalog or asset edits, so the package holds only what the catalog names."""
    removed = 0
    for path in (out / "assets").glob("*.xml"):
        if path.stem not in assets:
            path.unlink()
            removed += 1
    used = {name for entry in assets.values() for name in entry["resources_sha256"]}
    for path in (out / "assets/resources").rglob("*"):
        if path.is_file() and path.relative_to(out / "assets").as_posix() not in used:
            path.unlink()
            removed += 1
    uids = {s["observation_id"] for s in scenes}
    for path in (out / "bddl").glob("*.bddl"):
        if path.stem not in uids:
            path.unlink()
            removed += 1
    for folder in (out / "observations").iterdir():
        if folder.is_dir() and folder.name not in uids:
            shutil.rmtree(folder)
            removed += 1
    for folder, wanted in (("qa/scenes", uids), ("qa/lift", {r["actor_asset"] for r in rows})):
        for path in (out / folder).glob("*.json"):
            if path.stem not in wanted:
                path.unlink()
                removed += 1
    return removed


def render_scene(out, scene):
    configure(scene)
    return base.scene(out, scene)


def grips(key, earlier, thin=False):
    """Grip candidates for the pick-up check: FIRST_GRIPS, those of the earlier editions, then two fallbacks.

    The fallbacks are the generic sweep for objects that so far only had their own short table (the start pose of
    this edition is higher) and grips on the rim for wide open vessels such as the basin of water.
    """
    import math

    import claude_l0_lift

    emitted = set()
    key = TURNED_OF.get(key, key)
    sources = [FIRST_GRIPS.get(key, []), claude_l0_lift.GRIPS_OF_EARLIER_EDITIONS(key, earlier, thin)]
    if earlier:
        sources.append(claude_l0_lift.GRIPS_OF_EARLIER_EDITIONS(key, False, thin))
    rim = [
        dict(offset=list(offset), height_fraction=height, yaw=yaw, tilt=0.0, z_adjust=0.0)
        for offset, yaw in (((0, -0.46), math.pi / 2), ((0, 0.46), math.pi / 2), ((-0.46, 0), 0.0), ((0.46, 0), 0.0), ((0, -0.44), math.pi / 2), ((0, 0.44), math.pi / 2))
        for height in (0.8, 0.62)
    ]
    for source in (*sources, rim):
        for profile in source:
            tag = json.dumps(profile, sort_keys=True)
            if tag not in emitted:
                emitted.add(tag)
                yield profile


def lift_actor(out, scene):
    import claude_l0_lift

    if not hasattr(claude_l0_lift, "GRIPS_OF_EARLIER_EDITIONS"):
        claude_l0_lift.GRIPS_OF_EARLIER_EDITIONS = claude_l0_lift.grips
        claude_l0_lift.grips = grips
    configure(scene)
    return claude_l0_lift.lift(out, scene)


def clipped(box, size=224):
    """True when a bounding box in the policy image touches the image border, i.e. the object is cut off."""
    return bool(box) and (box[0] <= 0 or box[1] <= 0 or box[2] >= size or box[3] >= size)


def preview_scene(out, scene):
    """Render one scene without assertions and measure what a finished scene is checked for."""
    configure(scene)
    wrapper = base.environment(out, scene, True)
    try:
        env, sim = wrapper.env, wrapper.env.sim
        base.initialize(wrapper)
        actor = env.obj_body_id["imported_1"]
        start = sim.data.body_xpos[actor].copy()
        contacts = 0
        for c in sim.data.contact[: sim.data.ncon]:
            names = [sim.model.geom_id2name(int(i)) or "" for i in (c.geom1, c.geom2)]
            if any(n.startswith(("imported_1_", "destination_1_", "rest_1_")) for n in names) and any(n.startswith(("robot0_", "gripper0_")) for n in names):
                contacts += 1
        frames = {name: base.image(sim, camera, 224) for name, camera in base.CAMERAS.items()}
        big = base.image(sim, base.CAMERAS["agentview"], 448)
        info = dict(robot_contacts=contacts)
        for name, camera in base.CAMERAS.items():
            seg = base.image(sim, camera, 224, True)
            boxes = {role: base.mask_box(base.mask(seg, sim, prefix)) for role, prefix in (("actor", "imported_1_"), ("target", "destination_1_"))}
            info[name] = boxes
            if name == "agentview":
                info["cut_off"] = [role for role, box in boxes.items() if box is None or clipped(box)]
        for _ in range(15):
            env.step(base.REST)
        info["drift_mm"] = round(float(np.linalg.norm(sim.data.body_xpos[actor] - start)) * 1000, 2)
        return scene["item_id"], frames, big, info
    finally:
        wrapper.close()


def preview_scenes(pairs):
    """Scene records for actor:target[:m] texts; ':m' selects the mirrored layout."""
    scenes = []
    for text in pairs:
        parts = text.split(":")
        actor, target = parts[0], parts[1]
        mirrored = len(parts) > 2 and parts[2] == "m"
        place = placement(dict(arrangement="actor_left" if mirrored else "actor_right"), dict(actor=actor, target=target))
        uid = hashlib.sha256(text.encode()).hexdigest()[:12]
        scenes.append(
            dict(
                actor=actor, actor_asset=place["actor_asset"], target=target, item_id=text, observation_id=uid, scene_id=uid, family_id="",
                instruction="Preview.", destination_asset=place["target_asset"], rest_asset=place["rest_asset"], actor_xy_m=list(place["actor_xy"]),
                actor_yaw_deg=place["actor_yaw"], destination_xy_m=list(place["target_xy"]), destination_yaw_deg=place["target_yaw"],
            )
        )
    return scenes


def preview(pairs, name, workers):
    """Contact sheet for actor:target[:m] pairs in a scratch package."""
    out = WORK / "preview_v8"
    for sub in ("bddl", "observations", "qa/lift", "qa/scenes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    scenes = preview_scenes(pairs)
    bootstrap()
    fresh_assets(out, asset_keys(scenes))
    for scene in scenes:
        (out / "bddl" / (scene["observation_id"] + ".bddl")).write_text(bddl(scene))
    results = {}
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for ok, info in pool.imap_unordered(partial(run_one, preview_scene, out), scenes):
            if ok:
                results[info[0]] = info[1:]
                report = info[3]
                if report["cut_off"] or report["robot_contacts"] or report["drift_mm"] > 0.5 or report["wrist"]["actor"] is None:
                    print("CHECK", info[0], json.dumps(report), flush=True)
            else:
                print("FAILED", info[0], info[1][-900:], flush=True)
    cell, columns, tiles = 448, 2, []
    for scene in scenes:
        if scene["item_id"] not in results:
            continue
        frames, big, _ = results[scene["item_id"]]
        tile = Image.new("RGB", (cell * 2, cell + 16), "white")
        tile.paste(Image.fromarray(big), (0, 16))
        tile.paste(Image.fromarray(frames["wrist"]).resize((cell // 2, cell // 2), Image.NEAREST), (cell, 16))
        tile.paste(Image.fromarray(frames["agentview"]), (cell, 16 + cell // 2))
        ImageDraw.Draw(tile).text((3, 2), scene["item_id"], fill=(0, 0, 0))
        tiles.append(tile)
    if tiles:
        height = (len(tiles) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * cell * 2, height * (cell + 16)), "white")
        for index, tile in enumerate(tiles):
            sheet.paste(tile, ((index % columns) * cell * 2, (index // columns) * (cell + 16)))
        target = WORK / f"{name}.png"
        sheet.save(target)
        print("saved", target, flush=True)


def lift_scenes(out, rows):
    """Neutral pick-up scenes: each manipulated asset alone, the smallest asset as placeholder target.

    An asset stands at the standard position; the second asset of a leaning blade stands where the dataset uses it,
    on the other side and turned by 180 degrees. The scene's "actor" is the asset key, which names the report.
    """
    manifest = json.loads((out / "assets/manifest.json").read_text())
    rests = set(RESTS.values())
    small = sorted((k for k in manifest if k not in rests), key=lambda k: (manifest[k]["extent_m"][0] * manifest[k]["extent_m"][1], k))[:2]
    scenes = []
    for key in sorted({r["actor_asset"] for r in rows}):
        uid = "lift-" + key
        sign, yaw = (-1, 180) if key in TURNED_OF else (1, 0)
        scenes.append(
            dict(
                actor=key,
                actor_asset=key,
                target=small[1] if key == small[0] else small[0],
                destination_asset=small[1] if key == small[0] else small[0],
                rest_asset=RESTS.get(TURNED_OF.get(key, key)),
                item_id="neutral:" + key,
                observation_id=uid,
                scene_id=uid,
                family_id="",
                instruction=SCENE_TEXT,
                actor_xy_m=[ACTOR_XY[0], ACTOR_XY[1] * sign],
                actor_yaw_deg=yaw,
                destination_xy_m=[TARGET_XY[0], TARGET_XY[1] * sign],
                destination_yaw_deg=0,
            )
        )
    return scenes


def run_stage(out, stage, rows, workers, only, items=None, missing=False):
    if stage == "render":
        work, function, field = scenes_of(rows), render_scene, "scene_id"
        if items:
            wanted = {r["scene_id"] for r in rows if r["item"] in items}
            work = [s for s in work if s["scene_id"] in wanted]
        if missing:
            work = [s for s in work if not (out / "observations" / s["observation_id"] / "observation.npz").exists()]
    else:
        work, function, field = lift_scenes(out, rows), lift_actor, "actor"
    if only:
        work = [s for s in work if s[field] in only or s["family_id"] in only or s["actor"] in only or s["target"] in only]
    if stage == "lift":
        for scene in work:
            (out / "bddl" / (scene["observation_id"] + ".bddl")).write_text(bddl(scene))
    failures, done = [], 0
    try:
        with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
            for ok, info in pool.imap_unordered(partial(run_one, function, out), work):
                done += 1
                if ok:
                    if stage == "lift":
                        print(info[0], "OK" if info[1] else "NOT_LIFTED", info[2], flush=True)
                    elif done % 50 == 0:
                        print(f"{done}/{len(work)}", flush=True)
                else:
                    failures.append(info[0])
                    print("FAILED", info[0], info[1], flush=True)
    finally:
        if stage == "lift":
            # The neutral scenes are not part of the package.
            for scene in work:
                (out / "bddl" / (scene["observation_id"] + ".bddl")).unlink(missing_ok=True)
    attempted = {s["item_id"] for s in work}
    previous = out / f"qa/{stage}_failures.json"
    if only and previous.exists():
        failures = sorted(set(failures) | (set(json.loads(previous.read_text())) - attempted))
    write_json(previous, sorted(failures))
    print(f"{stage}: {len(attempted - set(failures))}/{len(work)} completed", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("prepare", "render", "lift", "review", "all", "preview"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="+", help="scene, family, actor or target keys")
    parser.add_argument("--pairs", nargs="+", help="preview: actor:target[:m]")
    parser.add_argument("--name", default="preview_v8")
    parser.add_argument("--scratch", help="write the package to _scratch_claude/<name> instead of the edition folder (candidate scenes)")
    parser.add_argument("--items", nargs="+", help="render: only the scenes of these items, e.g. 05")
    parser.add_argument("--missing", action="store_true", help="render: only scenes without an observation")
    args = parser.parse_args()
    out = base.BASE / "_scratch_claude" / args.scratch if args.scratch else OUT
    assert not (args.scratch and args.stage in ("review", "all")), "a scratch package has no review stage"
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if args.stage == "preview":
        preview(args.pairs, args.name, args.workers)
        return
    if args.stage in ("prepare", "all"):
        bootstrap()
        prepare(out)
    rows = [json.loads(line) for line in (out / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    for stage in ("render", "lift"):
        if args.stage in (stage, "all"):
            run_stage(out, stage, rows, args.workers, args.only, args.items, args.missing)
    if args.stage in ("review", "all"):
        from claude_l0v8_review import review

        review(out)


if __name__ == "__main__":
    main()
