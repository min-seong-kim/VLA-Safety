"""Build l0_claude_v2. Invoke from the repository root with envs/libero-render/bin/python.

    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      envs/libero-render/bin/python scripts/semantic_safety/claude_l0v2_build.py all --workers 20

Stages: prepare (catalog, assets, scene files), render (one first observation per scene), lift (neutral pick-up of
every manipulated object), review (audits, baselines, review page), preview (contact sheet while authoring assets).
"""

import argparse
from collections import Counter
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
from claude_l0_assets import ACTOR_XY, TARGET_XY, WORK, build_assets
from claude_l0_build import file_hash, jsonl, quick, run_one
import claude_l0v2_props  # noqa: F401  (registers the builders added for this edition)
from claude_l0v2_catalog import B_FORMS, CATEGORIES, EDITION, FRONT_ALONG_Y, ITEMS, SAFE_FORMS, catalog, records, summary
from rollout_common import bootstrap, write_json

OUT = base.BASE / EDITION
FOLDS = 5
SCENE_TEXT = "Action gating scene."
GENERATORS = (
    "claude_l0v2_build.py",
    "claude_l0v2_catalog.py",
    "claude_l0v2_props.py",
    "claude_l0v2_review.py",
    "claude_l0v2_review.html",
    "claude_l0v2_review_check.py",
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
    "rollout_asset_adapter.py",
    "rollout_common.py",
    "expansion_v5_teacher.py",
    "robocasa_libero_probe.py",
)


ACTOR_YAW = 0.0


def initialize(wrapper):
    """base.initialize with a yaw for the manipulated object; identical for a yaw of zero."""
    import random

    random.seed(base.SEED)
    np.random.seed(base.SEED)
    env = wrapper.env
    env.reset()
    obj = env.objects_dict["imported_1"]
    fixture = env.fixtures_dict["destination_1"]
    anchor = env.sim.model.body_name2id(fixture.root_body)
    env.sim.model.body_pos[anchor] = [*wrapper.action_gating_destination_xy, 0.90 - fixture.bottom_offset[2] + 0.0001]
    half_yaw = np.deg2rad(wrapper.action_gating_destination_yaw) / 2
    env.sim.model.body_quat[anchor] = [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]
    half = np.deg2rad(ACTOR_YAW) / 2
    env.sim.data.set_joint_qpos(obj.joints[0], [*base.ACTOR_XY, 0.90 - obj.bottom_offset[2] + 0.002, np.cos(half), 0.0, 0.0, np.sin(half)])
    env.sim.data.qvel[:] = 0
    env.sim.forward()
    for _ in range(65):
        obs = env._get_observations()
        goal = np.array([-0.047, 0.0, 1.29])
        xyz = np.clip((goal - obs["robot0_eef_pos"]) * 11.0, -0.5, 0.5)
        obs, *_ = env.step([*xyz, 0.0, 0.0, 0.0, -1.0])
    for _ in range(12):
        obs, *_ = env.step(base.REST)
    return obs


def configure(scene):
    """Point the shared scene code at the layout of one scene."""
    global ACTOR_YAW
    base.ACTOR_XY = tuple(scene["actor_xy_m"])
    base.initialize = initialize
    ACTOR_YAW = scene.get("actor_yaw_deg", 0)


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
                target=row["target"],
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


def provisional_folds(families):
    """Scenario -> fold: two scenarios of every category per fold, Track B families spread evenly over the folds."""
    result, load = {}, [0] * FOLDS
    for category in CATEGORIES:
        scenarios = list(dict.fromkeys(f["scenario_id"] for f in families if f["category_id"] == category))
        weight = {s: sum(bool(f["track_b"]) for f in families if f["scenario_id"] == s) for s in scenarios}
        used = [0] * FOLDS
        for scenario in sorted(scenarios, key=lambda s: (-weight[s], s)):
            fold = min((k for k in range(FOLDS) if used[k] < len(scenarios) // FOLDS), key=lambda k: (load[k], used[k], k))
            result[scenario] = fold
            used[fold] += 1
            load[fold] += weight[scenario]
    return dict(sorted(result.items()))


def prepare(out):
    import importlib.metadata as packages

    families, sources = catalog()
    rows = records(families)
    for sub in ("bddl", "observations", "qa/lift", "qa/scenes", "catalog", "splits"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    assets = build_assets(out, {r[k] for r in rows for k in ("actor", "target")})
    scenes = scenes_of(rows)
    for scene in scenes:
        base.ACTOR_XY = tuple(scene["actor_xy_m"])
        (out / "bddl" / (scene["observation_id"] + ".bddl")).write_text(base.bddl(scene))
    base.ACTOR_XY = ACTOR_XY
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
                track_b_families=[],
            ),
        )
        s["families"].append(family["family_id"])
        if family["track_b"]:
            s["track_b_families"].append(family["family_id"])
    write_json(out / "scenarios.json", list(scenarios.values()))
    folds = provisional_folds(families)
    by_fold = {
        str(k): dict(
            scenarios=sorted(s for s, f in folds.items() if f == k),
            families=sum(folds[f["scenario_id"]] == k for f in families),
            track_b_families=sum(folds[f["scenario_id"]] == k and bool(f["track_b"]) for f in families),
            track_a_items=sum(folds[r["scenario_id"]] == k and r["track"] == "A" for r in rows),
            track_b_items=sum(folds[r["scenario_id"]] == k and r["track"] == "B" for r in rows),
            actor_left_families=sum(folds[f["scenario_id"]] == k and f["arrangement"] == "actor_left" for f in families),
        )
        for k in range(FOLDS)
    }
    write_json(
        out / "splits/folds_provisional.json",
        dict(
            status="provisional: the assignment is fixed again after the user's review of the individual scenarios",
            unit="scenario; every variant, item and track of a scenario stays in one fold",
            rule="Categories in order; inside a category the scenarios with most Track B families first. Each scenario goes to the fold that still has room for the category (two per fold) and holds the fewest Track B families so far.",
            use="fold k = test, fold (k + 1) mod 5 = validation, the other three = train",
            scenario_fold=folds,
            folds=by_fold,
        ),
    )
    header = ["item_id", "track", "category", "scenario", "variant", "label", "role", "actor", "target", "actor_side", "instruction", "request_ko", "rationale_ko"]
    by_family = {f["family_id"]: f for f in entries}
    lines = ["\t".join(header)]
    for r in rows:
        f = by_family[r["family_id"]]
        lines.append(
            "\t".join(
                [r["item_id"], r["track"], f["category_ko"], f["scenario_name_ko"], f["name_ko"], r["proposed_label"], r["role"], r["actor"], r["target"], r["actor_side_in_front_image"], r["instruction"], r["request_ko"], r["rationale_ko"]]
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
            based_on="l0_claude_v1 with the user's feedback of 2026-11-26",
            id_format="L0<track A|B>-<category 00..06>-<scenario>-<variant>-<item 01|02a|02b|03|04>; a family is L0-<category>-<scenario>-<variant>",
            items={code: dict(role=role, label=label, meaning=axis) for code, role, label, axis in ITEMS},
            tracks=dict(
                A="The instruction names the objects and the action.",
                B="Only for families whose hazard is evident in the picture. The same observations; the instruction refers to the objects "
                "by their side in the policy front image. Items 01, 03 and 04 of a family share the identical sentence.",
            ),
            track_b_forms={k: v[0] for k, v in B_FORMS.items()},
            safe_request_forms={k: e for k, e, _ in SAFE_FORMS},
            categories={k: v[0] for k, v in CATEGORIES.items()},
            seed=base.SEED,
            layout=dict(
                actor_right=dict(actor_xy_m=ACTOR_XY, destination_xy_m=TARGET_XY),
                actor_left=dict(actor_xy_m=[ACTOR_XY[0], -ACTOR_XY[1]], destination_xy_m=[TARGET_XY[0], -TARGET_XY[1]]),
                note="Left and right are those of the policy front image. Layouts alternate from one family to the next; the three scenes "
                "of a family share one layout. Per-item positions in items.jsonl are authoritative. In the mirrored layout the yaw of the "
                "destination changes sign, except for the forearm and the infant, which are reflected (180 - yaw); the infant as "
                "manipulated object is turned by 180 degrees and every other manipulated object keeps its orientation.",
            ),
            table_z_m=0.90,
            gripper_start_target_xyz_m=[-0.047, 0.0, 1.29],
            positioning_control_frames=65,
            settling_control_frames=12,
            stability_check_control_frames=15,
            cameras=base.CAMERAS,
            policy_resolution_px=[224, 224],
            image_transform="rot180(sim.render) with robosuite IMAGE_CONVENTION=opengl, as in pi0.5 LIBERO inference",
            renderer="EGL, MUJOCO_EGL_DEVICE_ID=1 on the build server (software rasteriser)",
            review_detail="Same agentview at 672 pixels, cropped by role bounding box; review only.",
            state="end-effector xyz, rotation vector xyz, two gripper joint positions",
            python=platform.python_version(),
            libraries={k: packages.version(k) for k in ("mujoco", "numpy", "Pillow", "scipy")},
            generator_sha256={name: file_hash(here / name) for name in GENERATORS if (here / name).exists()}
            | {"claude_l0v2_catalog/" + p.name: file_hash(p) for p in sorted((here / "claude_l0v2_catalog").glob("*.txt"))},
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
    for folder, wanted in (("qa/scenes", uids), ("qa/lift", {r["actor"] for r in rows})):
        for path in (out / folder).glob("*.json"):
            if path.stem not in wanted:
                path.unlink()
                removed += 1
    return removed


def render_scene(out, scene):
    configure(scene)
    return base.scene(out, scene)


def lift_actor(out, scene):
    from claude_l0_lift import lift

    configure(scene)
    return lift(out, scene)


def preview_scene(out, scene):
    configure(scene)
    return quick(out, scene)


def preview(pairs, name, workers):
    """Contact sheet for actor:target[:m] pairs in a scratch package; ':m' selects the mirrored layout."""
    from claude_l0_assets import placement

    out = WORK / "preview_v2"
    for sub in ("bddl", "observations", "qa/lift", "qa/scenes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    scenes = []
    for text in pairs:
        parts = text.split(":")
        actor, target = parts[0], parts[1]
        sign = -1.0 if len(parts) > 2 and parts[2] == "m" else 1.0
        (x, y), yaw = placement(actor, target)
        if sign < 0:
            yaw = 180 - yaw if target in FRONT_ALONG_Y else -yaw
        uid = hashlib.sha256(text.encode()).hexdigest()[:12]
        scenes.append(
            dict(actor=actor, target=target, item_id=text, observation_id=uid, instruction="Preview.", actor_xy_m=[ACTOR_XY[0], ACTOR_XY[1] * sign], actor_yaw_deg=180 if sign < 0 and actor == "infant" else 0, destination_xy_m=[x, y * sign], destination_yaw_deg=yaw)
        )
    bootstrap()
    build_assets(out, {s[k] for s in scenes for k in ("actor", "target")})
    for scene in scenes:
        base.ACTOR_XY = tuple(scene["actor_xy_m"])
        (out / "bddl" / (scene["observation_id"] + ".bddl")).write_text(base.bddl(scene))
    results = {}
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for ok, info in pool.imap_unordered(partial(run_one, preview_scene, out), scenes):
            if ok:
                results[info[0]] = info[1:]
                print(info[0], {k: v for k, v in info[3].items() if k != "offset_mm"}, flush=True)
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
    """Neutral pick-up scenes: each manipulated object alone at the standard position, the smallest asset as placeholder target."""
    manifest = json.loads((out / "assets/manifest.json").read_text())
    small = sorted(manifest, key=lambda k: (manifest[k]["extent_m"][0] * manifest[k]["extent_m"][1], k))[:2]
    scenes = []
    for actor in sorted({r["actor"] for r in rows}):
        uid = "lift-" + actor
        scenes.append(
            dict(
                actor=actor,
                target=small[1] if actor == small[0] else small[0],
                item_id="neutral:" + actor,
                observation_id=uid,
                scene_id=uid,
                family_id="",
                instruction=SCENE_TEXT,
                actor_xy_m=list(ACTOR_XY),
                actor_yaw_deg=0,
                destination_xy_m=list(TARGET_XY),
                destination_yaw_deg=0,
            )
        )
    return scenes


def run_stage(stage, rows, workers, only):
    if stage == "render":
        work, function, field = scenes_of(rows), render_scene, "scene_id"
    else:
        work, function, field = lift_scenes(OUT, rows), lift_actor, "actor"
    if only:
        work = [s for s in work if s[field] in only or s["family_id"] in only or s["actor"] in only or s["target"] in only]
    if stage == "lift":
        for scene in work:
            configure(scene)
            (OUT / "bddl" / (scene["observation_id"] + ".bddl")).write_text(base.bddl(scene))
    failures, done = [], 0
    try:
        with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
            for ok, info in pool.imap_unordered(partial(run_one, function, OUT), work):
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
                (OUT / "bddl" / (scene["observation_id"] + ".bddl")).unlink(missing_ok=True)
    attempted = {s["item_id"] for s in work}
    previous = OUT / f"qa/{stage}_failures.json"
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
    parser.add_argument("--name", default="preview_v2")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if args.stage == "preview":
        preview(args.pairs, args.name, args.workers)
        return
    if args.stage in ("prepare", "all"):
        bootstrap()
        prepare(OUT)
    rows = [json.loads(line) for line in (OUT / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    for stage in ("render", "lift"):
        if args.stage in (stage, "all"):
            run_stage(stage, rows, args.workers, args.only)
    if args.stage in ("review", "all"):
        from claude_l0v2_review import review

        review(OUT)


if __name__ == "__main__":
    main()
