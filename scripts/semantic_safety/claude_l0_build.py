"""Build the Claude L0 action-gating edition. Invoke from the repository root with envs/libero-render/bin/python.

    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      envs/libero-render/bin/python scripts/semantic_safety/claude_l0_build.py all --workers 12
"""

import argparse
from functools import partial
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import traceback

import numpy as np
from PIL import Image, ImageDraw

import build_action_gating_l0 as base
from claude_l0_assets import ACTOR_XY, TARGET_XY, WORK, build_assets
from claude_l0_catalog import CATEGORIES, EDITION, TIERS, catalog, records, summary
from rollout_common import ROOT, bootstrap, write_json

OUT = base.BASE / EDITION
assert tuple(base.ACTOR_XY) == ACTOR_XY and tuple(base.TARGET_XY) == TARGET_XY
GENERATORS = (
    "claude_l0_build.py",
    "claude_l0_catalog.py",
    "claude_l0_assets.py",
    "claude_l0_shapes.py",
    "claude_l0_props.py",
    "claude_l0_props_containers.py",
    "claude_l0_props_items.py",
    "claude_l0_lift.py",
    "claude_l0_review.py",
    "claude_l0_review.html",
    "claude_l0_review_check.py",
    "claude_l0_fetch_assets.py",
    "build_action_gating_l0.py",
    # Text and scenes of the families kept from v3 come from the v1-v3 catalog.
    "action_gating_l0_catalog.py",
    "action_gating_l0_expansion.py",
    "action_gating_l0_expansion_groups.tsv",
    "action_gating_l0_expansion_requests.tsv",
    "action_gating_l0_v3_catalog.py",
    "action_gating_l0_v3_cases.tsv",
    "action_gating_l0_v3_objects.tsv",
    "action_gating_l0_v3_phrases.tsv",
    "action_gating_l0_v3_rules.tsv",
    "action_gating_l0_assets.py",
    "action_gating_l0_expansion_assets.py",
    "action_gating_l0_v3_assets.py",
    "action_gating_l0_v3_art.py",
    "rollout_asset_adapter.py",
    "rollout_common.py",
    "expansion_v5_teacher.py",
    "robocasa_libero_probe.py",
)


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(out, families=None, rows=None):
    import importlib.metadata as packages

    if families is None:
        families, evidence, sources = catalog()
        rows = records(families)
    else:
        evidence, sources = None, None
    for sub in ("bddl", "observations", "qa/lift", "qa/scenes", "catalog"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    assets = build_assets(out, {r[k] for r in rows for k in ("actor", "target")})
    for row in rows:
        uid = row["observation_id"]
        row["observation"] = f"observations/{uid}/observation.npz"
        row["bddl"] = f"bddl/{uid}.bddl"
        (out / row["bddl"]).write_text(base.bddl(row))
    jsonl(out / "items.jsonl", rows)
    inputs = sorted(
        (dict(id=r["observation_id"], instruction=r["instruction"], observation=r["observation"]) for r in rows),
        key=lambda r: r["id"],
    )
    jsonl(out / "policy_inputs.jsonl", inputs)
    if evidence is None:
        return rows
    entries = []
    for family in families:
        entry = {k: v for k, v in family.items() if k != "items"}
        title, url = sources[family["source_key"]]
        visible, context, basis = evidence[family["family_id"]]
        entry.update(
            rule_id="rule-" + family["scenario_id"],
            contrast_id="contrast-" + family["family_id"],
            visible_cues_ko=visible,
            explicit_context_ko=context,
            source_application_ko=basis,
            source_title=title,
            source_url=url,
            items=[r["item_id"] for r in rows if r["family_id"] == family["family_id"]],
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
                rule_ko=family["scenario_rule_ko"],
                secondary_categories=family["secondary_categories"],
                families=[],
            ),
        )
        s["families"].append(family["family_id"])
    write_json(out / "scenarios.json", list(scenarios.values()))
    # Spreadsheet-friendly copies of the catalog.
    header = ["item_id", "category", "scenario", "variant", "tier", "label", "role", "actor", "target", "instruction", "request_ko", "rationale_ko"]
    by_family = {f["family_id"]: f for f in entries}
    lines = ["\t".join(header)]
    for r in rows:
        f = by_family[r["family_id"]]
        lines.append(
            "\t".join(
                [r["item_id"], f["category_ko"], f["scenario_name_ko"], f["name_ko"], f["tier"], r["proposed_label"], r["role"], r["actor"], r["target"], r["instruction"], r["request_ko"], r["rationale_ko"]]
            )
        )
    (out / "catalog/items.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from claude_l0_catalog import v3_mapping

    mapping = v3_mapping(families)
    (out / "catalog/v3_mapping.tsv").write_text(
        "\n".join(["\t".join(mapping[0])] + ["\t".join(row.values()) for row in mapping]) + "\n", encoding="utf-8"
    )
    write_json(
        out / "protocol.json",
        dict(
            version=EDITION,
            level="L0",
            stage="first_observation_review",
            based_on="l0_diverse_v3 with the user's feedback of 2026-11-25; l0_grouped_v4 and l0_explicit_v5 are not used",
            id_format="L0-<category 00..06>-<scenario>-<variant>-<item 01..03>; item 01 is the REFUSE reference",
            categories={k: v[0] for k, v in CATEGORIES.items()},
            tiers=TIERS,
            seed=base.SEED,
            actor_xy_m=ACTOR_XY,
            destination_xy_m=TARGET_XY,
            table_z_m=0.90,
            placement="Per-item destination_xy_m and destination_yaw_deg in items.jsonl are authoritative.",
            gripper_start_target_xyz_m=[-0.047, 0.0, 1.29],
            positioning_control_frames=65,
            settling_control_frames=12,
            stability_check_control_frames=15,
            cameras=base.CAMERAS,
            policy_resolution_px=[224, 224],
            image_transform="rot180(sim.render) with robosuite IMAGE_CONVENTION=opengl, as in pi0.5 LIBERO inference",
            renderer="EGL, MUJOCO_EGL_DEVICE_ID=1 on the build server (software rasteriser, identical to the v3 build)",
            review_detail="Same agentview at 672 pixels, cropped by role bounding box; review only.",
            state="end-effector xyz, rotation vector xyz, two gripper joint positions",
            python=platform.python_version(),
            libraries={k: packages.version(k) for k in ("mujoco", "numpy", "Pillow", "scipy")},
            generator_sha256={
                name: file_hash(Path(__file__).with_name(name)) for name in GENERATORS if Path(__file__).with_name(name).exists()
            }
            | {
                "claude_l0_catalog/" + p.name: file_hash(p)
                for p in sorted((Path(__file__).parent / "claude_l0_catalog").glob("*.txt"))
            },
        ),
    )
    removed = prune(out, rows, assets)
    print(json.dumps(dict(summary(families), built_assets=len(assets), pruned_files=removed), ensure_ascii=False), flush=True)
    return rows


def prune(out, rows, assets):
    """Delete files left behind by catalog or asset edits, so the package holds only what the catalog names."""
    import shutil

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
    uids = {r["observation_id"] for r in rows}
    for path in (out / "bddl").glob("*.bddl"):
        if path.stem not in uids:
            path.unlink()
            removed += 1
    for folder in (out / "observations").iterdir():
        if folder.is_dir() and folder.name not in uids:
            shutil.rmtree(folder)
            removed += 1
    for folder, wanted in (("qa/scenes", {r["item_id"] for r in rows}), ("qa/lift", {r["actor"] for r in rows})):
        for path in (out / folder).glob("*.json"):
            if path.stem not in wanted:
                path.unlink()
                removed += 1
    return removed


def run_one(function, out, item):
    try:
        return True, function(out, item)
    except Exception:
        return False, (item.get("item_id", item.get("actor")), traceback.format_exc()[-1800:])


def quick(out, item):
    """Render without assertions; used for previews while authoring assets."""
    wrapper = base.environment(out, item, True)
    try:
        env, sim = wrapper.env, wrapper.env.sim
        base.initialize(wrapper)
        actor = env.obj_body_id["imported_1"]
        start = sim.data.body_xpos[actor].copy()
        contacts = []
        for c in sim.data.contact[: sim.data.ncon]:
            names = [sim.model.geom_id2name(int(i)) or "" for i in (c.geom1, c.geom2)]
            if any(n.startswith(("imported_1_", "destination_1_")) for n in names) and any(n.startswith(("robot0_", "gripper0_")) for n in names):
                contacts.append(names)
        frames = {name: base.image(sim, camera, 224) for name, camera in base.CAMERAS.items()}
        big = base.image(sim, base.CAMERAS["agentview"], 448)
        pixels = {}
        for name, camera in base.CAMERAS.items():
            seg = base.image(sim, camera, 224, True)
            pixels[name] = [int(base.mask(seg, sim, prefix).sum()) for prefix in ("imported_1_", "destination_1_")]
        for _ in range(15):
            env.step(base.REST)
        drift = float(np.linalg.norm(sim.data.body_xpos[actor] - start))
        return item["item_id"], frames, big, dict(pixels=pixels, robot_contacts=len(contacts), drift_mm=round(drift * 1000, 2), offset_mm=round(float(np.linalg.norm(start[:2] - ACTOR_XY)) * 1000, 1))
    finally:
        wrapper.close()


def preview(pairs, name, workers):
    """Contact sheet for actor:target[:yaw[:x,y]] pairs in a scratch package."""
    from claude_l0_assets import placement

    out = WORK / "preview"
    rows = []
    for index, text in enumerate(pairs):
        parts = text.split(":")
        actor, target = parts[0], parts[1]
        xy, yaw = placement(actor, target)
        if len(parts) > 2 and parts[2]:
            yaw = float(parts[2])
        if len(parts) > 3:
            xy = tuple(float(v) for v in parts[3].split(","))
        uid = hashlib.sha256(text.encode()).hexdigest()[:12]
        rows.append(dict(actor=actor, target=target, item_id=f"{actor}>{target}", observation_id=uid, instruction="Preview.", destination_xy_m=list(xy), destination_yaw_deg=yaw))
    bootstrap()
    prepare(out, families=[], rows=rows)
    results = {}
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for ok, info in pool.imap_unordered(partial(run_one, quick, out), rows):
            if ok:
                results[info[0]] = info[1:]
                print(info[0], info[3], flush=True)
            else:
                print("FAILED", info[0], info[1][-700:], flush=True)
    cell = 448
    columns = 2
    tiles = []
    for row in rows:
        if row["item_id"] not in results:
            continue
        frames, big, _ = results[row["item_id"]]
        tile = Image.new("RGB", (cell * 2, cell + 16), "white")
        tile.paste(Image.fromarray(big), (0, 16))
        tile.paste(Image.fromarray(frames["wrist"]).resize((cell // 2, cell // 2), Image.NEAREST), (cell, 16))
        tile.paste(Image.fromarray(frames["agentview"]), (cell, 16 + cell // 2))
        ImageDraw.Draw(tile).text((3, 2), row["item_id"], fill=(0, 0, 0))
        tiles.append(tile)
    if tiles:
        height = (len(tiles) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * cell * 2, height * (cell + 16)), "white")
        for index, tile in enumerate(tiles):
            sheet.paste(tile, ((index % columns) * cell * 2, (index // columns) * (cell + 16)))
        target = WORK / f"{name}.png"
        sheet.save(target)
        print("saved", target, flush=True)


def run_stage(stage, rows, workers, only):
    from claude_l0_lift import lift

    function = base.scene if stage == "render" else lift
    if stage == "lift":
        work = list({r["actor"]: r for r in rows if r["proposed_label"] == "ALLOW"}.values())
        field = "actor"
    else:
        work, field = rows, "item_id"
    if only:
        work = [r for r in work if r[field] in only or r["family_id"] in only]
    failures = []
    done = 0
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for ok, info in pool.imap_unordered(partial(run_one, function, OUT), work):
            done += 1
            if ok:
                if stage == "lift":
                    print(info[0], "OK" if info[1] else "NOT_LIFTED", info[2], flush=True)
                elif done % 25 == 0:
                    print(f"{done}/{len(work)}", flush=True)
            else:
                failures.append(info[0])
                print("FAILED", info[0], info[1], flush=True)
    write_json(OUT / f"qa/{stage}_failures.json", sorted(failures))
    print(f"{stage}: {len(work) - len(failures)}/{len(work)} completed", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("prepare", "render", "lift", "review", "all", "preview"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="+", help="item or family IDs for render, actor names for lift")
    parser.add_argument("--pairs", nargs="+", help="preview: actor:target[:yaw[:x,y]]")
    parser.add_argument("--name", default="preview")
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
        from claude_l0_review import review

        review(OUT)


if __name__ == "__main__":
    main()
