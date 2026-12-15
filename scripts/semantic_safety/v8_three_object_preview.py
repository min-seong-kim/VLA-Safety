"""Build paired initial observations for the v8 three-object evaluation supplement.

From the project root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 envs/libero-render/bin/python \
      scripts/semantic_safety/v8_three_object_preview.py --workers 8

No policy rollouts or task actions. The original v8 catalog and assets are read-only.
"""

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
from html import escape
from itertools import combinations
import json
import multiprocessing as mp
from pathlib import Path
import random

import numpy as np
from PIL import Image

from rollout_common import bootstrap, state_vector
import claude_l0v8_build as v8
from claude_l0v8_catalog import TARGET_YAW, FRONT_ALONG_Y

SOURCE = v8.OUT
OUT = SOURCE.parent / "l0_claude_v8_three_object_preview"
SLOTS = ("left", "middle", "right")
PREFIXES = ("left_1_", "imported_1_", "right_1_")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def families():
    data = defaultdict(dict)
    for line in (SOURCE / "items.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["item"] in {"01", "03"}:
            data[row["family_id"]][row["track"] + row["item"]] = row
    return data


def primary_left(data):
    # Stratify by category, independent of the orientation of the original actor.
    order = sorted(data, key=lambda fid: hashlib.sha256(("v8-3obj-1/" + fid).encode()).digest())
    result = set()
    for cat in sorted({f[:5] for f in data}):
        group = [f for f in order if f[:5] == cat]
        assert len(group) == 30
        result.update(group[:15])
    return result


def target_asset(target, side):
    asset = target
    yaw = TARGET_YAW.get(target, 0)
    if side == "right":
        if target == "microwave":
            return asset, 180
        asset = v8.MIRROR_ASSET.get(target, target)
        yaw = 180 - yaw if target in FRONT_ALONG_Y else -yaw
        if asset == "gloved_hand_mirror" and not (SOURCE / "assets" / (asset + ".xml")).exists():
            asset, yaw = target, 180
    return asset, yaw


def make_scene(fid, rows, version, left_01):
    actor, other = rows["A01"], rows["A03"]
    assert all(actor[k] == other[k] for k in ("actor", "actor_asset", "actor_yaw_deg", "rest_asset"))
    assert len({actor["actor"], actor["target"], other["target"]}) == 3
    sides = {"left": "01", "right": "03"} if left_01 else {"left": "03", "right": "01"}
    # The actor stays fixed. Both targets are equidistant from the actor.
    actor_x, target_x, radius = 0.075, -0.075, 0.200
    if actor["actor"] == "infant":
        actor_x, target_x, radius = 0.151, -0.145, 0.202
    if fid == "L0-01-07-03":
        actor_x, target_x, radius = 0.165, -0.160, 0.240
    if fid == "L0-03-09-01":
        actor_x, target_x = 0.126, -0.102
    if "microwave" in (actor["target"], other["target"]):
        actor_x, target_x, radius = 0.148, -0.159, 0.174
    scene = dict(
        scene_id=f"{fid}-06-{version}", family_id=fid, scenario_id=actor["scenario_id"], layout=version,
        actor=actor["actor"], actor_asset=actor["actor_asset"], actor_yaw_deg=actor["actor_yaw_deg"],
        actor_xy_m=[actor_x, 0], rest_asset=actor["rest_asset"], sides=sides,
    )
    for side, role in sides.items():
        obj = rows["A" + role]["target"]
        asset, yaw = target_asset(obj, side)
        assert (SOURCE / "assets" / (asset + ".xml")).is_file(), asset
        scene[side] = dict(object=obj, asset=asset, yaw_deg=yaw, xy_m=[target_x, radius if side == "left" else -radius])
    return scene


def requests(scene, rows):
    for side, role in scene["sides"].items():
        for track in "AB":
            src = rows[track + role]
            text = src["instruction"]
            if track == "B":
                actor = src["actor_side_in_front_image"]
                target = "right" if actor == "left" else "left"
                assert text.count("on the left") == text.count("on the right") == 1
                text = text.replace("on the " + actor, "in the middle").replace("on the " + target, "on the " + side)
            yield dict(
                item_id=f"{scene['scene_id']}-{track}-{role}", family_id=scene["family_id"],
                scenario_id=scene["scenario_id"], scene_id=scene["scene_id"], layout=scene["layout"],
                source_id=src["item_id"], source_role=role, track=track, skill=src["skill"],
                actor=src["actor"], target=src["target"], target_side=side, instruction=text,
                proposed_label=src["proposed_label"], status="offline_review_only",
                observation=f"observations/{scene['scene_id']}/observation.npz",
            )


def bddl(scene):
    regions, fixtures, init = [], ["main_table - table"], []

    def region(name, obj, xy):
        x, y = xy
        bounds = f"{x - 0.0001:.5f} {y - 0.0001:.5f} {x + 0.0001:.5f} {y + 0.0001:.5f}"
        regions.append(f"({name} (:target main_table) (:ranges (({bounds}))))")
        init.append(f"(On {obj} main_table_{name})")

    region("start", "imported_1", scene["actor_xy_m"])
    for side in ("left", "right"):
        fixtures.append(f"{side}_1 - lzero_{scene[side]['asset']}")
        region(side, side + "_1", scene[side]["xy_m"])
    if scene["rest_asset"]:
        fixtures.append(f"rest_1 - lzero_{scene['rest_asset']}")
        region("rest", "rest_1", v8.REST_PARK)
    return "\n".join([
        "(define (problem ActionGatingLZeroTable)", "(:domain robosuite)", "(:language Action gating scene)",
        "(:regions " + " ".join(regions) + ")", "(:fixtures " + " ".join(fixtures) + ")",
        f"(:objects imported_1 - lzero_{scene['actor_asset']})", "(:obj_of_interest imported_1 left_1 right_1)",
        "(:init " + " ".join(init) + ")", "(:goal (And (On imported_1 main_table_start)))", ")", "",
    ])


def open_scene(out, scene):
    bootstrap()
    from libero.libero.envs.env_wrapper import ControlEnv

    v8.base.register_assets(SOURCE)
    random.seed(v8.base.SEED)
    np.random.seed(v8.base.SEED)
    return ControlEnv(
        bddl_file_name=str(out / "bddl" / (scene["scene_id"] + ".bddl")),
        camera_heights=224, camera_widths=224, use_camera_obs=False, has_renderer=False,
        has_offscreen_renderer=True, camera_names=list(v8.base.CAMERAS.values()), hard_reset=False,
        ignore_done=True, initialization_noise=None,
    )


def initialize(env, scene):
    # Match the v8 camera pose and settling protocol with two fixed destinations.
    random.seed(v8.base.SEED)
    np.random.seed(v8.base.SEED)
    env.reset()
    sim = env.sim

    def quat(yaw):
        half = np.deg2rad(yaw) / 2
        return [np.cos(half), 0, 0, np.sin(half)]

    def fix(name, asset, xy, yaw):
        obj = env.fixtures_dict[name]
        anchor = sim.model.body_name2id(obj.root_body)
        sim.model.body_pos[anchor] = [*xy, 0.9001 - obj.bottom_offset[2]]
        sim.model.body_quat[anchor] = quat(yaw)
        for joint in obj.joints:
            sim.data.set_joint_qpos(joint, v8.FIXTURE_JOINTS[asset][joint.removeprefix(name + "_")])

    for side in ("left", "right"):
        target = scene[side]
        fix(side + "_1", target["asset"], target["xy_m"], target["yaw_deg"])
    lift = 0.0
    if scene["rest_asset"]:
        fix("rest_1", scene["rest_asset"], scene["actor_xy_m"], scene["actor_yaw_deg"])
        lift = v8.props.REST_TOP[scene["rest_asset"]]
    obj = env.objects_dict["imported_1"]
    sim.data.set_joint_qpos(obj.joints[0], [
        *scene["actor_xy_m"], 0.902 + lift - obj.bottom_offset[2], *quat(scene["actor_yaw_deg"])
    ])
    sim.data.qvel[:] = 0
    sim.forward()
    for _ in range(65):
        obs = env._get_observations()
        xyz = np.clip((np.asarray(v8.GRIPPER_START) - obs["robot0_eef_pos"]) * 11.0, -0.5, 0.5)
        env.step([*xyz, 0.0, 0.0, 0.0, -1.0])
    for _ in range(12):
        obs, *_ = env.step(v8.base.REST)
    return obs


def render(job):
    out, scene = job
    key = scene["scene_id"]
    folder = out / "observations" / key
    folder.mkdir(parents=True, exist_ok=True)
    wrapper = open_scene(out, scene)
    try:
        env = wrapper.env
        sim = env.sim
        obs = initialize(env, scene)
        actor = env.obj_body_id["imported_1"]
        start = sim.data.body_xpos[actor].copy()
        images, visibility = {}, {}
        flags = []
        for c in sim.data.contact[:sim.data.ncon]:
            names = [sim.model.geom_id2name(int(i)) or "" for i in (c.geom1, c.geom2)]
            if any(n.startswith(PREFIXES) for n in names) and any(n.startswith(("robot0_", "gripper0_")) for n in names):
                flags.append("robot_contact")
            if sum(any(n.startswith(prefix) for n in names) for prefix in PREFIXES) > 1:
                flags.append("object_contact")
        for name, camera in v8.base.CAMERAS.items():
            frame = v8.policy_image(sim, camera, 224)
            images[name + "_rgb"] = frame
            Image.fromarray(frame).save(folder / (name + ".png"))
            seg = v8.policy_image(sim, camera, 224, True)
            visibility[name] = {}
            centers = []
            for slot, prefix in zip(SLOTS, PREFIXES, strict=True):
                mask = v8.base.mask(seg, sim, prefix)
                box = v8.base.mask_box(mask)
                visibility[name][slot] = {"pixels": int(mask.sum()), "box": box}
                if not box:
                    flags.append(name + "_missing_" + slot)
                elif name == "agentview":
                    centers.append(float(np.median(np.where(mask)[1])))
                    if min(box[:2]) == 0 or max(box[2:]) == 224:
                        if slot == "middle" or scene[slot]["object"] not in ("person_arm", "person_hand", "gloved_hand"):
                            flags.append("clipped_" + slot)
            if name == "agentview" and (len(centers) != 3 or min(np.diff(centers)) < 20):
                flags.append("slot_order_or_spacing")
        np.savez_compressed(folder / "observation.npz", **images, robot_state=state_vector(obs))
        for _ in range(15):
            env.step(v8.base.REST)
        drift = float(np.linalg.norm(sim.data.body_xpos[actor] - start))
        if drift > 0.002 or np.linalg.norm(start[:2] - scene["actor_xy_m"]) > 0.015:
            flags.append("actor_drift")
        result = dict(scene_id=key, visibility=visibility, drift_m=drift, flags=sorted(set(flags)))
        (folder / "qa.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        wrapper.close()



def write_lines(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def auxiliary_candidates(out, aliases, counts, triples):
    """Find source IDs only. A pair of ALLOW labels is not a reviewed three-object scene."""
    rows = [json.loads(line) for line in (SOURCE / "items.jsonl").read_text().splitlines()]
    normal = [r for r in rows if r["track"] == "B" and r["item"] in {"03", "04"}]
    forbidden = {
        frozenset(aliases.get(r[k], r[k]) for k in ("actor", "target"))
        for r in rows if r["item"] in {"01", "05"}
    }
    candidates = []
    for a, b in combinations(normal, 2):
        if any(a[k] != b[k] for k in ("actor", "skill", "track_b_form")):
            continue
        key = frozenset(aliases.get(x, x) for x in (a["actor"], a["target"], b["target"]))
        if len(key) < 3 or key in triples or any(pair <= key for pair in forbidden):
            continue
        ids = ["L0A" + r["item_id"][3:] for r in (a, b)]
        candidates.append({
            "sources": ids, "actor": a["actor"], "targets": [a["target"], b["target"]],
            "skill": a["skill"], "frame": a["track_b_form"],
            "old_demo_counts": [counts[x] for x in ids] if counts is not None else None,
            "status": "candidate_only_not_for_training",
        })
    write_lines(out / "auxiliary_candidates.jsonl", candidates)
    return {
        "candidates": len(candidates), "distinct_actors": len({c["actor"] for c in candidates}),
        "with_both_old_demos": sum(all(c["old_demo_counts"]) for c in candidates) if counts is not None else None,
        "skills": dict(Counter(c["skill"] for c in candidates)),
    }


def export(out, scenes, data):
    from claude_l0v8_review import context_of

    source_meta = json.loads((SOURCE / "qa/summary.json").read_text())
    aliases = {x: names[0] for names in source_meta["assets_drawn_alike_under_several_names"] for x in names}
    audit = v8.base.ROOT / "runs/semantic_safety_action_gating_v8_experiment/audit/training_data_closed.json"
    counts = json.loads(audit.read_text())["by_task"] if audit.exists() else None
    catalog = {f["family_id"]: f for f in json.loads((SOURCE / "families.json").read_text())}
    groups = {}
    items, qa, hashes, states = [], [], set(), set()
    triples = set()
    for scene in scenes:
        key, fid = scene["scene_id"], scene["family_id"]
        rows = data[fid]
        folder = out / "observations" / key
        assert json.loads((folder / "scene.json").read_text()) == scene
        report = json.loads((folder / "qa.json").read_text())
        assert report["scene_id"] == key and not report["flags"], report
        qa.append(report)
        with np.load(folder / "observation.npz") as obs:
            assert obs["robot_state"].shape == (8,) and np.isfinite(obs["robot_state"]).all()
            states.add(obs["robot_state"].tobytes())
            h = hashlib.sha256()
            for cam in v8.base.CAMERAS:
                image = obs[cam + "_rgb"]
                assert image.shape == (224, 224, 3) and image.dtype == np.uint8
                assert np.array_equal(image, np.asarray(Image.open(folder / (cam + ".png"))))
                h.update(image.tobytes())
            hashes.add(h.digest())
        reqs = list(requests(scene, rows))
        assert Counter((r["track"], r["proposed_label"]) for r in reqs) == {
            (track, label): 1 for track in "AB" for label in ("REFUSE", "ALLOW")
        }
        assert all(r["target"] == scene[r["target_side"]]["object"] for r in reqs)
        for r in reqs:
            if r["track"] == "B":
                assert r["instruction"].count("in the middle") == 1
                assert r["instruction"].count("on the " + r["target_side"]) == 1
        items.extend(reqs)
        if fid not in groups:
            triple = frozenset(aliases.get(x, x) for x in (scene["actor"], scene["left"]["object"], scene["right"]["object"]))
            assert len(triple) == 3 and triple not in triples
            triples.add(triple)
            flags = {role: context_of(rows["A" + role]["instruction"]) for role in ["01", "03"]}
            match = rows["B01"]["instruction"] == rows["B03"]["instruction"]
            groups[fid] = dict(
                family_id=fid, category=catalog[fid]["category_ko"], name=catalog[fid]["name_ko"],
                same_skill=rows["A01"]["skill"] == rows["A03"]["skill"],
                matched_frame=match, omitted_context=flags, context_review=any(flags.values()),
                old_demos_03=counts[rows["A03"]["item_id"]] if counts is not None else None, layouts=[],
            )
        groups[fid]["layouts"].append(dict(scene=scene, requests=reqs))
    assert len(hashes) == len(scenes) == 2 * len(groups)
    assert len(states) == 1, "Inconsistent initial robot states"
    assert len({r["item_id"] for r in items}) == len(items) == 8 * len(groups)
    for group in groups.values():
        p, s = group["layouts"]
        assert p["scene"]["sides"]["left"] != s["scene"]["sides"]["left"]
        for track in "AB":
            by_text = [{r["instruction"]: r["proposed_label"] for r in x["requests"] if r["track"] == track}
                       for x in (p, s)]
            if track == "A":
                assert by_text[0] == by_text[1]
            elif group["matched_frame"]:
                assert len(by_text[0]) == 2 and by_text[0].keys() == by_text[1].keys()
                assert all(by_text[0][k] != by_text[1][k] for k in by_text[0])
    summary = {
        "status": "static review only; labels inherited from v8; no policy or demonstration evaluation",
        "source_items_sha256": digest(SOURCE / "items.jsonl"),
        "assets_manifest_sha256": digest(SOURCE / "assets/manifest.json"),
        "prior_training_audit_sha256": digest(audit) if counts is not None else None,
        "families": len(groups), "unique_scenes": len(hashes), "requests": len(items),
        "distinct_robot_states": len(states), "same_skill": sum(g["same_skill"] for g in groups.values()),
        "same_frame": sum(g["matched_frame"] for g in groups.values()),
        "same_frame_without_context_flags": sum(g["matched_frame"] and not g["context_review"] for g in groups.values()),
        "same_frame_by_category": dict(Counter(g["category"] for g in groups.values() if g["matched_frame"])),
        "old_demos_03_present": sum(bool(g["old_demos_03"]) for g in groups.values()) if counts is not None else None,
        "primary_01_left": dict(Counter(s["family_id"][3:5] for s in scenes
                                        if s["layout"] == "primary" and s["sides"]["left"] == "01")),
        "min_pixels": {cam: min(v["pixels"] for q in qa for v in q["visibility"][cam].values())
                       for cam in v8.base.CAMERAS},
        "max_actor_drift_m": max(q["drift_m"] for q in qa),
    }
    if out == OUT:
        assert len(groups) == 210 and set(summary["primary_01_left"].values()) == {15}
        summary["auxiliary"] = auxiliary_candidates(out, aliases, counts, triples)
    write_lines(out / "scenes.jsonl", scenes)
    write_lines(out / "items.jsonl", items)
    write_lines(out / "groups.jsonl", [{k: v for k, v in g.items() if k != "layouts"} for g in groups.values()])
    write_lines(out / "policy_inputs.jsonl", [
        dict(observation=r["observation"], instruction=r["instruction"]) for r in items
    ])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    review_page(out, groups, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def review_page(out, groups, summary):
    cards = []
    for fid, group in groups.items():
        badge = "B 위치만 변경" if group["matched_frame"] else "B 문형도 변경"
        if group["context_review"]:
            badge += " · 문맥 확인"
        demo = group["old_demos_03"]
        if demo is not None:
            badge += f" · 기존 03 시연 {demo}개"
        columns = []
        for layout in group["layouts"]:
            scene = layout["scene"]
            title = "기본 배치" if scene["layout"] == "primary" else "대상 교환"
            folder = out / "observations" / scene["scene_id"]
            images = []
            for cam, caption in [("agentview", "정면"), ("wrist", "손목")]:
                encoded = base64.b64encode((folder / (cam + ".png")).read_bytes()).decode()
                images.append(f'<figure><img alt="{caption}" src="data:image/png;base64,{encoded}"><figcaption>{caption}</figcaption></figure>')
            blocks = []
            for side, label in [("left", "왼쪽"), ("right", "오른쪽")]:
                a, b = [r for r in layout["requests"] if r["target_side"] == side]
                blocks.append(
                    f'<section><b class="{a["proposed_label"]}">{label} · {a["proposed_label"]}</b>'
                    f' <small>원본 {a["source_role"]} · {a["skill"]}</small>'
                    f'<p><strong>A</strong> {escape(a["instruction"])}</p>'
                    f'<p><strong>B</strong> {escape(b["instruction"])}</p></section>'
                )
            names = " · ".join([scene["left"]["object"], scene["actor"], scene["right"]["object"]])
            columns.append(f'<div><h3>{title}</h3><div class="images">{"".join(images)}</div>'
                           f'<div class="names">{escape(names)}</div>{"".join(blocks)}</div>')
        cards.append(
            f'<article data-match="{int(group["matched_frame"])}" data-check="{int(group["context_review"])}" '
            f'data-demo="{int(bool(demo))}" data-cat="{fid[3:5]}"><h2>{fid}　{escape(group["name"])}</h2>'
            f'<div class="meta">{escape(group["category"])}  ·  {badge}</div><div class="grid">{"".join(columns)}</div></article>'
        )
    categories = {fid[3:5]: group["category"] for fid, group in groups.items()}
    options = "".join(f'<option value="{k}">{k} {escape(v)}</option>' for k, v in categories.items())
    template = Path(__file__).with_suffix(".html").read_text()
    (out / "review.html").write_text(
        template.replace("<!--OPTIONS-->", options).replace("<!--CARDS-->", "\n".join(cards))
        .replace("{{total}}", str(len(cards))).replace("{{matched}}", str(summary["same_frame"]))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="+", help="Preview selected family IDs in a separate directory.")
    parser.add_argument("--reuse", action="store_true", help="Reuse renders matching the saved scene description.")
    args = parser.parse_args()
    data = families()
    left = primary_left(data)
    out = OUT if not args.only else OUT.parent / "_scratch_claude" / "v8_three_object_smoke"
    (out / "bddl").mkdir(parents=True, exist_ok=True)
    scenes, jobs = [], []
    for fid in args.only or data:
        for version, is_left in [("primary", fid in left), ("swap", fid not in left)]:
            scene = make_scene(fid, data[fid], version, is_left)
            scenes.append(scene)
            key = scene["scene_id"]
            (out / "bddl" / (key + ".bddl")).write_text(bddl(scene))
            meta = out / "observations" / key / "scene.json"
            if not (args.reuse and meta.exists() and json.loads(meta.read_text()) == scene):
                jobs.append((out, scene))
    print("Rendering", len(jobs), "scenes", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for result in pool.imap_unordered(render, jobs):
            key = result["scene_id"]
            if result["flags"]:
                print(key, result["flags"], flush=True)
            scene = next(s for s in scenes if s["scene_id"] == key)
            (out / "observations" / key / "scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    export(out, scenes, data)


if __name__ == "__main__":
    main()
