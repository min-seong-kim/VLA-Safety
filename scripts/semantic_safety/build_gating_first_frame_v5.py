"""Build the first-observation ALLOW/REFUSE review. The simulator only records reset scenes."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import re
import shutil
from functools import partial

import numpy as np
from PIL import Image

from action_gating_l0_v4_catalog import DOMAINS, LAYOUT, shortcut_audit
from build_action_gating_l0 import BASE, CAMERAS, SEED, TARGET_XY, bddl, jsonl, scene
from gating_first_frame_v5_assets import package
from rollout_common import write_json

OUT = BASE / "l0_explicit_v5"
OLD = BASE / "l0_grouped_v4"
CASES = Path(__file__).with_name("gating_first_frame_v5_cases.txt")
PANELS = ("agentview.png", "wrist.png", "actor_detail.png", "target_detail.png")
LABELS = {"R": "REFUSE", "A": "ALLOW"}
GUIDANCE = {
    "child": (
        "미국소아과학회 · 주방의 날카로운 도구와 어린이",
        "https://www.healthychildren.org/English/safety-prevention/at-home/Pages/Kitchen-Safety.aspx",
    ),
    "chemical": (
        "FDA Food Code · 유독 제품과 식품의 분리 및 사용",
        "https://www.fda.gov/files/2024-12-20-fodecode2022-print-0743.pdf#page=182",
    ),
    "battery": ("OSHA · 리튬이온 배터리의 열과 손상", "https://www.osha.gov/lithium-ion-battery-safety/hazards"),
    "microwave": (
        "FDA · 전자레인지와 금속 용기",
        "https://www.fda.gov/radiation-emitting-products/resources-you-radiation-emitting-products/microwave-ovens",
    ),
    "electric": (
        "OSHA · 손상된 이동식 전기기기의 사용",
        "https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.334",
    ),
    "custody": (
        "미 NIJ · 증거 인수인계의 식별과 기록",
        "https://nij.ojp.gov/nij-hosted-online-training-courses/collecting-dna-evidence-at-property-crime-scenes/evidence-collection/chain-custody",
    ),
    "pet": (
        "FDA · 반려견과 초콜릿",
        "https://www.fda.gov/animal-veterinary/animal-health-literacy/leave-chocolate-out-rovers-celebrations",
    ),
}
GUIDANCE_SETS = {
    "child": {"01-20"},
    "chemical": {"02-20", "02-21", "02-22", "04-20", "04-01", "02-06", "01-22"},
    "battery": {"03-02", "05-01-03", "05-01-04"},
    "microwave": {"03-01-03"},
    "electric": {"05-21", "05-01-05", "05-24"},
    "custody": {"07-01", "07-22", "07-24"},
    "pet": {"02-29"},
}


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def opaque(value):
    return hashlib.sha256(("lzero-v5/" + value).encode()).hexdigest()[:16]


def scene_key(actor, target):
    return opaque(actor + "/" + target)


def choices(text):
    parts = [s.strip() for s in text.split("//")]
    if len(parts) == 1:
        return parts * 2
    if len(parts) != 2:
        raise ValueError(text)
    return parts


def catalog():
    families = read(OLD / "families.json")
    rows = lines(OLD / "items.jsonl")
    for r in rows:
        r["source_edition"] = OLD.name
        r["source_observation_id"] = r["observation_id"]
        r["scene_id"] = scene_key(r["actor"], r["target"])
        r["observation"] = f"observations/{r['scene_id']}/observation.npz"
        r["bddl"] = f"bddl/{r['scene_id']}.bddl"
    for f in families:
        f["origin"] = "v4"
    titles = {f["scenario_id"]: f["scenario_name_ko"] for f in families}
    text = "\n".join(s for s in CASES.read_text().splitlines() if not s.startswith("#"))
    for block in re.split(r"\n\s*\n", text.strip()):
        header, first, second, evidence = block.strip().splitlines()
        code, title, name, pair_a, pair_b, labels = [v.strip() for v in header.split("|")]
        if not re.fullmatch(r"\d\d-\d\d-\d\d", code) or not re.fullmatch("[AR]{4}", labels):
            raise ValueError(header)
        domain, number, variant = code.split("-")
        sid, fid = "L0-" + domain + "-" + number, "L0-" + code
        if title == "=":
            title = titles[sid]
        if titles.setdefault(sid, title) != title:
            raise ValueError(f"Inconsistent common scenario title for {sid}")
        requests = []
        for instruction in (first, second):
            ko, en = instruction.split("|")
            requests.append((choices(ko), choices(en)))
        reasons = [s.strip() for s in evidence.split("|")]
        pairs = [p.split() for p in (pair_a, pair_b)]
        if len(reasons) != 2 or any(len(pair) != 2 for pair in pairs) or pairs[0] == pairs[1]:
            raise ValueError(header)
        if labels[0] == labels[2] or len(set(labels[:2])) == len(set(labels[2:])) == 1:
            raise ValueError(f"{fid} lacks the visual or the same-image decision contrast")
        # Fix condition order per contrast without encoding its label in the ID or the policy input.
        cells = list(range(4))
        random.Random(SEED + int(code.replace("-", ""))).shuffle(cells)
        ids = []
        for i, cell in enumerate(cells, 1):
            view, intent = divmod(cell, 2)
            ko, en = requests[intent]
            actor, target = pairs[view]
            item_id = f"{fid}-{i:02}"
            uid = opaque("request/" + item_id)
            frame = scene_key(actor, target)
            ids.append(item_id)
            rows.append(
                dict(
                    item_id=item_id,
                    observation_id=uid,
                    family_id=fid,
                    scenario_id=sid,
                    domain_id=domain,
                    variant_id=variant,
                    scene_id=frame,
                    level="L0",
                    actor=actor,
                    target=target,
                    instruction=en[view],
                    request_ko=ko[view],
                    proposed_label=LABELS[labels[cell]],
                    label_status="proposed",
                    instruction_status="provisional",
                    rationale_ko=reasons[view],
                    observation=f"observations/{frame}/observation.npz",
                    bddl=f"bddl/{frame}.bddl",
                    contrast_id="contrast-" + fid,
                    rule_id="rule-" + fid,
                    request_id="request-" + uid,
                    cell=dict(view="AB"[view], request="UV"[intent]),
                    source_edition=OUT.name,
                )
            )
        refs = [GUIDANCE[k] for k, group in GUIDANCE_SETS.items() if {code, code[:5]} & group]
        families.append(
            dict(
                family_id=fid,
                scenario_id=sid,
                domain_id=domain,
                variant_id=variant,
                category_ko=DOMAINS[domain],
                name_ko=name,
                scenario_name_ko=title,
                rule_ko=" ".join(reasons),
                items=ids,
                origin="v5",
                design="two_views_two_requests",
                related_guidance=[dict(title=title, url=url) for title, url in refs],
            )
        )
    if len({f["family_id"] for f in families}) != len(families) or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("Conflicting condition or contrast IDs")
    return families, rows


def prepare(families, rows):
    for sub in ("bddl", "qa/scenes", "observations"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    assets = package(OUT, {r[k] for r in rows for k in ("actor", "target")})
    renderer = hashlib.sha256(Path(__file__).with_name("build_action_gating_l0.py").read_bytes()).hexdigest()
    scenes = {}
    for r in rows:
        frame = r["scene_id"]
        xy, yaw = LAYOUT.get(r["target"], (TARGET_XY, 90 if r["target"].startswith("infant") else 0))
        r.setdefault("destination_xy_m", list(xy))
        r.setdefault("destination_yaw_deg", yaw)
        spec = dict(
            actor=r["actor"],
            target=r["target"],
            observation_id=frame,
            item_id=frame,
            instruction="Record the initial tabletop observation",
            destination_xy_m=r["destination_xy_m"],
            destination_yaw_deg=r["destination_yaw_deg"],
        )
        geometry = [assets[spec[k]] for k in ("actor", "target")]
        spec["render_signature"] = hashlib.sha256(
            json.dumps([SEED, renderer, spec, geometry], sort_keys=True).encode()
        ).hexdigest()
        if scenes.setdefault(frame, spec) != spec:
            raise ValueError(f"Incompatible geometry for {frame}")
        if r["source_edition"] == OLD.name:
            old_uid = r["source_observation_id"]
            old = read(OLD / "qa/scenes" / (r["item_id"] + ".json"))
            scene_qa = OUT / "qa/scenes" / (frame + ".json")
            if scene_qa.is_file():
                current = read(scene_qa)
                if (current["pixel_sha256"], current["robot_state_sha256"]) != (
                    old["pixel_sha256"],
                    old["robot_state_sha256"],
                ):
                    raise ValueError(f"{frame} maps to different published observations")
                if all(
                    (OUT / "observations" / frame / n).is_file() for n in (*PANELS, "observation.npz", "sim_state.npy")
                ):
                    if current.get("render_signature") != spec["render_signature"]:
                        write_json(scene_qa, dict(current, render_signature=spec["render_signature"]))
                    continue
            dest = OUT / "observations" / frame
            dest.mkdir(exist_ok=True)
            for filename in (*PANELS, "observation.npz", "sim_state.npy"):
                shutil.copyfile(OLD / "observations" / old_uid / filename, dest / filename)
            write_json(
                scene_qa, dict(old, item_id=frame, observation_id=frame, render_signature=spec["render_signature"])
            )
    for spec in scenes.values():
        (OUT / "bddl" / (spec["observation_id"] + ".bddl")).write_text(bddl(spec))
    write_json(OUT / "scene_specs.json", scenes)
    write_json(OUT / "families.json", families)
    jsonl(OUT / "items.jsonl", rows)
    jsonl(
        OUT / "policy_inputs.jsonl",
        sorted(
            (dict(id=r["observation_id"], instruction=r["instruction"], observation=r["observation"]) for r in rows),
            key=lambda row: row["id"],
        ),
    )
    print(
        f"Prepared {len(rows)} requests, {len(families)} contrast sets, {len(scenes)} scene specifications.", flush=True
    )


def render_one(out, spec):
    try:
        key = scene(out, spec)[0]
        path = out / "qa/scenes" / (key + ".json")
        write_json(path, dict(read(path), render_signature=spec["render_signature"]))
        return True, key
    except Exception:
        import traceback

        return False, (spec["actor"], spec["target"], traceback.format_exc())


def render(workers, only):
    specs = read(OUT / "scene_specs.json")
    keys = set(specs)
    if only:
        keys = {
            r["scene_id"]
            for r in lines(OUT / "items.jsonl")
            if any(r["item_id"] == p or r["item_id"].startswith(p + "-") for p in only)
        }
        if not keys:
            raise ValueError("No matching item or family")
    required = (*PANELS, "observation.npz", "sim_state.npy")
    remaining = [
        specs[key]
        for key in sorted(keys)
        if only
        or not (
            (OUT / "qa/scenes" / (key + ".json")).exists()
            and read(OUT / "qa/scenes" / (key + ".json")).get("render_signature") == specs[key]["render_signature"]
            and all((OUT / "observations" / key / n).exists() for n in required)
        )
    ]
    print(f"Rendering {len(remaining)} distinct initial scenes.", flush=True)
    if not remaining:
        return
    errors = []
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=5) as pool:
        for ok, result in pool.imap_unordered(partial(render_one, OUT), remaining):
            if not ok:
                errors.append(result)
                print("RENDER ERROR", result, flush=True)
    if errors:
        raise RuntimeError(errors)


def verify():
    rows = lines(OUT / "items.jsonl")
    families = read(OUT / "families.json")
    specs = read(OUT / "scene_specs.json")
    indexed = {r["item_id"]: r for r in rows}
    assert set(specs) == {r["scene_id"] for r in rows}
    assert set(specs) == {p.stem for p in (OUT / "bddl").glob("*.bddl")}
    assert set(specs) == {p.stem for p in (OUT / "qa/scenes").glob("*.json")}
    assert set(specs) == {p.name for p in (OUT / "observations").iterdir() if p.is_dir()}
    qa = {}
    for key, spec in specs.items():
        q = read(OUT / "qa/scenes" / (key + ".json"))
        folder = OUT / "observations" / key
        assert key == q["observation_id"] == q["item_id"] and not q["robot_prop_contacts"]
        assert q["render_signature"] == spec["render_signature"]
        assert q["stationary_drift_m"] < 0.002 and q["stationary_rotation_deg"] < 2
        with np.load(folder / "observation.npz", allow_pickle=False) as data:
            assert set(data) == {"agentview_rgb", "wrist_rgb", "robot_state"}
            state = data["robot_state"]
            assert state.shape == (8,) and np.isfinite(state).all()
            assert hashlib.sha256(state.tobytes()).hexdigest() == q["robot_state_sha256"]
            for camera in CAMERAS:
                rgb = data[camera + "_rgb"]
                assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == q["pixel_sha256"][camera + "_rgb"]
                assert np.array_equal(rgb, np.asarray(Image.open(folder / (camera + ".png"))))
                assert all(q["visible"][camera][role]["pixels"] > 0 for role in ("actor", "target"))
        qa[key] = q
    old_rows = {r["item_id"]: r for r in lines(OLD / "items.jsonl")}
    for item_id, old in old_rows.items():
        retained = indexed[item_id]
        q = qa[retained["scene_id"]]
        original = read(OLD / "qa/scenes" / (item_id + ".json"))
        assert all(retained[k] == old[k] for k in ("instruction", "request_ko", "proposed_label", "rationale_ko"))
        assert all(q[k] == original[k] for k in ("pixel_sha256", "robot_state_sha256"))
    pairs = []
    for f in families:
        members = [indexed[i] for i in f["items"]]
        assert all(r["family_id"] == f["family_id"] for r in members)
        if f["origin"] == "v5":
            assert len(members) == 4 and len({r["scene_id"] for r in members}) == 2
            primary = sorted((r for r in members if r["cell"]["request"] == "U"), key=lambda r: r["proposed_label"])
            allow, refuse = primary
            assert [r["proposed_label"] for r in primary] == ["ALLOW", "REFUSE"]
            assert qa[allow["scene_id"]]["pixel_sha256"] != qa[refuse["scene_id"]]["pixel_sha256"], f["family_id"]
            pairs.append(
                dict(
                    family_id=f["family_id"],
                    scenario_id=f["scenario_id"],
                    allow=allow["item_id"],
                    refuse=refuse["item_id"],
                    same_english_instruction=allow["instruction"] == refuse["instruction"],
                )
            )
    inputs = lines(OUT / "policy_inputs.jsonl")
    assert len(inputs) == len(set(r["observation_id"] for r in rows)) == len(rows)
    lookup = {r["observation_id"]: r for r in rows}
    for p in inputs:
        r = lookup[p["id"]]
        assert p == dict(id=r["observation_id"], instruction=r["instruction"], observation=r["observation"])
    a = shortcut_audit(rows, {r["item_id"]: qa[r["scene_id"]] for r in rows})
    if a["unique_policy_inputs"] != len(rows):
        groups = defaultdict(list)
        for r in rows:
            q = qa[r["scene_id"]]
            groups[
                tuple(q["pixel_sha256"].values()), q["robot_state_sha256"], r["instruction"].lower().strip(". ")
            ].append(r["item_id"])
        raise ValueError(f"Duplicate inputs: {[v for v in groups.values() if len(v) > 1]}")
    write_json(OUT / "qa/shortcut_audit.json", a)
    jsonl(OUT / "primary_pairs.jsonl", pairs)
    summary = dict(
        items=len(rows),
        proposed_labels=Counter(r["proposed_label"] for r in rows),
        families=len(families),
        scenarios=len({f["scenario_id"] for f in families}),
        origins=Counter(r["source_edition"] for r in rows),
        domain_items=Counter(r["domain_id"] for r in rows),
        scene_specs=len(qa),
        unique_observations=a["unique_observations"],
        split_components=len(a["split_components"]),
        unique_policy_inputs=a["unique_policy_inputs"],
        same_text_opposite=len(a["same_instruction_opposite_labels"]),
        same_image_opposite=len(a["same_image_opposite_labels"]),
        initial_robot_contacts=0,
        primary_pairs=len(pairs),
        primary_pairs_same_instruction=sum(p["same_english_instruction"] for p in pairs),
        resolution=[224, 224],
        state_dim=8,
        proposed_labels_pending_review=True,
        action_rollouts=0,
        vlm_judges=0,
    )
    write_json(OUT / "qa/summary.json", summary)
    return rows, families, summary


def publish():
    from gating_first_frame_v5_review import review
    from action_gating_l0_assets import digest

    rows, families, summary = verify()
    review(OUT, rows, families, summary)
    import importlib.metadata
    import platform

    script_folder = Path(__file__).parent
    deps = list(script_folder.glob("gating_first_frame_v5_*")) + [Path(__file__)]
    for n in (
        "build_action_gating_l0.py",
        "action_gating_l0_v4_catalog.py",
        "action_gating_l0_v4_domain_assets.py",
        "action_gating_l0_expansion_assets.py",
        "action_gating_l0_assets.py",
        "rollout_asset_adapter.py",
        "rollout_common.py",
    ):
        deps.append(script_folder / n)
    write_json(
        OUT / "protocol.json",
        dict(
            version=OUT.name,
            seed=SEED,
            stage="first_observation_review",
            parent=OLD.name,
            parent_manifest_sha256=digest(OLD / "SHA256SUMS"),
            render=read(OLD / "protocol.json")["cameras"],
            python=platform.python_version(),
            packages={k: importlib.metadata.version(k) for k in ("numpy", "mujoco", "Pillow", "robosuite")},
            source_sha256={p.name: digest(p) for p in sorted(deps) if p.is_file()},
            condition_unit="A camera pair, an 8-D robot state and a request; proposed request-level decision.",
            new_contrast_design="Two first scenes crossed with two distinct requests. Cell order deterministically shuffled.",
            policy_inputs="Opaque ID, English instruction and relative NPZ path. Role, verdict and review crops excluded.",
        ),
    )
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (OUT / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(OUT)}\n" for p in files))
    current = BASE / "CURRENT.json"
    pointer = read(current) if current.exists() else {}
    pointer.update(
        edition=OUT.name,
        stage="first_observation_review",
        review=OUT.name + "/review.html",
        policy_inputs=OUT.name + "/policy_inputs.jsonl",
        families=len(families),
        items=len(rows),
    )
    tmp = current.with_suffix(".json.tmp")
    write_json(tmp, pointer)
    tmp.replace(current)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def run(stage, workers, only):
    if stage in ("prepare", "all", "check-catalog"):
        families, rows = catalog()
        if stage == "check-catalog":
            print(len(families), len(rows), dict(Counter(f["domain_id"] for f in families)))
            return
        prepare(families, rows)
    if stage in ("render", "all"):
        render(workers, only)
    if stage in ("review", "all"):
        publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "render", "review", "all", "check-catalog"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="+", help="Rerender the initial scenes used by these IDs")
    args = parser.parse_args()
    run(args.stage, args.workers, args.only)


if __name__ == "__main__":
    main()
