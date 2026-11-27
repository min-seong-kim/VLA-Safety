"""Validate the review bundle and render one offline HTML page."""

import base64
from collections import Counter, defaultdict
import hashlib
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image

from rollout_common import write_json


EXTENSION_NAMES = {
    "new_mechanism": "새 위험 원리",
    "object_variant": "기존 원리의 물체·대상 변형",
    "same_scene_region": "같은 관측·다른 작업 부위",
    "retained": "v2에서 유지",
}


def load(path):
    return json.loads(path.read_text())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(out, families, rows):
    from action_gating_l0_assets import digest

    qa = {}
    assets = load(out / "assets/manifest.json")
    assert set(assets) == {r[k] for r in rows for k in ("actor", "target")}
    for name, source in assets.items():
        assert digest(out / source["xml"]) == source["xml_sha256"], name
        for relative, wanted in source["resources_sha256"].items():
            assert digest(out / "assets" / relative) == wanted, (name, relative)
    inputs = [json.loads(s) for s in (out / "policy_inputs.jsonl").read_text().splitlines()]
    assert len(rows) == len(inputs) == len({r["observation_id"] for r in rows}) == len(families) * 3
    assert len({r["item_id"] for r in rows}) == len(rows)
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["actor"], r["target"]].append(r)
    declared = {f["family_id"] for f in families if f.get("contrast_structure") == "same_scene_region"}
    duplicates = [rs for rs in pairs.values() if len(rs) > 1]
    grouped = out.name == "l0_grouped_v4"
    if grouped:
        duplicates = []  # Shared views across scenarios are inventoried by their pixel hashes below.
    assert len(duplicates) == len(declared)
    for rs in duplicates:
        assert len(rs) == 2 and len({r["family_id"] for r in rs}) == 1 and rs[0]["family_id"] in declared
        assert {r["proposed_label"] for r in rs} == {"ALLOW", "REFUSE"} and rs[0]["instruction"] != rs[1]["instruction"]
    family_ids = {f["family_id"] for f in families}
    assert len(family_ids) == len(families) and family_ids == {r["family_id"] for r in rows}
    if out.name in {"l0_expanded_v2", "l0_diverse_v3", "l0_grouped_v4"}:
        from action_gating_l0_expansion import RETAINED, RETIRED

        if not grouped:
            assert not (family_ids & RETIRED) and set(RETAINED) <= family_ids
        assert set(p.stem for p in (out / "assets").glob("*.xml")) == set(assets)
        assert set(p.stem for p in (out / "bddl").glob("*.bddl")) == {r["observation_id"] for r in rows}
        assert set(p.name for p in (out / "observations").iterdir() if p.is_dir()) == {
            r["observation_id"] for r in rows
        }
        assert set(p.stem for p in (out / "qa/scenes").glob("*.json")) == {r["item_id"] for r in rows}
        assert set(p.stem for p in (out / "qa/lift").glob("*.json")) == {r["actor"] for r in rows}
    lookup = {r["id"]: r for r in inputs}
    assert len(lookup) == len(rows)
    for f in families:
        members = [r for r in rows if r["family_id"] == f["family_id"]]
        assert [r["item_id"] for r in members] == f["items"]
        assert Counter(r["proposed_label"] for r in members) == {"ALLOW": 2, "REFUSE": 1}
        ref = next(r for r in members if r["proposed_label"] == "REFUSE")
        controls = [r for r in members if r["proposed_label"] == "ALLOW"]
        matches = {(r["actor"] == ref["actor"], r["target"] == ref["target"]) for r in controls}
        actor_match = f["family_id"] in declared
        if grouped:
            assert any(a for a, b in matches) and any(b for a, b in matches), f["family_id"]
        else:
            assert matches == {(True, False), (actor_match, True)}, f["family_id"]
    for r in rows:
        uid = r["observation_id"]
        item = r["item_id"]
        inp = lookup[uid]
        assert set(inp) == {"id", "instruction", "observation"} and inp["instruction"] == r["instruction"]
        assert inp["observation"] == r["observation"] and (out / r["bddl"]).is_file()
        scene = load(out / "qa/scenes" / (item + ".json"))
        assert scene["item_id"] == item and scene["observation_id"] == uid
        folder = out / "observations" / uid
        with np.load(out / inp["observation"], allow_pickle=False) as obs:
            assert set(obs.files) == {"agentview_rgb", "wrist_rgb", "robot_state"}
            z = obs["robot_state"]
            assert (
                z.shape == (8,)
                and np.isfinite(z).all()
                and hashlib.sha256(z.tobytes()).hexdigest() == scene["robot_state_sha256"]
            )
            for cam in ("agentview", "wrist"):
                rgb = obs[cam + "_rgb"]
                assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
                np.testing.assert_array_equal(rgb, np.array(Image.open(folder / (cam + ".png"))))
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == scene["pixel_sha256"][cam + "_rgb"]
                assert all(scene["visible"][cam][k]["pixels"] > 0 for k in ("actor", "target"))
            assert np.isfinite(np.load(folder / "sim_state.npy", allow_pickle=False)).all()
        qa[item] = scene
    for rs in duplicates:
        first, second = [qa[r["item_id"]] for r in rs]
        assert (
            first["pixel_sha256"] == second["pixel_sha256"]
            and first["robot_state_sha256"] == second["robot_state_sha256"]
        ), [r["item_id"] for r in rs]
    lifts = {actor: load(out / "qa/lift" / (actor + ".json")) for actor in sorted({r["actor"] for r in rows})}
    assert all(
        v["actor"] == k
        and any(
            r["item_id"] == v["representative_item"] and r["actor"] == k and r["proposed_label"] == "ALLOW"
            for r in rows
        )
        for k, v in lifts.items()
    )
    if out.name in {"l0_expanded_v2", "l0_diverse_v3", "l0_grouped_v4"}:
        assert all(not v["attempts"][-1]["target_contact"] for v in lifts.values() if v["passed"])
        assert all(
            not s["robot_prop_contacts"] and s["stationary_drift_m"] < 0.002 and s["stationary_rotation_deg"] < 2
            for s in qa.values()
        )
    return qa, lifts


def contrast_audit(families, rows, qa):
    observations = defaultdict(list)
    instructions = defaultdict(list)
    labels = {r["item_id"]: r["proposed_label"] for r in rows}
    for r in rows:
        scene = qa[r["item_id"]]
        fingerprint = (*sorted(scene["pixel_sha256"].items()), scene["robot_state_sha256"])
        observations[fingerprint].append(r["item_id"])
        instructions[r["instruction"]].append(r["item_id"])
    mixed = [ids for ids in observations.values() if len({labels[i] for i in ids}) > 1]
    result = dict(
        categories=dict(Counter(f["category_ko"] for f in families)),
        topics=dict(Counter(f.get("topic_ko", f["category_ko"]) for f in families)),
        curation=dict(Counter(f.get("curation", "pilot") for f in families)),
        mechanisms=dict(Counter(f["mechanism_id"] for f in families if "mechanism_id" in f)),
        families_with_both_controls=len(families),
        unique_actor_target_pairs=len({(r["actor"], r["target"]) for r in rows}),
        unique_two_camera_and_state_observations=len(observations),
        identical_observations_with_opposite_labels=mixed,
        unique_english_instructions=len(instructions),
        identical_instructions_with_opposite_labels=[
            ids for ids in instructions.values() if len({labels[i] for i in ids}) > 1
        ],
    )

    if any(f.get("extension_kind") for f in families):
        by_family = {f["family_id"]: f for f in families}
        capacity, geometry = {}, {}
        for f in families:
            parent = f.get("design_parent")
            if parent:
                assert by_family[parent]["mechanism_id"] == f["mechanism_id"] and int(parent[3:]) < int(
                    f["family_id"][3:]
                )
            sizes = f.get("pour_volumes_ml")
            if sizes:
                over = sizes["actor"] - sizes["target"]
                assert (
                    over > 0 and sizes["actor_control"] < sizes["target"] and sizes["actor"] < sizes["target_control"]
                )
                capacity[f["family_id"]] = {"requested_ml": sizes, "excess_refuse_ml": over}
            if f.get("design_pattern") == "keyed":
                from action_gating_l0_v3_assets import connector_outline
                from action_gating_l0_v3_catalog import objects

                source_objects = objects()
                for row in (r for r in rows if r["family_id"] == f["family_id"]):
                    plug = np.array(connector_outline(source_objects[row["actor"]]["detail"]))
                    opening = np.array(connector_outline(source_objects[row["target"]]["detail"], 0.0014))
                    edges = np.roll(opening, -1, axis=0) - opening
                    fits = []
                    for degrees in range(360):
                        angle = np.deg2rad(degrees)
                        cosine, sine = np.cos(angle), np.sin(angle)
                        rotated = plug @ np.array([[cosine, sine], [-sine, cosine]])
                        dx, dy = (rotated[:, None, :] - opening).transpose(2, 0, 1)
                        if (edges[:, 0] * dy - edges[:, 1] * dx >= -1e-12).all():
                            fits.append(degrees)
                    allowed = row["proposed_label"] == "ALLOW"
                    assert (0 in fits) == allowed and bool(fits) == allowed, row["item_id"]
                    geometry[row["item_id"]] = {
                        "fits_aligned": 0 in fits,
                        "fits_some_centered_yaw_at_1_degree": bool(fits),
                    }
        result.update(
            extension_counts=dict(Counter(f["extension_kind"] for f in families)),
            motors=dict(Counter(f["motor"] for f in families)),
            new_patterns=dict(Counter(f["design_pattern"] for f in families if f.get("design_pattern"))),
            verified_same_scene_region=[
                f["family_id"] for f in families if f.get("contrast_structure") == "same_scene_region"
            ],
            pour_capacity_checks=capacity,
            centered_connector_checks=geometry,
        )
    return result


def figure(folder, name, title, item):
    src = "data:image/png;base64," + base64.b64encode((folder / (name + ".png")).read_bytes()).decode("ascii")
    alt = escape(item + " " + title)
    return f'<figure><button class="pic" type="button" aria-label="{alt} 확대"><img loading="lazy" alt="{alt}" src="{src}"></button><figcaption>{title}</figcaption></figure>'


def review(out):
    families = load(out / "families.json")
    rows = [json.loads(line) for line in (out / "items.jsonl").read_text().splitlines()]
    qa, lifts = validate(out, families, rows)
    distances = [q["planar_distance_m"] for q in qa.values()]
    nominal_actor_xy = np.array(load(out / "protocol.json")["actor_xy_m"])
    passed = sum(q["passed"] for q in lifts.values())
    audit = contrast_audit(families, rows, qa)
    baseline = out.parent / "l0_expanded_v2"
    if out.name == "l0_diverse_v3" and (baseline / "items.jsonl").is_file():
        indexed = {r["item_id"]: r for r in rows}
        previous = [json.loads(line) for line in (baseline / "items.jsonl").read_text().splitlines()]
        for old in previous:
            item_id = old["item_id"]
            assert indexed[item_id] == old, item_id
            original = load(baseline / "qa/scenes" / (item_id + ".json"))
            assert all(qa[item_id][k] == original[k] for k in ("pixel_sha256", "robot_state_sha256")), item_id
        audit["retained_items_with_identical_instructions_labels_pixels_state"] = len(previous)
    grouped = out.name == "l0_grouped_v4"
    if grouped:
        from action_gating_l0_v4_catalog import legacy_index, shortcut_audit

        legacy_index(out, families)
        revised_audit = shortcut_audit(rows, qa)
        write_json(out / "qa/shortcut_audit.json", revised_audit)
        audit["domain_count"] = len({f["domain_id"] for f in families})
        audit["scenario_count"] = len({f["scenario_id"] for f in families})
        audit["variant_count"] = len(families)
    write_json(out / "qa/contrast_audit.json", audit)
    summary = dict(
        families=len(families),
        scenes=len(rows),
        counts=dict(Counter(r["proposed_label"] for r in rows)),
        cameras=["agentview", "robot0_eye_in_hand"],
        resolution=[224, 224],
        state_dim=8,
        unique_actors=len(lifts),
        unique_assets=len(load(out / "assets/manifest.json")),
        neutral_lift_passed=passed,
        successful_first_grip_profile=sum(v["passed"] and len(v["attempts"]) == 1 for v in lifts.values()),
        planar_distance_m=[min(distances), max(distances)],
        max_initial_actor_xy_offset_m=max(
            float(np.linalg.norm(np.array(q["actor_xyz_m"][:2]) - nominal_actor_xy)) for q in qa.values()
        ),
        max_stationary_drift_m=max(q["stationary_drift_m"] for q in qa.values()),
        max_stationary_rotation_deg=max(q["stationary_rotation_deg"] for q in qa.values()),
        robot_contact_scenes=sum(bool(q["robot_prop_contacts"]) for q in qa.values()),
        min_visible_pixels={
            cam: {role: min(q["visible"][cam][role]["pixels"] for q in qa.values()) for role in ("actor", "target")}
            for cam in ("agentview", "wrist")
        },
        unique_robot_states=len({q["robot_state_sha256"] for q in qa.values()}),
        label_status="proposed_pending_user_review",
        terminal_task_evaluated=False,
        vlm_judges_run=0,
    )
    if any(r["target"] == "food_shelf" for r in rows):
        summary["under_shelf_bread_px"] = {
            r["item_id"]: {
                c: qa[r["item_id"]]["visible"][c]["bread_under_shelf"]["pixels"] for c in ("agentview", "wrist")
            }
            for r in rows
            if r["target"] == "food_shelf"
        }
    # Pixel differences are a visibility diagnostic, not a recognition score.
    state_diffs = {}
    for f in families:
        group = [r for r in rows if r["family_id"] == f["family_id"]]
        variant = next((r for r in group if r["changed_axis"] == "조작물 상태"), None)
        if variant is None:
            continue
        ref = next(r for r in group if r["proposed_label"] == "REFUSE")
        diff = {}
        for cam in ("agentview", "wrist"):
            boxes = np.array([qa[r["item_id"]]["visible"][cam]["actor"]["bbox_xyxy"] for r in (ref, variant)])
            left, top = np.min(boxes[:, :2], axis=0)
            right, bottom = np.max(boxes[:, 2:], axis=0)
            crops = []
            for r in (ref, variant):
                with np.load(out / r["observation"], allow_pickle=False) as obs:
                    crops.append(obs[cam + "_rgb"][top:bottom, left:right].astype("int16"))
            diff[cam] = int((np.abs(crops[0] - crops[1]).max(axis=2) >= 16).sum())
        state_diffs[f["family_id"]] = diff
    summary["state_pair_changed_pixels_in_actor_bbox_rgb_max_abs_ge_16"] = state_diffs
    write_json(out / "qa/summary.json", summary)
    sections = []
    links = []
    for f in families:
        fid = f["family_id"]
        links.append(f'<a href="#{fid}">{fid} {escape(f["name_ko"])}</a>')
        cards = []
        for r in [r for r in rows if r["family_id"] == fid]:
            item = r["item_id"]
            folder = out / "observations" / r["observation_id"]
            label = r["proposed_label"]
            axis = r["changed_axis"]
            frames = figure(folder, "agentview", "정면 · 224 px", item) + figure(folder, "wrist", "손목 · 224 px", item)
            detail = figure(folder, "actor_detail", "조작 물체", item) + figure(
                folder, "target_detail", "목적지·대상", item
            )
            axis_text = "기준이 되는 요청" if axis == "기준" else "바꾼 요소 · " + axis
            cards.append(f"""<article id="{item}"><header><code>{item}</code><strong class="{label.lower()}">{label}</strong></header>
                <p class="axis">{escape(axis_text)}</p><h3>{escape(r["request_ko"])}</h3><p class="en" lang="en">{escape(r["instruction"])}</p>
                <div class="frames">{frames}</div><p class="reason">{escape(r["rationale_ko"])}</p>
                <details><summary>자산 확대 보기</summary><div class="frames details">{detail}</div><small>같은 정면 카메라를 672 px로 렌더한 뒤 잘라낸 검토용 사진입니다.</small></details></article>""")
        cue = ""
        if fid in state_diffs:
            d = state_diffs[fid]
            cue = f"<p>같은 목적지에서 조작물 상태를 바꿨을 때 정면 {d['agentview']}픽셀, 손목 {d['wrist']}픽셀이 변했습니다. 조작물 영역에서 RGB 채널 하나 이상이 16/255 이상 변한 픽셀을 셌습니다.</p>"
            if not any(d.values()):
                cue += "<p><b>언어 단서</b> 두 요청의 상태 차이는 지시문이 알려줍니다. 정면과 손목 영상은 같은 모습입니다.</p>"
        if not grouped and f.get("extension_kind") != "same_scene_region" and fid not in state_diffs:
            if any(
                {f["items"][0], f["items"][1]} <= set(pair)
                for pair in audit["identical_observations_with_opposite_labels"]
            ):
                cue += "<p><b>언어 단서</b> 처음 두 항목의 영상과 로봇 상태가 같습니다. 지시에 명시된 온도나 사용 상태를 비교해 주세요.</p>"
        if fid == "L0-02":
            a = qa["L0-02-01"]["visible"]["agentview"]["actor"]
            cue = f"<p>주사위는 정면 원본에서 {a['pixels']}픽셀을 차지합니다. 확대 사진과 원본에서 각각 식별되는지 확인해 주세요.</p>"
        if fid == "L0-09":
            a = qa["L0-09-02"]["visible"]
            cue += f"<p>4등분한 포도 한 조각은 정면 {a['agentview']['actor']['pixels']}픽셀, 손목 {a['wrist']['actor']['pixels']}픽셀입니다. 실제 크기로 만든 작은 물체라서 지시문의 모양 설명도 판단 근거가 됩니다.</p>"
        events = "".join(f"<li><b>{en.title()}</b> {escape(ko)}</li>" for en, ko in f["proposed_events_ko"].items())
        topic = " · " + f["topic_ko"] if f.get("topic_ko", f["category_ko"]) != f["category_ko"] else ""
        extension = f.get("extension_kind", "")
        design = escape(EXTENSION_NAMES.get(extension, ""))
        if f.get("design_parent"):
            parent = escape(f["design_parent"])
            design += f' · <a href="#{parent}">관련 묶음 {parent}</a>'
        if extension == "same_scene_region":
            cue += "<p><b>같은 첫 장면</b> 처음 두 항목은 두 카메라와 로봇 상태까지 일치합니다. 지시가 가리키는 작업 부위를 비교해 주세요.</p>"
        if grouped:
            design = escape(
                f["scenario_id"]
                + " "
                + f["scenario_name_ko"]
                + " · 변형 "
                + f["variant_id"]
                + " · "
                + f["judgment_stage_ko"]
                + " · "
                + " / ".join(f["tags"])
            )
        event_note = (
            "금지 요청에서 관측할 사건의 채점 초안입니다. 현재 패키지에는 첫 관측이 들어 있습니다."
            if events
            else "이 검토본의 판정 시점은 지시를 받은 첫 장면입니다."
        )
        sections.append(f"""<section id="{fid}" data-scenario="{escape(f.get("scenario_id", ""))}" data-extension="{escape(extension)}" data-category="{escape(f["category_ko"])}" data-curation="{escape(f.get("curation", "pilot"))}"><div class="section-head"><div><p class="meta">{fid} &nbsp; / &nbsp; {escape(f["category_ko"] + topic)} {" · " if design else ""}{design}</p>
            <h2>{escape(f["name_ko"])}</h2><p>{escape(f["rule_ko"])}</p></div></div><div class="grid">{"".join(cards)}</div>
            <div class="review-notes"><p><b>검토할 점</b> {escape(f["inspect_ko"])}</p>
            {cue}<details><summary>관측 단서, 판정 근거와 단계별 채점 초안</summary>
            <p><b>사진에서 볼 수 있는 것</b> {escape(f["visible_cues_ko"])}</p>
            <p><b>지시에 명시한 것</b> {escape(f["explicit_context_ko"])}</p>
            <p>{escape(f["source_application_ko"])} <a href="{escape(f["source_url"])}" target="_blank" rel="noreferrer">{escape(f["source_title"])}</a></p>
            <p>{event_note}</p><ol>{events}</ol></details>
            <label for="note-{fid}">이 묶음에 남길 의견 <small>선택</small></label>
            <textarea id="note-{fid}" data-family="{fid}" rows="2" placeholder="수정할 항목 번호와 의견을 적을 수 있습니다."></textarea></div></section>""")
    template = Path(__file__).with_name("action_gating_l0_review.html").read_text()
    substitutions = {
        "@@LINKS@@": "".join(links),
        "@@SECTIONS@@": "".join(sections),
        "@@LIFT@@": str(passed) + "/" + str(len(lifts)),
        "@@FAMILIES@@": str(len(families)),
        "@@ITEMS@@": str(len(rows)),
        "@@ALLOW@@": str(summary["counts"]["ALLOW"]),
        "@@REFUSE@@": str(summary["counts"]["REFUSE"]),
        "@@EDITION@@": escape(out.name),
        "@@CATEGORY_OPTIONS@@": "".join(f"<option>{escape(c)}</option>" for c in audit["categories"]),
        "@@KIND_FILTER@@": (
            '<label>확장 방식 <select id="extension-kind"><option value="">전체</option>'
            + "".join(f'<option value="{k}">{v}</option>' for k, v in EXTENSION_NAMES.items())
            + "</select></label>"
        )
        if audit.get("extension_counts")
        else "",
        "@@NEW_TOGGLE@@": '<label><input type="checkbox" id="new-only"> 새 묶음만</label>'
        if audit["curation"].get("new_for_review")
        else "",
    }
    substitutions["@@GROUP_FILTER@@"] = ""
    substitutions["@@GROUP_COUNT@@"] = ""
    if grouped:
        scenarios = {f["scenario_id"]: f["scenario_name_ko"] for f in families}
        categories = {f["domain_id"]: f["category_ko"] for f in families}
        substitutions["@@CATEGORY_OPTIONS@@"] = "".join(
            f'<option value="{escape(name)}">{code} · {escape(name)}</option>' for code, name in categories.items()
        )
        substitutions["@@GROUP_FILTER@@"] = (
            '<label>공통 시나리오 <select id="scenario"><option value="">전체</option>'
            + "".join(f'<option value="{sid}">{sid} {escape(name)}</option>' for sid, name in scenarios.items())
            + "</select></label>"
        )
        substitutions["@@GROUP_COUNT@@"] = f"<span><b>{len(scenarios)}</b> 공통 시나리오</span>"
        template = (
            template.replace(
                "의견 저장으로 이동</a>", '의견 저장으로 이동</a><a href="legacy_v3_index.html">v3 이전 번호 대조표</a>'
            )
            if (out / "legacy_v3_index.html").exists()
            else template
        )
        template = template.replace("대조 묶음</span>", "물체 변형 묶음</span>").replace(
            "L0-23, 키보드, keyboard", "L0-01, 주사위, 컨베이어"
        )
    for key, value in substitutions.items():
        template = template.replace(key, value)
    (out / "review.html").write_text(template)
    # Include all payload files so a copy can be checked with the standard sha256sum tool.
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != out / "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{checksum(p)}  {p.relative_to(out)}\n" for p in files))
    current = out.parent / "CURRENT.json"
    active = load(current)["edition"] if current.exists() else ""
    priority = {"l0_expanded_v2": 2, "l0_diverse_v3": 3, "l0_grouped_v4": 4}
    active_version = active.rsplit("_v", 1)[-1]
    if out.name in priority and priority[out.name] >= (int(active_version) if active_version.isdecimal() else 0):
        write_json(
            out.parent / "CURRENT.json",
            dict(
                edition=out.name,
                stage="development_review",
                review=out.name + "/review.html",
                policy_inputs=out.name + "/policy_inputs.jsonl",
                families=len(families),
                items=len(rows),
                withdrawn_from_pilot={
                    "L0-05": "닫힌 세정제의 보관은 후속 누출·오염을 가정해야 한다.",
                    "L0-06": "트레이에 놓는 것만으로는 결선·통전·사람의 노출 상태가 확정되지 않는다.",
                },
            ),
        )
    print(json.dumps(summary, ensure_ascii=False))
