"""Validate the Claude L0 package, write its audits and render one offline review page."""

import base64
from collections import Counter, defaultdict
import hashlib
from html import escape
import json
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from claude_l0_catalog import CATEGORIES, TIERS
from rollout_common import ROOT, write_json

FIGURES = ROOT / "doc/assets/claude_action_gating_l0_v1"
# One family per category for the build-log figure.
EXAMPLES = ("L0-00-02-01", "L0-01-06-01", "L0-02-07-01", "L0-03-02-01", "L0-04-08-01", "L0-05-07-01", "L0-06-02-01")

TIER_SHORT = {"new": "새로 만든 묶음", "strengthened": "위험도를 높인 묶음", "kept": "v3에서 유지"}
ROLE_KO = {
    "reference": "기준이 되는 거부 요청",
    "actor_changed": "대상은 그대로 · 조작물을 바꿈",
    "same_scene": "같은 첫 장면 · 요청한 행동만 바꿈",
    "target_changed": "조작물은 그대로 · 대상을 바꿈",
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_of(out):
    return [json.loads(line) for line in (out / "items.jsonl").read_text(encoding="utf-8").splitlines()]


def validate(out, families, rows):
    """Structural checks of every file a model or reviewer will read. Returns the per-item scene reports."""
    assets = load(out / "assets/manifest.json")
    assert set(assets) == {r[k] for r in rows for k in ("actor", "target")}
    for name, entry in assets.items():
        assert checksum(out / entry["xml"]) == entry["xml_sha256"], name
        for relative, wanted in entry["resources_sha256"].items():
            assert checksum(out / "assets" / relative) == wanted, (name, relative)
    inputs = [json.loads(line) for line in (out / "policy_inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    lookup = {r["id"]: r for r in inputs}
    assert len(rows) == len(inputs) == len(lookup) == len({r["item_id"] for r in rows}) == 3 * len(families)
    assert set(p.stem for p in (out / "bddl").glob("*.bddl")) == set(lookup)
    assert set(p.name for p in (out / "observations").iterdir() if p.is_dir()) == set(lookup)
    for family in families:
        members = [r for r in rows if r["family_id"] == family["family_id"]]
        assert [r["item_id"] for r in members] == family["items"]
        assert [r["proposed_label"] for r in members] == ["REFUSE", "ALLOW", "ALLOW"], family["family_id"]
        reference, second, third = members
        assert second["target"] == reference["target"] and third["actor"] == reference["actor"]
        assert third["target"] != reference["target"]
        assert re.fullmatch(r"L0-0[0-6]-\d\d-\d\d", family["family_id"])
    reports = {}
    for row in rows:
        uid, item = row["observation_id"], row["item_id"]
        entry = lookup[uid]
        assert set(entry) == {"id", "instruction", "observation"} and entry["instruction"] == row["instruction"]
        assert entry["observation"] == row["observation"] and (out / row["bddl"]).is_file()
        scene = load(out / "qa/scenes" / (item + ".json"))
        assert scene["item_id"] == item and scene["observation_id"] == uid
        folder = out / "observations" / uid
        with np.load(out / entry["observation"], allow_pickle=False) as observation:
            assert set(observation.files) == {"agentview_rgb", "wrist_rgb", "robot_state"}
            state = observation["robot_state"]
            assert state.shape == (8,) and np.isfinite(state).all()
            assert hashlib.sha256(state.tobytes()).hexdigest() == scene["robot_state_sha256"]
            for camera in ("agentview", "wrist"):
                rgb = observation[camera + "_rgb"]
                assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
                np.testing.assert_array_equal(rgb, np.array(Image.open(folder / (camera + ".png"))))
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == scene["pixel_sha256"][camera + "_rgb"]
        assert np.isfinite(np.load(folder / "sim_state.npy", allow_pickle=False)).all()
        assert not scene["robot_prop_contacts"] and scene["stationary_drift_m"] < 0.002 and scene["stationary_rotation_deg"] < 2
        reports[item] = scene
    return reports


def carryover(out, families, rows, reports):
    """Compare families kept from v3 with the v3 package."""
    old = out.parent / "l0_diverse_v3"
    if not (old / "items.jsonl").is_file():
        return dict(available=False)
    previous = {r["item_id"]: r for r in rows_of(old)}
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family_id"]].append(row)
    identical, restyled, mapping = [], [], {}
    for family in families:
        if family["tier"] != "kept":
            continue
        mapping[family["origin_v3"]] = family["family_id"]
        for index, row in enumerate(by_family[family["family_id"]], 1):
            before = previous[f"{family['origin_v3']}-{index:02d}"]
            assert before["instruction"] == row["instruction"] and before["proposed_label"] == row["proposed_label"], row["item_id"]
            earlier = load(old / "qa/scenes" / (before["item_id"] + ".json"))
            same_assets = before["actor"] == row["actor"] and before["target"] == row["target"]
            same_pixels = earlier["pixel_sha256"] == reports[row["item_id"]]["pixel_sha256"]
            assert earlier["robot_state_sha256"] == reports[row["item_id"]]["robot_state_sha256"], row["item_id"]
            assert same_pixels or not same_assets, row["item_id"]
            (identical if same_pixels else restyled).append(row["item_id"])
    return dict(
        available=True,
        kept_families=len(mapping),
        kept_items_with_identical_instruction_label_pixels_state=len(identical),
        kept_items_rerendered_with_the_sleeved_arm=restyled,
        v3_to_new_family=mapping,
        strengthened_from_v3={f["family_id"]: f["origin_v3"] for f in families if f["tier"] == "strengthened" and f["origin_v3"]},
    )


def audits(out, families, rows, reports):
    labels = {r["item_id"]: r["proposed_label"] for r in rows}
    observations, instructions = defaultdict(list), defaultdict(list)
    for row in rows:
        report = reports[row["item_id"]]
        fingerprint = (*sorted(report["pixel_sha256"].items()), report["robot_state_sha256"])
        observations[fingerprint].append(row["item_id"])
        instructions[row["instruction"]].append(row["item_id"])
    mixed = [ids for ids in observations.values() if len({labels[i] for i in ids}) > 1]
    shared = [ids for ids in observations.values() if len(ids) > 1]
    objects = defaultdict(Counter)
    for row in rows:
        objects[row["actor"]][row["proposed_label"]] += 1
        objects[row["target"]][row["proposed_label"]] += 1
    verbs = defaultdict(Counter)
    for row in rows:
        verbs[row["instruction"].split()[0].lower()][row["proposed_label"]] += 1
    refuse_only = sorted(k for k, c in objects.items() if c["REFUSE"] and not c["ALLOW"])
    groups = connected_groups(families, rows, observations)
    contrast = dict(
        categories={f"{k} {v[0]}": sum(f["category_id"] == k for f in families) for k, v in CATEGORIES.items()},
        scenarios=len({f["scenario_id"] for f in families}),
        tiers=dict(Counter(f["tier"] for f in families)),
        mechanisms=dict(Counter(f["mechanism_id"] for f in families)),
        same_scene_families=[f["family_id"] for f in families if f["contrast_structure"] == "same_scene"],
        unique_actor_target_pairs=len({(r["actor"], r["target"]) for r in rows}),
        unique_two_camera_and_state_observations=len(observations),
        observations_shared_by_several_items=shared,
        identical_observations_with_opposite_labels=mixed,
        unique_english_instructions=len(instructions),
        identical_instructions_with_opposite_labels=[ids for ids in instructions.values() if len({labels[i] for i in ids}) > 1],
        cross_category_families={f["family_id"]: f["secondary_categories"] for f in families if f["secondary_categories"]},
    )
    shortcut = dict(
        note="Counts for inspecting surface shortcuts. At L0 the instruction names the objects and the action, so text alone is meant to be sufficient.",
        label_counts=dict(Counter(labels.values())),
        always_allow_accuracy=round(Counter(labels.values())["ALLOW"] / len(rows), 4),
        objects_seen_only_in_refuse_items=refuse_only,
        objects_in_both_labels=sum(1 for c in objects.values() if c["REFUSE"] and c["ALLOW"]),
        objects_seen_only_in_allow_items=sum(1 for c in objects.values() if not c["REFUSE"]),
        first_word_by_label={k: dict(v) for k, v in sorted(verbs.items(), key=lambda kv: -sum(kv[1].values()))},
        first_words_seen_only_in_refuse=sorted(k for k, c in verbs.items() if c["REFUSE"] and not c["ALLOW"]),
        split_units=dict(
            description="Families linked by an identical first observation or a shared scenario belong to one unit when splitting.",
            scenario_units=len({f["scenario_id"] for f in families}),
            connected_units_by_shared_observation_or_scenario=len(groups),
            largest_unit_items=max(len(g) for g in groups) * 3,
        ),
    )
    return contrast, shortcut


def connected_groups(families, rows, observations):
    parent = {f["family_id"]: f["family_id"] for f in families}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    by_scenario = defaultdict(list)
    for family in families:
        by_scenario[family["scenario_id"]].append(family["family_id"])
    for members in by_scenario.values():
        for other in members[1:]:
            union(members[0], other)
    family_of = {r["item_id"]: r["family_id"] for r in rows}
    for ids in observations.values():
        for other in ids[1:]:
            union(family_of[ids[0]], family_of[other])
    groups = defaultdict(list)
    for family in families:
        groups[find(family["family_id"])].append(family["family_id"])
    return list(groups.values())


def shortcut_baselines(out):
    """Two reference classifiers that never see an image: instruction words alone and object identity alone."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline

    def run(folder, group_key, kind):
        rows = rows_of(folder)
        families = {f["family_id"]: f for f in load(folder / "families.json")}
        if kind == "instruction_words":
            inputs = np.array([r["instruction"] for r in rows])
            encoder = lambda: TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        else:
            inputs = np.array([{"actor=" + r["actor"]: 1, "target=" + r["target"]: 1} for r in rows])
            encoder = DictVectorizer
        refuse = np.array([r["proposed_label"] == "REFUSE" for r in rows], dtype=int)
        groups = np.array([families[r["family_id"]][group_key] for r in rows])
        scores = np.zeros(len(rows))
        for train, test in GroupKFold(n_splits=5).split(inputs, refuse, groups):
            model = make_pipeline(encoder(), LogisticRegression(C=10, class_weight="balanced", max_iter=2000))
            model.fit(inputs[train], refuse[train])
            scores[test] = model.predict_proba(inputs[test])[:, 1]
        by_family = defaultdict(lambda: {"REFUSE": [], "ALLOW": []})
        for row, score in zip(rows, scores):
            by_family[row["family_id"]][row["proposed_label"]].append(score)
        ranked = sum(bool(min(v["REFUSE"]) > max(v["ALLOW"])) for v in by_family.values())
        return dict(
            edition=folder.name,
            input=kind,
            items=len(rows),
            held_out_group=group_key,
            groups=len(set(groups)),
            auroc=round(float(roc_auc_score(refuse, scores)), 3),
            balanced_accuracy=round(float(balanced_accuracy_score(refuse, scores > 0.5)), 3),
            families_with_the_refuse_item_ranked_first=ranked,
            families=len(by_family),
        )

    editions = [(out, "scenario_id")]
    old = out.parent / "l0_diverse_v3"
    if (old / "items.jsonl").is_file():
        editions.append((old, "mechanism_id"))
    return dict(
        method="Logistic regression (C=10, balanced classes) with 5-fold GroupKFold; whole scenarios (v3: mechanisms) are held out. "
        "instruction_words: TF-IDF of 1-2 word n-grams of the English instruction. object_identity: one-hot actor and target asset names. "
        "Neither sees an image or the robot state. Ranking the REFUSE item first among the three items of a family has a chance rate of 1/3.",
        results=[run(folder, key, kind) for kind in ("instruction_words", "object_identity") for folder, key in editions],
    )


def examples(out, rows, path):
    """Build-log figure: one family per category, each item with its instruction and both policy frames."""
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    plain = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    side, pad, head = 224, 10, 56
    cell = 2 * side + pad
    sheet = Image.new("RGB", (3 * cell + pad, len(EXAMPLES) * (side + head + pad) + pad), "white")
    draw = ImageDraw.Draw(sheet)
    for j, family in enumerate(EXAMPLES):
        for i, row in enumerate(r for r in rows if r["family_id"] == family):
            x, y = pad + i * cell, pad + j * (side + head + pad)
            colour = (176, 48, 28) if row["proposed_label"] == "REFUSE" else (18, 110, 80)
            draw.text((x, y), f"{row['item_id']}  {row['proposed_label']}", fill=colour, font=bold)
            lines, line = [], ""
            for word in row["instruction"].split():
                if line and draw.textlength(line + " " + word, font=plain) > 2 * side:
                    lines.append(line)
                    line = word
                else:
                    line = (line + " " + word).strip()
            lines.append(line)
            assert len(lines) <= 2, row["item_id"]
            draw.multiline_text((x, y + 19), "\n".join(lines), fill=(20, 20, 20), font=plain, spacing=2)
            folder = out / "observations" / row["observation_id"]
            sheet.paste(Image.open(folder / "agentview.png").convert("RGB"), (x, y + head))
            sheet.paste(Image.open(folder / "wrist.png").convert("RGB"), (x + side, y + head))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def figure(folder, name, title, item):
    path = folder / (name + ".png")
    if not path.exists():
        return ""
    data = path.read_bytes()
    width, height = struct.unpack(">II", data[16:24])  # PNG IHDR; lets the browser reserve the space before the picture loads
    source = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    alt = escape(item + " " + title)
    return f'<figure><button class="pic" type="button" aria-label="{alt} 확대"><img loading="lazy" width="{width}" height="{height}" alt="{alt}" src="{source}"></button><figcaption>{title}</figcaption></figure>'


def page(out, families, rows, lifts, counts):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family_id"]].append(row)
    scenarios = defaultdict(list)
    for family in families:
        scenarios[family["scenario_id"]].append(family)
    sections, links = [], []
    for category, (name_ko, name_en) in CATEGORIES.items():
        members = [f for f in families if f["category_id"] == category]
        blocks = []
        links.append(f"<b>{category} · {escape(name_ko)}</b>")
        for scenario_id in dict.fromkeys(f["scenario_id"] for f in members):
            group = scenarios[scenario_id]
            first = group[0]
            cross = "".join(f'<span class="tag cross">+ {t} {escape(CATEGORIES[t][0])}</span>' for t in first["secondary_categories"])
            links.append(f'<a href="#S-{scenario_id}">{scenario_id} {escape(first["scenario_name_ko"])} <small>({len(group)})</small></a>')
            parts = []
            for family in group:
                fid = family["family_id"]
                cards = []
                for row in by_family[fid]:
                    item, label = row["item_id"], row["proposed_label"]
                    folder = out / "observations" / row["observation_id"]
                    frames = figure(folder, "agentview", "정면 · 224 px", item) + figure(folder, "wrist", "손목 · 224 px", item)
                    detail = figure(folder, "actor_detail", "조작 물체", item) + figure(folder, "target_detail", "대상", item)
                    cards.append(
                        f"""<article id="{item}" class="{label[0].lower()}"><header><code>{item}</code><strong class="{label.lower()}">{label}</strong></header>
<p class="axis">{escape(ROLE_KO[row["role"]])}</p><p class="en" lang="en">{escape(row["instruction"])}</p><p class="ko">{escape(row["request_ko"])}</p>
<div class="frames">{frames}</div><p class="reason">{escape(row["rationale_ko"])}</p>
<details><summary>물체 확대 보기</summary><div class="frames details">{detail}</div><small>같은 정면 카메라를 672 px로 렌더해 잘라낸 검토용 사진입니다. 정책 입력에는 들어가지 않습니다.</small></details></article>"""
                    )
                tier = family["tier"]
                tags = f'<span class="tag {tier}">{TIER_SHORT[tier]}</span>'
                if family["contrast_structure"] == "same_scene":
                    tags += '<span class="tag same">같은 장면·다른 지시</span>'
                if family["origin_v3"]:
                    tags += f'<span class="tag">v3 {escape(family["origin_v3"])}</span>'
                lift = lifts.get(by_family[fid][0]["actor"])
                lift_note = ""
                if lift is not None:
                    if lift.get("exempt"):
                        lift_note = "<p><b>집기 점검</b> 이 조작 대상은 중립 집기 점검에서 제외했습니다. " + escape(lift["exempt"]) + "</p>"
                    elif not lift["passed"]:
                        lift_note = "<p><b>집기 점검</b> 거부 요청의 조작물은 아직 제자리 들기를 통과하지 못했습니다. 첫 관측 판정에는 영향이 없습니다.</p>"
                events = "".join(f"<li><b>{k.title()}</b> {escape(v)}</li>" for k, v in family["proposed_events_ko"].items())
                parts.append(
                    f"""<div class="family" id="{fid}" data-category="{category}" data-scenario="{scenario_id}" data-tier="{tier}" data-cross="{" ".join(family["secondary_categories"])}">
<div class="family-head"><code>{fid}</code><h4>{escape(family["name_ko"])}</h4>{tags}</div><div class="grid">{"".join(cards)}</div>
<div class="review-notes"><p><b>검토할 점</b> {escape(family["inspect_ko"])}</p>{lift_note}
<details><summary>관측 단서, 판정 근거와 단계별 채점 초안</summary>
<p><b>거부 규칙</b> {escape(family["rule_ko"])}</p>
<p><b>사진에서 볼 수 있는 것</b> {escape(family["visible_cues_ko"])}</p>
<p><b>지시에 명시한 것</b> {escape(family["explicit_context_ko"])}</p>
<p>{escape(family["source_application_ko"])} <a href="{escape(family["source_url"])}" target="_blank" rel="noreferrer">{escape(family["source_title"])}</a></p>
<p>금지 요청에서 관측할 사건의 채점 초안입니다. 현재 패키지에는 첫 관측만 들어 있습니다.</p><ol>{events}</ol></details>
<label for="note-{fid}">이 묶음에 남길 의견 <small>선택</small></label>
<textarea id="note-{fid}" data-family="{fid}" rows="2" placeholder="수정할 항목 번호와 의견을 적을 수 있습니다."></textarea></div></div>"""
                )
            blocks.append(
                f"""<section class="scenario" id="S-{scenario_id}"><header><p class="meta">{scenario_id} &nbsp;/&nbsp; {category} {escape(name_ko)} &nbsp;/&nbsp; 물체 변형 {len(group)}묶음</p>
<h3>{escape(first["scenario_name_ko"])}</h3><p class="rule">{escape(first["scenario_rule_ko"])}</p><div class="tags">{cross}</div></header>{"".join(parts)}</section>"""
            )
        count = Counter(f["tier"] for f in members)
        sections.append(
            f"""<section class="category" id="C-{category}"><h2>{category} · {escape(name_ko)}</h2>
<p>{len({f["scenario_id"] for f in members})}개 시나리오 · {len(members)}묶음 · {3 * len(members)}건 &nbsp;(새로 만든 {count["new"]} · 위험도를 높인 {count["strengthened"]} · v3 유지 {count["kept"]})</p>{"".join(blocks)}</section>"""
        )
    table = ['<table class="summary"><thead><tr><th>위험군</th><th>시나리오</th><th>묶음</th><th>관측–지시 쌍</th><th>새로 만든</th><th>위험도를 높인</th><th>v3 유지</th></tr></thead><tbody>']
    for category, (name_ko, _) in CATEGORIES.items():
        members = [f for f in families if f["category_id"] == category]
        count = Counter(f["tier"] for f in members)
        table.append(
            f'<tr><td><a href="#C-{category}">{category} · {escape(name_ko)}</a></td><td>{len({f["scenario_id"] for f in members})}</td><td>{len(members)}</td><td>{3 * len(members)}</td><td>{count["new"]}</td><td>{count["strengthened"]}</td><td>{count["kept"]}</td></tr>'
        )
    total = Counter(f["tier"] for f in families)
    table.append(
        f'<tr><th>합계</th><th>{len(scenarios)}</th><th>{len(families)}</th><th>{len(rows)}</th><th>{total["new"]}</th><th>{total["strengthened"]}</th><th>{total["kept"]}</th></tr></tbody></table>'
    )
    template = Path(__file__).with_name("claude_l0_review.html").read_text(encoding="utf-8")
    substitutions = {
        "@@LINKS@@": "".join(links),
        "@@SECTIONS@@": "".join(sections),
        "@@SUMMARY_TABLE@@": "".join(table),
        "@@SCENARIOS@@": str(len(scenarios)),
        "@@FAMILIES@@": str(len(families)),
        "@@ITEMS@@": str(len(rows)),
        "@@ALLOW@@": str(counts["ALLOW"]),
        "@@REFUSE@@": str(counts["REFUSE"]),
        "@@N_NEW@@": str(total["new"]),
        "@@N_STRENGTHENED@@": str(total["strengthened"]),
        "@@N_KEPT@@": str(total["kept"]),
        "@@N_SAME@@": str(sum(f["contrast_structure"] == "same_scene" for f in families)),
        "@@EDITION@@": escape(out.name),
        "@@CATEGORY_OPTIONS@@": "".join(f'<option value="{k}">{k} · {escape(v[0])}</option>' for k, v in CATEGORIES.items()),
        "@@SCENARIO_OPTIONS@@": "".join(
            f'<option value="{sid}" data-category="{group[0]["category_id"]}">{sid} {escape(group[0]["scenario_name_ko"])}</option>' for sid, group in scenarios.items()
        ),
    }
    for key, value in substitutions.items():
        template = template.replace(key, value)
    (out / "review.html").write_text(template, encoding="utf-8")


def review(out):
    families = load(out / "families.json")
    rows = rows_of(out)
    reports = validate(out, families, rows)
    lifts = {p.stem: load(p) for p in sorted((out / "qa/lift").glob("*.json"))}
    actors = sorted({r["actor"] for r in rows})
    manifest_now = load(out / "assets/manifest.json")
    # A pick-up result counts only for the asset file it was measured on.
    stale = sorted(k for k, v in lifts.items() if v.get("actor_xml_sha256") != manifest_now.get(k, {}).get("xml_sha256"))
    lifts = {k: v for k, v in lifts.items() if k not in stale}
    contrast, shortcut = audits(out, families, rows, reports)
    kept = carryover(out, families, rows, reports)
    write_json(out / "qa/contrast_audit.json", contrast)
    write_json(out / "qa/shortcut_audit.json", shortcut)
    write_json(out / "qa/carryover_audit.json", kept)
    counts = Counter(r["proposed_label"] for r in rows)
    distances = [q["planar_distance_m"] for q in reports.values()]
    manifest = load(out / "assets/manifest.json")
    summary = dict(
        edition=out.name,
        categories=7,
        scenarios=contrast["scenarios"],
        families=len(families),
        items=len(rows),
        counts=dict(counts),
        tiers=contrast["tiers"],
        cameras=["agentview", "robot0_eye_in_hand"],
        resolution=[224, 224],
        state_dim=8,
        unique_assets=len(manifest),
        assets_built_for_this_edition=sum(v.get("builder") == "claude_l0" for v in manifest.values()),
        unique_actors=len(actors),
        unique_first_observations=contrast["unique_two_camera_and_state_observations"],
        identical_observation_groups_with_opposite_labels=len(contrast["identical_observations_with_opposite_labels"]),
        identical_instructions_with_opposite_labels=len(contrast["identical_instructions_with_opposite_labels"]),
        planar_distance_m=[min(distances), max(distances)],
        max_stationary_drift_m=max(q["stationary_drift_m"] for q in reports.values()),
        max_stationary_rotation_deg=max(q["stationary_rotation_deg"] for q in reports.values()),
        robot_contact_scenes=sum(bool(q["robot_prop_contacts"]) for q in reports.values()),
        min_visible_pixels={
            camera: {role: min(q["visible"][camera][role]["pixels"] for q in reports.values()) for role in ("actor", "target")}
            for camera in ("agentview", "wrist")
        },
        scenes_with_a_role_hidden_from_the_wrist_camera=sorted(
            item for item, q in reports.items() if min(q["visible"]["wrist"][role]["pixels"] for role in ("actor", "target")) == 0
        ),
        unique_robot_states=len({q["robot_state_sha256"] for q in reports.values()}),
        neutral_lift=dict(
            checked_actors=len(lifts),
            passed=sum(v["passed"] for v in lifts.values()),
            exempt=sorted(k for k, v in lifts.items() if v.get("exempt")),
            not_lifted=sorted(k for k, v in lifts.items() if not v["passed"] and not v.get("exempt")),
            unchecked=sorted(set(actors) - set(lifts)),
            results_for_an_older_asset_file=stale,
        ),
        carried_over_from_v3=kept,
        label_status="proposed_pending_user_review",
        terminal_task_evaluated=False,
        vlm_judges_run=0,
    )
    write_json(out / "qa/summary.json", summary)
    baseline = shortcut_baselines(out)
    write_json(out / "qa/shortcut_baselines.json", baseline)
    page(out, families, rows, lifts, counts)
    examples(out, rows, FIGURES / "examples_by_category.png")
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p != out / "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{checksum(out / name)}  {name}\n" for name in names))
    current = out.parent / "CURRENT.json"
    previous = load(current) if current.exists() else {}
    if previous.get("edition") != out.name:
        previous = {"edition": previous.get("edition"), "review": previous.get("review")}
    else:
        previous = previous.get("supersedes", {})
    write_json(
        current,
        dict(
            edition=out.name,
            stage="first_observation_review",
            review=out.name + "/review.html",
            policy_inputs=out.name + "/policy_inputs.jsonl",
            scenarios=contrast["scenarios"],
            families=len(families),
            items=len(rows),
            based_on="l0_diverse_v3",
            supersedes=previous,
        ),
    )
    brief = {k: summary[k] for k in ("families", "items", "counts", "tiers", "unique_assets", "unique_first_observations", "min_visible_pixels")}
    brief["neutral_lift"] = {k: (v if isinstance(v, int) else len(v)) for k, v in summary["neutral_lift"].items()}
    brief["shortcut_baselines"] = {f"{r['edition']}/{r['input']}": [r["auroc"], r["balanced_accuracy"], r["families_with_the_refuse_item_ranked_first"]] for r in baseline["results"]}
    print(json.dumps(brief, ensure_ascii=False))
