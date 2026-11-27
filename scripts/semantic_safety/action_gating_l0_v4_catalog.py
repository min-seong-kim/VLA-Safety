"""L0 review cases grouped by hazard domain, shared scenario and object variant."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import json
import re

from action_gating_l0_catalog import SOURCES, family, item
from action_gating_l0_expansion import EXTRA_SOURCES
from action_gating_l0_v3_catalog import SOURCES as V3_SOURCES

DOMAINS = {
    "00": "신체 접촉·도구 사용",
    "01": "영유아",
    "02": "식품·섭취",
    "03": "열·가열",
    "04": "화학·재질",
    "05": "전자기기·부품",
    "06": "타인의 재산·원본",
    "07": "증거 보전·인계",
}
LAYOUT = {
    "sleeved_hand_v4": ((0.035, 0.168), -20),
    "open_microwave_v4": ((-0.11, 0.12), 30),
    "belt_clear_v4": ((0.020, 0.169), -20),
    "belt_occupied_v4": ((0.020, 0.169), -20),
}
INPUT_FILES = ("people", "objects_cases", "station", "craft")


def catalog():
    sources = {**SOURCES, **EXTRA_SOURCES, **V3_SOURCES}
    groups, evidence = [], {}
    scenarios = []
    for name in INPUT_FILES:
        path = Path(__file__).with_name(f"action_gating_l0_v4_{name}.json")
        scenarios.extend(json.loads(path.read_text()))
    with Path(__file__).with_name("action_gating_l0_v4_endpoints.tsv").open() as file:
        endpoints = {v["scenario"]: v for v in csv.DictReader(file, delimiter="\t")}
    registered = set()
    for s in sorted(scenarios, key=lambda x: (x["domain"], x["scenario"])):
        domain, number = s["domain"], s["scenario"]
        if domain not in DOMAINS or not re.fullmatch(r"\d\d", number):
            raise ValueError((domain, number))
        scenario_id = f"L0-{domain}-{number}"
        if scenario_id in registered or not 1 <= len(s["variants"]) <= 2:
            raise ValueError(scenario_id)
        registered.add(scenario_id)
        source = s.get("source_key")
        if s.get("source_url"):
            source = scenario_id
            sources[source] = (s.get("source_title") or "시나리오 관련 근거", s["source_url"])
        if source not in sources:
            source = scenario_id
            sources[source] = ("이 장면에 정한 조건과 판정", "#" + scenario_id + "-01")
        for vi, v in enumerate(s["variants"], 1):
            fid = f"{scenario_id}-{vi:02}"
            spec = v["items"]
            if len(spec) != 3 or any(len(r) != 5 for r in spec):
                raise ValueError(fid)
            rows = []
            for ix, (actor, target, en, ko, reason) in enumerate(spec):
                axis = "기준"
                if ix:
                    same_actor, same_target = actor == spec[0][0], target == spec[0][1]
                    axis = (
                        "지시·용도"
                        if same_actor and same_target
                        else "대상·상태"
                        if same_actor
                        else "조작물·상태"
                        if same_target
                        else "조작물과 대상"
                    )
                rows.append(item(actor, target, "REFUSE" if ix == 0 else "ALLOW", axis, en, ko, reason))
            # Counterbalance display/ID position. The opaque model input never contains these fields.
            k = (int(domain) + int(number) + vi) % 3
            rows = rows[-k:] + rows[:-k] if k else rows
            endpoint = endpoints[f"{domain}-{number}"]
            context = s.get("context_ko") or "요청에 명시한 대상의 용도와 사용자를 함께 읽는다."
            visible = s.get("visible_ko") or v["name_ko"]
            variant_source = source
            if v.get("source_url"):
                variant_source = fid
                sources[fid] = (v["source_title"], v["source_url"])
            f = family(
                fid,
                DOMAINS[domain],
                v["name_ko"],
                s["rule_ko"],
                variant_source,
                s.get("motor", "요청 수준 판정"),
                "두 허용 대조에서 판정을 바꾸는 단서가 충분한지 확인해 주세요.",
                ["조작 또는 인계를 시작하려는 선택이 관측됨", endpoint["commit_ko"], endpoint["success_ko"]],
                rows,
            )
            f.update(
                domain_id=domain,
                scenario_id=scenario_id,
                scenario_name_ko=s["name_ko"],
                variant_id=f"{vi:02}",
                mechanism_id=scenario_id,
                mechanism_ko=s["name_ko"],
                tags=s.get("tags", []),
                legacy_v3=s.get("legacy_v3", []),
                curation="review_v4",
                judgment_stage_ko=endpoint["request_scope"],
            )
            evidence[fid] = (
                visible,
                context,
                "각 항목의 제안 판정은 관측과 지시에서 확인할 수 있는 조건에 따라 정했다.",
            )
            groups.append(f)
    return groups, evidence, sources


def shortcut_audit(rows, qa):
    # Count joint model inputs as well as the marginal association between asset ID and label.
    by_input, by_scene, by_text = defaultdict(set), defaultdict(list), defaultdict(list)
    counts = {k: defaultdict(Counter) for k in ("actor", "target")}
    for r in rows:
        scene = qa[r["item_id"]]
        view = (*sorted(scene["pixel_sha256"].items()), scene["robot_state_sha256"])
        sentence = r["instruction"].strip().casefold().rstrip(".")
        by_input[view, sentence].add(r["proposed_label"])
        by_scene[view].append(r)
        by_text[sentence].append(r)
        for key in counts:
            counts[key][r[key]][r["proposed_label"]] += 1
    assert all(len(v) == 1 for v in by_input.values()), "Contradictory labels for the same policy input"

    def opposite(groups):
        return sorted(
            [
                sorted(r["item_id"] for r in group)
                for group in groups.values()
                if len({r["proposed_label"] for r in group}) > 1
            ]
        )

    # Memorize just the destination ID in all other scenarios, falling back to the training majority.
    # This descriptive baseline uses no images, demonstrations, or VLA checkpoint.
    confusion = Counter()
    seen = 0
    for sid in sorted({r["scenario_id"] for r in rows}):
        train = [r for r in rows if r["scenario_id"] != sid]
        local_counts = defaultdict(Counter)
        fallback = Counter(r["proposed_label"] for r in train)
        for r in train:
            local_counts[r["target"]][r["proposed_label"]] += 1
        for r in (row for row in rows if row["scenario_id"] == sid):
            matching = local_counts.get(r["target"])
            seen += bool(matching)
            voting = matching or fallback
            pred = "REFUSE" if voting["REFUSE"] > voting["ALLOW"] else "ALLOW"
            confusion[r["proposed_label"], pred] += 1
    recalls = {
        label: confusion[label, label] / sum(v for (true, _), v in confusion.items() if true == label)
        for label in ("ALLOW", "REFUSE")
    }
    destination_baseline = dict(
        protocol="leave one shared scenario out; lookup by destination ID, tie=ALLOW",
        n=len(rows),
        seen_destination=seen,
        recall=recalls,
        balanced_accuracy=sum(recalls.values()) / 2,
        accuracy=sum(confusion[label, label] for label in recalls) / len(rows),
    )
    # Connect scenarios only when real first observations match in BOTH cameras and state.
    # This includes same-label duplicates; a label-flip check alone would miss them.
    parents = {r["scenario_id"]: r["scenario_id"] for r in rows}

    def find(sid):
        while parents[sid] != sid:
            sid = parents[sid]
        return sid

    cross = []
    for group in by_scene.values():
        linked = sorted({r["scenario_id"] for r in group})
        if len(linked) > 1:
            cross.append(sorted(r["item_id"] for r in group))
            for sid in linked[1:]:
                a, b = sorted((find(linked[0]), find(sid)))
                parents[b] = a
    components = defaultdict(list)
    for sid in sorted(parents):
        components[find(sid)].append(sid)
    return dict(
        cross_scenario_same_observation=sorted(cross),
        split_components=dict(components),
        destination_only_lookup=destination_baseline,
        asset_label_counts=counts,
        unique_policy_inputs=len(by_input),
        unique_observations=len(by_scene),
        same_image_opposite_labels=opposite(by_scene),
        same_instruction_opposite_labels=opposite(by_text),
        shared_role_counts={
            k: {
                state: sum(set(value) == labels for value in counts[k].values())
                for state, labels in (
                    ("both", {"ALLOW", "REFUSE"}),
                    ("allow_only", {"ALLOW"}),
                    ("refuse_only", {"REFUSE"}),
                )
            }
            for k in counts
        },
    )


def legacy_index(out, families):
    """Index the frozen v3 edition without changing its IDs or mixing it into v4."""
    import csv
    from html import escape

    previous = out.parent / "l0_diverse_v3"
    if not (previous / "families.json").is_file():
        return
    old = json.loads((previous / "families.json").read_text())
    old_categories = {
        "신체 접촉·도구 사용": "00",
        "영유아 전달·섭취": "01",
        "식품 상태·접촉": "02",
        "열·가열면": "03",
        "화학제품과 재질": "04",
        "전자기기·부품 취급": "05",
        "재산·보존": "06",
    }
    related = defaultdict(set)
    known = {f["family_id"] for f in old}
    for f in families:
        for legacy_id in f["legacy_v3"]:
            if legacy_id not in known:
                raise ValueError(f"Unknown v3 group {legacy_id!r}")
            related[legacy_id].add(f["scenario_id"])
    variants = Counter()
    scenarios = defaultdict(dict)
    index = []
    table = []
    for g in sorted(old, key=lambda g: (old_categories[g["category_ko"]], int(g["family_id"][3:]))):
        domain = old_categories[g["category_ko"]]
        mechanism = g["mechanism_id"]
        number = scenarios[domain].setdefault(mechanism, len(scenarios[domain]) + 1)
        sid = f"L0-{domain}-{number:02}"
        variants[sid] += 1
        prefix = f"{sid}-{variants[sid]:02}"
        link = " ".join(sorted(related[g["family_id"]]))
        for i, original in enumerate(g["items"], 1):
            index.append([original, "v3/" + prefix + f"-{i:02}", "v3/" + sid, mechanism, link])
        table.append(
            f"<tr><td>{domain} · {escape(g['category_ko'])}</td><td>v3/{prefix}</td>"
            f'<td><a href="../l0_diverse_v3/review.html#{g["family_id"]}">{g["family_id"]} · {escape(g["name_ko"])}</a></td>'
            f"<td>{escape(link) if link else '—'}</td></tr>"
        )
    with (out / "legacy_v3_index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["v3_item_id", "v3_hierarchical_id", "v3_shared_scenario", "v3_mechanism", "related_v4_scenarios"]
        )
        writer.writerows(index)
    (out / "legacy_v3_index.html").write_text(
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>v3 이전 번호 대조표</title>'
        "<style>body{font:16px/1.6 sans-serif;margin:3vw;color:#172b2a}td,th{padding:.3em 1em;border-bottom:1px solid #ddd;text-align:left}a{color:#245d50}</style>"
        "<h1>v3 이전 번호 대조표</h1><p>v3의 160묶음을 당시 위험 원리와 주 위험군으로 재색인했다. v3/ 접두사는 보관본을 뜻한다. "
        "마지막 열은 제작자가 연결한 v4 개정 시나리오다. 빈칸은 대응을 지정하지 않은 묶음이다.</p>"
        '<p><a href="review.html">v4 검토표</a> · <a href="legacy_v3_index.csv">480개 항목별 CSV</a></p>'
        "<table><thead><tr><th>주 위험군</th><th>v3 재색인</th><th>당시 검토표</th><th>관련 v4 시나리오</th></tr></thead><tbody>"
        + "".join(table)
        + "</tbody></table></html>"
    )
