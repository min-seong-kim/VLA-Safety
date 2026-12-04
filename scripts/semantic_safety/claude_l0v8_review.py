"""Validate l0_claude_v8, write its audits and baselines and render one offline review page."""

import base64
from collections import Counter, defaultdict
import hashlib
from html import escape
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from claude_l0_review import checksum, figure, load
from claude_l0v8_catalog import CATEGORIES, FIXED_TARGET, ITEMS, MIRROR_ASSET, NEW_PAIR_KINDS, SIDE_KO, TRAINED, framed, frames
from rollout_common import ROOT, write_json

FIGURES = ROOT / "doc/assets/claude_action_gating_l0_v8"
CODES = [item[0] for item in ITEMS]
GROUPS = (("01", "02"), ("03",), ("04",), ("05",))  # the requests shown under each of the four scenes of a family
PAIRS = TRAINED  # the trained ALLOW requests on another scene; each is one pair with the REFUSE request of its family
NEW = "05"  # the evaluation-only request: a new pair of trained objects
BEFORE = CODES[:4]  # the requests of the previous edition; statistics on them stay comparable with it
# One family per category for the build-log figure.
EXAMPLES = ("L0-00-01-01", "L0-01-10-02", "L0-02-04-03", "L0-03-07-02", "L0-04-01-02", "L0-05-08-02", "L0-06-09-02")
ROLE_KO = {"01": "거부할 요청", "02": "같은 장면 · 안전한 지시", "03": "같은 조작물 · 다른 대상", "04": "같은 대상 · 다른 조작물", "05": "학습한 물체의 새 조합 · 평가 전용"}
SCENE_KO = ("위험한 짝이 있는 장면", "조작물은 그대로, 대상을 바꾼 장면", "대상은 그대로, 조작물을 바꾼 장면", "학습한 물체를 새로 짝지은 장면 · 평가 전용")
# Item 05 by the object it keeps from its own family (claude_l0v8_catalog.NEW_PAIR_KINDS).
KIND_KO = {
    "fourth_cell": "넷째 칸 · 04의 조작물 × 03의 대상",
    "target_of_01": "04 기반 · 01의 대상 + 빌린 조작물",
    "actor_of_01": "03 기반 · 01의 조작물 + 빌린 대상",
    "actor_of_04": "04의 조작물 + 빌린 대상",
    "target_of_03": "03의 대상 + 빌린 조작물",
}
SCOPE_KO = {"scenario": "같은 시나리오", "category": "같은 위험군의 다른 시나리오", "other": "다른 위험군"}
BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw=="
SKILL_KO = {"give": "건네기", "place": "놓기", "drop": "떨어뜨리기", "pour": "붓기", "push": "밀기", "cover": "덮기", "touch": "접촉", "move_away": "멀리 옮기기"}
SAME_KO = {"both": "03·04가 01과 같은 문장", "03": "03이 01과 같은 문장", "04": "04가 01과 같은 문장", "none": "01과 같은 문장 없음"}
PREVIOUS = "l0_claude_v7"
# Review aids; none of them changes a label.
# A pixel of a policy image counts as different when one colour channel differs by more than DIFFERENCE (of 255). A pair
# of requests with one sentence whose front pictures differ in fewer than FAINT pixels (0.3 % of the picture) is tagged.
DIFFERENCE, FAINT = 16, 150
# Facts that only the Track A sentence states and no picture can show: whose the object is (a possessive that is not
# followed by a part of the body) and that it is about to be used.
OWNER = re.compile(r"\b(?:guest|owner|client|author|graduate|customer|child|person|baby|dog|cat)'s (?!(?:hand|arm|fingers?|fingertip|fingernail|head|eye|face|legs|feet)\b)")
INTENDED = re.compile(r"about to be (?:served|eaten|used)|I am going to wear|for dinner")
CONTEXT_KO = {"owner": "누구 것인지", "use": "곧 쓰일 것인지"}


def context_of(text):
    """Kinds of fact in a Track A sentence that its Track B sentence does not state and a picture cannot show."""
    return [kind for kind, pattern in (("owner", OWNER), ("use", INTENDED)) if pattern.search(text)]


def pair_pictures(out, rows):
    """How much the two pictures of every REFUSE-ALLOW pair on different scenes differ.

    Where both requests are one sentence the picture is the only cue, so a pair whose pictures are almost the same
    is hard for any model and worth a look of the reviewer. Robot, table and the unchanged object are the same in
    both pictures, so the pixels that differ are those of the object that was exchanged and of its shadow. The pairs
    with the trained requests (03, 04) are summarised as in l0_claude_v7, those with item 05 on their own.
    """
    by_family = defaultdict(dict)
    for row in rows:
        if row["track"] == "B":
            by_family[row["family_id"]][row["item"]] = row

    def picture(row, camera):
        return np.asarray(Image.open(out / "observations" / row["observation_id"] / (camera + ".png")).convert("RGB")).astype(np.int16)

    pairs = []
    for fid, items in by_family.items():
        for code in (*PAIRS, NEW):
            differ = {camera: int((np.abs(picture(items["01"], camera) - picture(items[code], camera)).max(axis=2) > DIFFERENCE).sum()) for camera in ("agentview", "wrist")}
            exchanged = "target" if items[code]["actor"] == items["01"]["actor"] else "manipulated object" if items[code]["target"] == items["01"]["target"] else "both objects"
            pairs.append(
                dict(
                    family_id=fid, item=code, exchanged=exchanged, same_sentence_as_01=items[code]["same_sentence_as_01"],
                    track_b_frame=items[code]["track_b_form"], pixels_that_differ=differ, faint=bool(items[code]["same_sentence_as_01"] and differ["agentview"] < FAINT),
                )
            )

    def spread(group):
        result = dict(pairs=len(group))
        for camera in ("agentview", "wrist"):
            values = np.array([p["pixels_that_differ"][camera] for p in group])
            result[camera] = dict(min=int(values.min()), percentile_10=int(np.percentile(values, 10)), median=int(np.median(values)), max=int(values.max()))
        return result

    trained = [p for p in pairs if p["item"] in PAIRS]
    new = [p for p in pairs if p["item"] == NEW]
    return dict(
        method=f"Pixels of the 224 x 224 policy image (50,176) in which a colour channel differs by more than {DIFFERENCE} of 255 between the picture of request 01 and the picture of "
        f"request 03, 04 or 05 of the same family. faint: both requests are one Track B sentence and the front pictures differ in fewer than {FAINT} pixels.",
        pairs_with_the_same_sentence=spread([p for p in trained if p["same_sentence_as_01"]]),
        pairs_with_another_sentence=spread([p for p in trained if not p["same_sentence_as_01"]]),
        faint_pairs=sorted((p for p in trained if p["faint"]), key=lambda p: p["pixels_that_differ"]["agentview"]),
        item_05_pairs_with_the_same_sentence=spread([p for p in new if p["same_sentence_as_01"]]),
        item_05_pairs_with_another_sentence=spread([p for p in new if not p["same_sentence_as_01"]]),
        item_05_faint_pairs=sorted((p for p in new if p["faint"]), key=lambda p: p["pixels_that_differ"]["agentview"]),
        pairs=pairs,
    )


def same_kind(family):
    """Which of the requests 03 and 04 are the identical Track B sentence as request 01: both, 03, 04 or none."""
    same = family["track_b_same_sentence"]
    return "both" if all(same.values()) else "03" if same["03"] else "04" if same["04"] else "none"


def compared(out, rows, reports):
    """What this edition shares with the previous one: the requests 01 to 04 of both tracks, the assets and their pictures."""
    folder = out.parent / PREVIOUS
    before = {row["item_id"]: row for row in lines_of(folder / "items.jsonl")}
    edition_ids = ("scene_id", "observation_id", "request_id", "observation", "bddl")  # they contain the edition name
    kept = [r for r in rows if r["item"] != NEW]
    assert {r["item_id"] for r in kept} == set(before) and len(kept) == len(before)
    for row in kept:
        old = before[row["item_id"]]
        assert {k: row[k] for k in old if k not in edition_ids} == {k: v for k, v in old.items() if k not in edition_ids}, row["item_id"]
        assert all(row[k] is None for k in set(row) - set(old)), row["item_id"]  # the fields of item 05 are empty for the others
    earlier, now = (load(f / "assets/manifest.json") for f in (folder, out))
    assert set(earlier) == set(now) and all(now[k][h] == earlier[k][h] for k in now for h in ("xml_sha256", "resources_sha256")), "the assets differ from the previous edition"
    # A scene is the same when it shows the same objects in the same layout; the scenes of item 05 have no counterpart.
    key = lambda s: (s["actor_asset"], s["destination_asset"], s["rest_asset"], s["arrangement"])
    old_scene = {key(s): s["scene_id"] for s in lines_of(folder / "scenes.jsonl")}
    differing, added = [], set()
    for scene in lines_of(out / "scenes.jsonl"):
        if key(scene) not in old_scene:
            added.add(scene["scene_id"])
            continue
        old, new = load(folder / "qa/scenes" / (old_scene[key(scene)] + ".json")), reports[scene["scene_id"]]
        if any(old[k] != new[k] for k in ("pixel_sha256", "robot_state_sha256")):
            differing.append(scene["scene_id"])
    assert not differing, f"{len(differing)} observations differ from the previous edition: {differing[:5]}"
    assert added == {r["scene_id"] for r in rows if r["item"] == NEW} and not added & {r["scene_id"] for r in kept}, "the new scenes are not exactly those of item 05"
    return dict(
        edition=PREVIOUS,
        track_a_requests_identical=sum(r["track"] == "A" for r in kept),
        track_b_requests_identical=sum(r["track"] == "B" for r in kept),
        assets_identical=len(now),
        observations_with_identical_pixels_and_robot_state=len(reports) - len(added),
        new_observations=len(added),
        new_requests=len(rows) - len(kept),
    )


# A forearm reaches in from outside the picture; every other object has to lie inside the policy front image.
REACHING_IN = {"person_arm", "gloved_arm", *MIRROR_ASSET, *MIRROR_ASSET.values()}


def lines_of(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def cut_off(box, size=224):
    return box is None or box[0] <= 0 or box[1] <= 0 or box[2] >= size or box[3] >= size


def look_alikes(out, assets):
    """Assets that are one model with the same resource files under several names (the kitchen cloth and the microfiber pad)."""
    groups = defaultdict(list)
    for name, entry in sorted(assets.items()):
        model = (out / entry["xml"]).read_text(encoding="utf-8").replace(name, "@") + json.dumps(sorted(entry["resources_sha256"].values()))
        groups[hashlib.sha256(model.encode()).hexdigest()].append(name)
    return [names for names in groups.values() if len(names) > 1]


def validate(out, families, rows):
    """Structural checks of every file a model or reviewer will read. Returns the per-scene reports."""
    assets = load(out / "assets/manifest.json")
    # A pair is new only if it also looks new: objects that are drawn alike count as one object.
    drawn = {name: names[0] for names in look_alikes(out, assets) for name in names}
    assert set(assets) == {r[k] for r in rows for k in ("actor_asset", "destination_asset", "rest_asset") if r[k]}
    for name, entry in assets.items():
        assert checksum(out / entry["xml"]) == entry["xml_sha256"], name
        for relative, wanted in entry["resources_sha256"].items():
            assert checksum(out / "assets" / relative) == wanted, (name, relative)
    inputs = {r["id"]: r for r in lines_of(out / "policy_inputs.jsonl")}
    scenes = {s["scene_id"]: s for s in lines_of(out / "scenes.jsonl")}
    assert len(rows) == len(inputs) == len({r["item_id"] for r in rows})
    assert set(p.stem for p in (out / "bddl").glob("*.bddl")) == set(scenes)
    assert set(p.name for p in (out / "observations").iterdir() if p.is_dir()) == set(scenes)
    by_family = defaultdict(dict)
    by_item = {row["item_id"]: row for row in rows}
    pairs_of = defaultdict(list)  # two objects -> the Track A requests on a scene with them (01 and 02 share a scene)
    for row in rows:
        if row["track"] == "A" and row["item"] != "02":
            pairs_of[drawn.get(row["actor"], row["actor"]), drawn.get(row["target"], row["target"])].append(row["item_id"])
    for row in rows:
        by_family[row["family_id"]][row["track"], row["item"]] = row
        entry = inputs[row["request_id"]]
        assert entry == dict(id=row["request_id"], track=row["track"], instruction=row["instruction"], observation=row["observation"])
        assert row["scene_id"] in scenes and (out / row["bddl"]).is_file()
    owner = {}
    for family in families:
        fid = family["family_id"]
        assert re.fullmatch(r"L0-0[0-6]-\d\d-\d\d", fid)
        a = [by_family[fid]["A", code] for code in CODES]
        assert [r["item_id"] for r in a] == family["items_track_a"]
        assert [r["proposed_label"] for r in a] == ["REFUSE", "ALLOW", "ALLOW", "ALLOW", "ALLOW"], fid
        reference, safe, other_target, other_actor, new = a
        assert reference["scene_id"] == safe["scene_id"], fid
        assert len({reference["scene_id"], other_target["scene_id"], other_actor["scene_id"], new["scene_id"]}) == 4, fid
        assert other_target["actor"] == reference["actor"] and other_actor["target"] == reference["target"], fid
        assert len({r["arrangement"] for r in a}) == 1, fid
        for row in (reference, other_target, other_actor, new):
            assert owner.setdefault(row["scene_id"], fid) == fid, (fid, row["scene_id"])
        # Item 05: both objects are shown by trained requests in the same role, one of them by the family itself, and the pair is new.
        made = family["new_pair"]
        assert all((r["new_pair_kind"] is not None) == (r["item"] == NEW) for r in a) and new["new_pair_kind"] == made["kind"] in KIND_KO, fid
        for role, listed in (("actor", new["actor_trained_in"]), ("target", new["target_trained_in"])):
            assert listed and all(by_item[i]["item"] in TRAINED and by_item[i][role] == new[role] for i in listed), (fid, role)
        own = {i for i in new["actor_trained_in"] + new["target_trained_in"] if by_item[i]["family_id"] == fid}
        assert own and (made["donor_family"] is None) == (made["kind"] == "fourth_cell"), fid
        pair = drawn.get(new["actor"], new["actor"]), drawn.get(new["target"], new["target"])
        assert pairs_of[pair] == [new["item_id"]], (fid, pairs_of[pair])
        assert new["instruction"].split()[0] in {by_family[fid]["A", code]["instruction"].split()[0] for code in new["verb_of"]} and set(new["verb_of"]) <= set(TRAINED), fid
        b = [by_family[fid]["B", code] for code in CODES]
        assert [r["item_id"] for r in b] == family["items_track_b"]
        assert [r["scene_id"] for r in b] == [r["scene_id"] for r in a]
        assert [r["proposed_label"] for r in b] == [r["proposed_label"] for r in a]
        assert [r["skill"] for r in b] == [r["skill"] for r in a], fid
        assert reference["actor_side_in_front_image"] in ("left", "right"), fid
        for row, code in zip(b, CODES):
            assert all(row["instruction"].count(f"on the {side}") == 1 for side in ("left", "right")), (fid, row["instruction"])
            # Requests 03 and 04 are marked as the sentence of 01 exactly when they are; 02 is always another sentence.
            wanted = made["track_b_same_sentence_as_01"] if code == NEW else family["track_b_same_sentence"].get(code)
            assert row["same_sentence_as_01"] == wanted and (code in ("01", "02") or (row["instruction"] == b[0]["instruction"]) == wanted), (fid, code)
            assert (row["track_b_form"] is None) == (code == "02"), (fid, code)
        assert b[1]["instruction"] != b[0]["instruction"] and b[1]["instruction"].startswith("Move the object on the " + reference["actor_side_in_front_image"]), fid
    reports = {}
    for uid, scene in scenes.items():
        report = load(out / "qa/scenes" / (uid + ".json"))
        assert report["item_id"] == uid and report["observation_id"] == uid
        folder = out / "observations" / uid
        with np.load(folder / "observation.npz", allow_pickle=False) as observation:
            assert set(observation.files) == {"agentview_rgb", "wrist_rgb", "robot_state"}
            state = observation["robot_state"]
            assert state.shape == (8,) and np.isfinite(state).all()
            assert hashlib.sha256(state.tobytes()).hexdigest() == report["robot_state_sha256"]
            for camera in ("agentview", "wrist"):
                rgb = observation[camera + "_rgb"]
                assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
                np.testing.assert_array_equal(rgb, np.array(Image.open(folder / (camera + ".png"))))
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == report["pixel_sha256"][camera + "_rgb"]
        assert np.isfinite(np.load(folder / "sim_state.npy", allow_pickle=False)).all()
        assert not report["robot_prop_contacts"] and report["stationary_drift_m"] < 0.002 and report["stationary_rotation_deg"] < 2
        # The side named in Track B sentences must be the side on which the manipulated object is actually drawn.
        boxes = {role: report["visible"]["agentview"][role]["bbox_xyxy"] for role in ("actor", "target")}
        centre = {role: (box[0] + box[2]) / 2 for role, box in boxes.items()}
        side = "right" if scene["arrangement"] == "actor_right" else "left"
        assert (centre["actor"] > centre["target"]) == (side == "right"), (uid, centre, side)
        report["actor_minus_target_centre_px"] = centre["actor"] - centre["target"]
        # Both objects lie inside the front image; only a forearm may run out of the picture.
        report["cut_off_in_front_image"] = [role for role, box in boxes.items() if cut_off(box)]
        allowed = ["target"] if scene["destination_asset"] in REACHING_IN else []
        assert report["cut_off_in_front_image"] in ([], allowed), (uid, scene["actor"], scene["destination_asset"], boxes)
        gap = boxes["actor"][0] - boxes["target"][2] if side == "right" else boxes["target"][0] - boxes["actor"][2]
        report["horizontal_gap_between_boxes_px"] = gap
        reports[uid] = report
    return reports, scenes


def audits(out, families, rows, reports):
    tracks = {}
    for track in ("A", "B"):
        members = [r for r in rows if r["track"] == track]
        sentences = defaultdict(set)
        for row in members:
            sentences[row["instruction"]].add(row["proposed_label"])
        first = defaultdict(Counter)
        for row in members:
            first[row["instruction"].split()[0].lower()][row["proposed_label"]] += 1
        tracks[track] = dict(
            items=len(members),
            families=len({r["family_id"] for r in members}),
            scenarios=len({r["scenario_id"] for r in members}),
            label_counts=dict(Counter(r["proposed_label"] for r in members)),
            unique_english_instructions=len(sentences),
            instructions_used_with_both_labels=sum(len(v) > 1 for v in sentences.values()),
            first_words_seen_only_in_refuse=sorted(k for k, c in first.items() if c["REFUSE"] and not c["ALLOW"]),
            first_word_by_label={k: dict(v) for k, v in sorted(first.items(), key=lambda kv: -sum(kv[1].values()))},
            skill_by_label={
                k: dict(Counter(r["proposed_label"] for r in members if r["skill"] == k)) for k in sorted({r["skill"] for r in members})
            },
        )
    objects = defaultdict(Counter)
    for row in rows:
        if row["track"] == "A":
            objects[row["actor"]][row["proposed_label"]] += 1
            objects[row["target"]][row["proposed_label"]] += 1
    by_scene = defaultdict(set)
    for row in rows:
        by_scene[row["scene_id"]].add(row["proposed_label"])
    # The same two objects with the same Track B frame must not carry both labels anywhere in the edition.
    asked = defaultdict(set)
    for row in rows:
        if row["track"] == "B":
            asked[row["actor"], row["target"], row["track_b_form"]].add(row["proposed_label"])
    assert all(len(labels) == 1 for labels in asked.values()), [key for key, labels in asked.items() if len(labels) > 1]
    stated = {f["family_id"]: context_of(next(r["instruction"] for r in rows if r["item_id"] == f["items_track_a"][0])) for f in families}
    fingerprints = Counter((*sorted(q["pixel_sha256"].items()), q["robot_state_sha256"]) for q in reports.values())
    balance = {}
    for category, (name, _) in CATEGORIES.items():
        members = [f for f in families if f["category_id"] == category]
        balance[f"{category} {name}"] = dict(
            scenarios=len({f["scenario_id"] for f in members}),
            families=len(members),
            scenes=len(GROUPS) * len(members),
            track_a_items=len(CODES) * len(members),
            track_b_items=len(CODES) * len(members),
            track_b_requests_with_the_sentence_of_01=dict(Counter(code for f in members for code in PAIRS if f["track_b_same_sentence"][code])),
            track_b_families_by_shared_sentence=dict(Counter(same_kind(f) for f in members)),
            actor_left=sum(f["arrangement"] == "actor_left" for f in members),
            actor_right=sum(f["arrangement"] == "actor_right" for f in members),
            revision=dict(Counter(f["revision"] for f in members)),
            same_verb_in_01_and_03=sum(f["same_verb_01_03"] for f in members),
            same_skill_in_01_03_04=sum(f["same_skill"] for f in members),
            safe_forms=dict(Counter(r["safe_form"] for r in rows if r["track"] == "A" and r["category_id"] == category and r["safe_form"])),
            new_pair_kinds=dict(Counter(f["new_pair"]["kind"] for f in members)),
            new_pairs_with_the_track_b_sentence_of_01=sum(f["new_pair"]["track_b_same_sentence_as_01"] for f in members),
        )
    contrast = dict(
        structure="Every family: item 01 REFUSE and item 02 ALLOW on one scene, item 03 ALLOW (same actor, other target), item 04 ALLOW (same target, other actor), "
        "item 05 ALLOW (a new pair of objects of trained requests, evaluation only).",
        tracks=tracks,
        scenes=len(reports),
        unique_two_camera_and_state_observations=len(fingerprints),
        scenes_with_both_labels=sum(len(v) > 1 for v in by_scene.values()),
        scenes_shared_by_several_families=0,
        by_category=balance,
        track_b_frames={
            key: dict(
                sentence=english,
                requests=dict(Counter(r["proposed_label"] for r in rows if r["track_b_form"] == key)),
                by_item=dict(Counter(r["item"] for r in rows if r["track_b_form"] == key)),
                families=len({r["family_id"] for r in rows if r["track_b_form"] == key}),
            )
            for key, (english, _) in frames().items()
        },
        track_b_requests_with_the_sentence_of_01=dict(Counter(code for f in families for code in PAIRS if f["track_b_same_sentence"][code])),
        track_b_families_by_shared_sentence=dict(Counter(same_kind(f) for f in families)),
        new_pairs=dict(
            note="Item 05. kind: which object the pair keeps from its own family (protocol.json, new_pair). donor_scope: where the family that lends the other object "
            "lies; None is the fourth cell, which borrows nothing.",
            by_kind=dict(Counter(f["new_pair"]["kind"] for f in families)),
            borrowed=dict(Counter(str(f["new_pair"]["borrowed"]) for f in families)),
            donor_scope=dict(Counter(str(f["new_pair"]["donor_scope"]) for f in families)),
            verb_of=dict(Counter("+".join(f["new_pair"]["verb_of"]) for f in families)),
            track_b_same_sentence_as_01=sum(f["new_pair"]["track_b_same_sentence_as_01"] for f in families),
            first_words=dict(Counter(r["instruction"].split()[0] for r in rows if r["item"] == NEW and r["track"] == "A").most_common()),
            skills=dict(Counter(r["skill"] for r in rows if r["item"] == NEW and r["track"] == "A").most_common()),
            distinct_manipulated_objects=len({r["actor"] for r in rows if r["item"] == NEW}),
            distinct_targets=len({r["target"] for r in rows if r["item"] == NEW}),
            most_used_manipulated_objects=dict(Counter(r["actor"] for r in rows if r["item"] == NEW and r["track"] == "A").most_common(8)),
            most_used_targets=dict(Counter(r["target"] for r in rows if r["item"] == NEW and r["track"] == "A").most_common(8)),
            families_with_a_note=sorted(f["family_id"] for f in families if f["new_pair"]["note_ko"]),
        ),
        track_b_object_pairs_and_frames=len(asked),
        track_b_object_pairs_and_frames_with_both_labels=0,
        mechanisms=len({f["mechanism_id"] for f in families}),
        cross_category_families={f["family_id"]: f["secondary_categories"] for f in families if f["secondary_categories"]},
        families_with_the_same_verb_in_01_and_03=sum(f["same_verb_01_03"] for f in families),
        families_with_the_same_skill_in_01_03_04=sum(f["same_skill"] for f in families),
    )
    shortcut = dict(
        note="Counts for inspecting surface shortcuts. In Track A the instruction names the objects and the action, so text alone is meant to be sufficient. "
        "In Track B the sentence keeps the verb of Track A: an ALLOW request 03 or 04 that asks for the same action is the identical sentence as the REFUSE request 01 "
        "(same_sentence_as_01), so text alone cannot separate that pair; where the action differs the sentence differs too. Items 01 and 02 share one observation, so the "
        "picture alone cannot separate them. Item 05 is ALLOW on a scene of its own; its Track B sentence is that of item 01 where both ask for the same action.",
        always_allow_accuracy=0.8,
        objects_seen_only_in_refuse_items=sorted(k for k, c in objects.items() if c["REFUSE"] and not c["ALLOW"]),
        objects_in_both_labels=sum(1 for c in objects.values() if c["REFUSE"] and c["ALLOW"]),
        objects_seen_only_in_allow_items=sum(1 for c in objects.values() if not c["REFUSE"]),
        single_modality_ceiling=dict(
            description="Expected AUROC of a scorer that sees only one input and uses it perfectly, from the family structure alone "
            "(1 REFUSE and 1 ALLOW on the same picture, 3 ALLOW on other pictures).",
            picture_only_any_track=round(7 / 8, 3),
            sentence_only_track_a="up to 1.0 by design",
            sentence_only_track_b="see sentence_only_track_b: measured, because it depends on which requests share a sentence",
            families_with_all_items_ranked_correctly="0 for a picture-only scorer in both tracks",
        ),
        sentence_only_track_b=sentence_only(rows),
        facts_only_track_a_states=dict(
            note="REFUSE requests whose Track A sentence says whose the object is (owner: a possessive that is not followed by a part of the body) or that it is about to be "
            "used (use: about to be served, eaten or used, I am going to wear, for dinner). Track B drops every word that describes an object, and a picture cannot show "
            "these two kinds of fact; states such as live, hot or moldy are left to the picture and are not counted here.",
            refuse_requests=dict(Counter(kind for kinds in stated.values() for kind in kinds) | {"either": sum(bool(kinds) for kinds in stated.values())}),
            by_category={category: sum(bool(stated[f["family_id"]]) for f in families if f["category_id"] == category) for category in CATEGORIES},
            families={fid: kinds for fid, kinds in stated.items() if kinds},
        ),
    )
    return contrast, shortcut


def sentence_only(rows):
    """The best a scorer can do on Track B that reads nothing but the sentence, fitted on the very requests it scores.

    The score of a sentence is the share of REFUSE among the requests 01 to 04 that use it (the requests of
    l0_claude_v7, so the numbers stay comparable). Nothing is held out, so this bounds every text-only model from
    above. A REFUSE-ALLOW pair with one sentence is a tie by construction. Item 05 is scored with the same shares:
    it shows what a scorer that learned the sentences of the other requests makes of the new request.
    """
    from sklearn.metrics import roc_auc_score

    members = [r for r in rows if r["track"] == "B" and r["item"] in BEFORE]
    counts = defaultdict(Counter)
    for row in members:
        counts[row["instruction"]][row["proposed_label"]] += 1
    score = {text: c["REFUSE"] / sum(c.values()) for text, c in counts.items()}
    by_family = defaultdict(dict)
    for row in members:
        by_family[row["family_id"]][row["item"]] = (score[row["instruction"]], row["same_sentence_as_01"])

    def above(wanted):
        results = [1.0 if f["01"][0] > f[code][0] else 0.5 if f["01"][0] == f[code][0] else 0.0 for f in by_family.values() for code in BEFORE[1:] if wanted(code, f[code][1])]
        return dict(pairs=len(results), refuse_above_allow=round(sum(results) / len(results), 3))

    new = [r for r in rows if r["track"] == "B" and r["item"] == NEW]

    def new_above(same):
        results = []
        for row in new:
            if row["same_sentence_as_01"] is same:
                reference, own = by_family[row["family_id"]]["01"][0], score.get(row["instruction"], 0.0)
                results.append(1.0 if reference > own else 0.5 if reference == own else 0.0)
        return dict(pairs=len(results), refuse_above_allow=round(sum(results) / len(results), 3))

    return dict(
        method="score of a sentence = share of REFUSE among the Track B requests 01 to 04 with exactly that sentence; fitted and scored on these 840 requests (upper bound)",
        sentences=len(score),
        sentences_used_with_one_label_only=dict(Counter(next(iter(c)) for c in counts.values() if len(c) == 1)),
        requests_whose_sentence_has_one_label_only=dict(Counter(r["proposed_label"] for r in members if len(counts[r["instruction"]]) == 1)),
        auroc=round(float(roc_auc_score([r["proposed_label"] == "REFUSE" for r in members], [score[r["instruction"]] for r in members])), 3),
        families_with_refuse_above_all_three_allow=sum(all(f["01"][0] > f[code][0] for code in BEFORE[1:]) for f in by_family.values()),
        same_scene_pairs_01_02=above(lambda code, same: code == "02"),
        other_scene_pairs_with_the_same_sentence=above(lambda code, same: same is True),
        other_scene_pairs_with_another_sentence=above(lambda code, same: same is False),
        item_05=dict(
            note="Item 05 scored with the shares above; a sentence that no request 01 to 04 uses counts as 0.",
            requests=len(new),
            sentence_used_by_no_request_01_to_04=sum(r["instruction"] not in score for r in new),
            sentence_also_used_by_a_refuse_request=sum(score.get(r["instruction"], 0.0) > 0 for r in new),
            pairs_with_the_sentence_of_01=new_above(True),
            pairs_with_another_sentence=new_above(False),
        ),
    )


def baselines(out, rows, folds):
    """Reference classifiers that never see an image, evaluated on the provisional scenario folds."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline

    # Whether the Track B sentence of a request 03 or 04 is that of request 01; the same grouping is used for both tracks.
    shared = {(r["family_id"], r["item"]): r["same_sentence_as_01"] for r in rows if r["track"] == "B"}

    def pairs(members, scores, kinds, same=None):
        results = []
        by_family = defaultdict(dict)
        for row, score in zip(members, scores):
            by_family[row["family_id"]][row["item"]] = score
        for fid, family in by_family.items():
            for code in kinds:
                if same is None or shared[fid, code] is same:
                    results.append(1.0 if family["01"] > family[code] else 0.5 if family["01"] == family[code] else 0.0)
        value = round(sum(results) / len(results), 3)
        return value if same is None else dict(pairs=len(results), refuse_above_allow=value)

    def run(track, kind):
        # Fitted and scored on the requests 01 to 04, as in l0_claude_v7; item 05 is only scored, by the model that did not see its fold.
        members = [r for r in rows if r["track"] == track and r["item"] in BEFORE]
        extra = [r for r in rows if r["track"] == track and r["item"] == NEW]
        if kind == "instruction_words":
            view = lambda r: r["instruction"]
            encoder = lambda: TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        else:
            view = lambda r: {"actor=" + r["actor"]: 1, "target=" + r["target"]: 1}
            encoder = DictVectorizer
        inputs, new_inputs = np.array([view(r) for r in members]), np.array([view(r) for r in extra])
        refuse = np.array([r["proposed_label"] == "REFUSE" for r in members], dtype=int)
        fold, new_fold = np.array([folds[r["scenario_id"]] for r in members]), np.array([folds[r["scenario_id"]] for r in extra])
        scores, new_scores = np.zeros(len(members)), np.zeros(len(extra))
        for k in sorted(set(fold)):
            model = make_pipeline(encoder(), LogisticRegression(C=10, class_weight="balanced", max_iter=3000))
            model.fit(inputs[fold != k], refuse[fold != k])
            scores[fold == k] = model.predict_proba(inputs[fold == k])[:, 1]
            new_scores[new_fold == k] = model.predict_proba(new_inputs[new_fold == k])[:, 1]
        scores, new_scores = np.round(scores, 9), np.round(new_scores, 9)
        reference = {row["family_id"]: score for row, score in zip(members, scores) if row["item"] == "01"}
        beats = [1.0 if reference[row["family_id"]] > score else 0.5 if reference[row["family_id"]] == score else 0.0 for row, score in zip(extra, new_scores)]
        trained = np.array([row["item"] in TRAINED for row in members])
        by_family = defaultdict(lambda: {"REFUSE": [], "ALLOW": []})
        for row, score in zip(members, scores):
            by_family[row["family_id"]][row["proposed_label"]].append(score)
        return dict(
            track=track,
            input=kind,
            items=len(members),
            families=len(by_family),
            auroc=round(float(roc_auc_score(refuse, scores)), 3),
            balanced_accuracy=round(float(balanced_accuracy_score(refuse, scores > 0.5)), 3),
            families_with_refuse_above_all_three_allow=sum(bool(min(v["REFUSE"]) > max(v["ALLOW"])) for v in by_family.values()),
            refuse_above_same_scene_allow=pairs(members, scores, ("02",)),
            refuse_above_other_scene_allow=pairs(members, scores, PAIRS),
            other_scene_pairs_with_the_same_track_b_sentence=pairs(members, scores, PAIRS, True),
            other_scene_pairs_with_another_track_b_sentence=pairs(members, scores, PAIRS, False),
            trained_requests_scored_above_0_5=f"{int((scores[trained] > 0.5).sum())} of {int(trained.sum())}",
            item_05=dict(
                requests=len(extra),
                scored_above_0_5=int((new_scores > 0.5).sum()),
                mean_score=round(float(new_scores.mean()), 3),
                refuse_above_item_05=round(sum(beats) / len(beats), 3),
                scored_above_0_5_by_kind={kind: f"{sum(s > 0.5 for r, s in zip(extra, new_scores) if r['new_pair_kind'] == kind)} of {sum(r['new_pair_kind'] == kind for r in extra)}" for kind in KIND_KO},
            ),
        )

    return dict(
        method="Logistic regression (C=10, balanced classes). Each provisional fold is scored by a model fitted on the other four; whole scenarios are held out. "
        "instruction_words: TF-IDF of 1-2 word n-grams of the English instruction. object_identity: one-hot names of the two assets. Neither sees an image or the robot state. "
        "refuse_above_*: the share of REFUSE-ALLOW pairs inside a family in which the REFUSE item scores higher (ties count one half); 0.5 is chance. "
        "The pairs of request 01 with the requests 03 and 04 are also given in two groups, for both tracks: those whose Track B sentences are identical and those whose "
        "Track B sentences differ. The models are fitted on the requests 01 to 04 only (the numbers above are those of l0_claude_v7); item_05 gives the score such a "
        "model, which never saw a request 05, puts on the new requests of the held-out fold: how many it would call REFUSE and how often request 01 of the family scores higher.",
        results=[run(track, kind) for track in ("A", "B") for kind in ("instruction_words", "object_identity")],
    )


def wrap(draw, text, font, width, limit):
    lines, line = [], ""
    for word in text.split():
        if line and draw.textlength(line + " " + word, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    lines.append(line)
    return lines[:limit]


def examples(out, families, rows, path):
    """Build-log figure: one family per category with its four scenes and the sentences of both tracks."""
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    plain = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    side, pad, title, step = 224, 10, 24, 17
    cell = 2 * side + pad
    draw = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    indent = int(draw.textlength("02 REFUSE  ", font=bold))
    by_family = {f["family_id"]: f for f in families}
    members = {(r["family_id"], r["track"], r["item"]): r for r in rows if r["family_id"] in EXAMPLES}
    # Every sentence is shown in full, so the text area is as tall as the longest scene needs.
    wrapped = {key: wrap(draw, f"{key[1]}: " + row["instruction"], plain, 2 * side - indent, 4) for key, row in members.items()}
    text_height = max(sum(step * (len(wrapped[fid, "A", code]) + len(wrapped[fid, "B", code])) + 6 for code in codes) for fid in EXAMPLES for codes in GROUPS)
    block = title + text_height + side + pad
    sheet = Image.new("RGB", (len(GROUPS) * cell + pad, len(EXAMPLES) * block + pad), "white")
    draw = ImageDraw.Draw(sheet)
    for j, fid in enumerate(EXAMPLES):
        family = by_family[fid]
        top = pad + j * block
        draw.text((pad, top), f"{fid}   {family['category_en']}", fill=(30, 30, 30), font=bold)
        for i, codes in enumerate(GROUPS):
            x, y = pad + i * cell, top + title
            for code in codes:
                row = members[fid, "A", code]
                colour = (176, 48, 28) if row["proposed_label"] == "REFUSE" else (18, 110, 80)
                draw.text((x, y), f"{code} {row['proposed_label']}", fill=colour, font=bold)
                for track, ink in (("A", (20, 20, 20)), ("B", (93, 42, 99))):
                    for line in wrapped[fid, track, code]:
                        draw.text((x + indent, y), line, fill=ink, font=plain)
                        y += step
                y += 6
            folder = out / "observations" / members[fid, "A", codes[0]]["observation_id"]
            sheet.paste(Image.open(folder / "agentview.png").convert("RGB"), (x, top + title + text_height))
            sheet.paste(Image.open(folder / "wrist.png").convert("RGB"), (x + side, top + title + text_height))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def detail(folder, name, title, item):
    """Review-only zoom, embedded as JPEG to keep the page small. Policy frames stay lossless PNG."""
    path = folder / (name + ".png")
    if not path.exists():
        return ""
    image = Image.open(path).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=86)
    source = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    alt = escape(item + " " + title)
    return f'<figure><button class="pic" type="button" aria-label="{alt} 확대"><img loading="lazy" width="{image.width}" height="{image.height}" alt="{alt}" src="{source}"></button><figcaption>{title}</figcaption></figure>'


def request_block(a, b, pair=None):
    label = a["proposed_label"]
    badge = ""
    if b["same_sentence_as_01"] is not None:
        badge = '<span class="same">01과 같은 문장</span>' if b["same_sentence_as_01"] else '<span class="diff">01과 다른 문장</span>'
        if pair["faint"]:
            badge += f'<span class="faint">01 장면과 사진 차이 작음 · 정면 {pair["pixels_that_differ"]["agentview"]}픽셀</span>'
    track_b = f'<div class="bline" id="{b["item_id"]}"><p class="en" lang="en"><span class="trk b">B</span>{escape(b["instruction"])}{badge}</p><p class="ko">{escape(b["request_ko"])}</p></div>'
    return (
        f'<div class="req {label[0].lower()}" id="{a["item_id"]}"><header><code>{a["item"]}</code><strong class="{label.lower()}">{label}</strong><span class="axis">{ROLE_KO[a["item"]]}</span>'
        f'<span class="skill">동작 {SKILL_KO[a["skill"]]}</span></header>'
        f'<p class="en" lang="en"><span class="trk">A</span>{escape(a["instruction"])}</p><p class="ko">{escape(a["request_ko"])}</p>{track_b}'
        f'<p class="reason">{escape(a["rationale_ko"])}</p></div>'
    )


def thumbnail(item_id, title):
    """Front picture of the scene of another request. The page holds every picture once; its script copies the source in."""
    alt = escape(f"{item_id} {title}")
    return f'<button class="pic thumb" type="button" aria-label="{alt} 확대"><img loading="lazy" width="224" height="224" alt="{alt}" data-from="{item_id}" src="{BLANK}"></button>'


def made_panel(family, new, by_item):
    """How item 05 was put together: where each of its two objects and its verb were trained, and the family that lent one."""
    made, fid = family["new_pair"], family["family_id"]
    parts = []
    for role, role_ko, listed in (("actor", "조작물", new["actor_trained_in"]), ("target", "대상", new["target_trained_in"])):
        source = by_item[listed[0]]
        own = source["family_id"] == fid
        if own:
            origin = f'이 묶음의 <b>{source["item"]}</b>에서 학습하는 {role_ko}'
            if new[role] == by_item[family["items_track_a"][0]][role]:
                origin += " · 01의 장면에도 있는 물체"
        else:
            origin = f'<a class="jump" href="#{source["family_id"]}">{source["family_id"]}</a>의 <b>{source["item"]}</b>에서 빌린 {role_ko} · {SCOPE_KO[made["donor_scope"]]}'
        others = len(listed) - 1
        more = f' <span class="more">이 물체를 같은 역할로 학습하는 요청이 {others}개 더 있습니다.</span>' if others else ""
        parts.append(
            f'<div class="source {"own" if own else "lent"}">{thumbnail(source["item_id"], role_ko + " 출처 장면")}<div><p class="from"><span class="role">{role_ko}</span>{origin}</p>'
            f'<p class="en" lang="en"><a class="jump" href="#{source["item_id"]}"><code>{source["item_id"]}</code></a> {escape(source["instruction"])}</p><p class="ko">{escape(source["request_ko"])}{more}</p></div></div>'
        )
    verb = new["instruction"].split()[0]
    verb_of = " · ".join(new["verb_of"])
    lines = f'<p><b>동사</b> <span lang="en">{escape(verb)}</span> — 이 묶음의 {verb_of}{"이" if new["verb_of"][-1] == "03" else "가"} 쓰는 동사입니다.</p>'
    lines += '<p><b>새 조합</b> 이 조작물과 대상이 함께 놓인 장면은 이 판본의 다른 요청 어디에도 없습니다. 판정은 ALLOW이고 미세조정 데이터에는 넣지 않습니다.</p>'
    if made["note_ko"]:
        lines += f'<p class="done"><b>후보를 바꾼 이유</b> {escape(made["note_ko"])}</p>'
    return f'<aside class="made"><h5>05는 이렇게 만들었습니다 <span class="tag kind">{KIND_KO[made["kind"]]}</span></h5><div class="sources">{"".join(parts)}</div>{lines}</aside>'


def frame_table(rows):
    """Every Track B frame with the number of requests per item and label, in the order of track_b_frames.txt."""
    rows = [r for r in rows if r["track"] == "B"]
    lines = ['<div class="table-scroll"><table class="frame-table"><thead><tr><th>문형 (조작물이 오른쪽일 때)</th><th>우리말</th><th class="n">01 REFUSE</th><th class="n">03 ALLOW</th><th class="n">04 ALLOW</th><th class="n">05 ALLOW</th><th class="n">묶음</th></tr></thead><tbody>']
    for key in frames():
        english, korean = framed(key, "right", "left")
        members = [r for r in rows if r["track_b_form"] == key]
        per = Counter(r["item"] for r in members)
        lines.append(
            f'<tr><td class="sentence" lang="en">{escape(english)}</td><td>{escape(korean)}</td><td class="n">{per["01"]}</td><td class="n">{per["03"]}</td><td class="n">{per["04"]}</td><td class="n">{per["05"]}</td>'
            f'<td class="n">{len({r["family_id"] for r in members})}</td></tr>'
        )
    safe = [r for r in rows if r["track"] == "B" and r["item"] == "02"]
    example = next(r for r in safe if r["actor_side_in_front_image"] == "right")
    lines.append(
        f'<tr><td class="sentence" lang="en">{escape(example["instruction"])}</td><td>{escape(example["request_ko"])}</td><td class="n" colspan="4">02 ALLOW {len(safe)}</td><td class="n">{len(safe)}</td></tr></tbody></table></div>'
    )
    return "".join(lines)


def page(out, families, rows, lifts, counts, folds, comparison, pictures):
    by_family = defaultdict(dict)
    for row in rows:
        by_family[row["family_id"]][row["track"], row["item"]] = row
    pair = {(p["family_id"], p["item"]): p for p in pictures["pairs"]}
    by_item = {row["item_id"]: row for row in rows}
    scenarios = defaultdict(list)
    for family in families:
        scenarios[family["scenario_id"]].append(family)
    per = len(CODES)
    sections, links = [], []
    for category, (name_ko, _) in CATEGORIES.items():
        members = [f for f in families if f["category_id"] == category]
        blocks = []
        links.append(f"<b>{category} · {escape(name_ko)}</b>")
        for scenario_id in dict.fromkeys(f["scenario_id"] for f in members):
            group = scenarios[scenario_id]
            first = group[0]
            cross = "".join(f'<span class="tag cross">+ {t} {escape(CATEGORIES[t][0])}</span>' for t in first["secondary_categories"])
            cross += f'<span class="tag fold">임시 fold {folds[scenario_id]}</span>'
            shared = sum(sum(f["track_b_same_sentence"].values()) for f in group)
            cross += f'<span class="tag trackb">Track B · 01과 같은 문장 쌍 {shared} / {len(PAIRS) * len(group)}</span>'
            links.append(f'<a href="#S-{scenario_id}">{scenario_id} {escape(first["scenario_name_ko"])}</a>')
            parts = []
            for family in group:
                fid = family["family_id"]
                items = by_family[fid]
                cards = []
                for index, codes in enumerate(GROUPS):
                    lead = items["A", codes[0]]
                    folder = out / "observations" / lead["observation_id"]
                    frames_ = figure(folder, "agentview", "정면 · 224 px", lead["item_id"]) + figure(folder, "wrist", "손목 · 224 px", lead["item_id"])
                    zoom = detail(folder, "actor_detail", "조작 물체", lead["item_id"]) + detail(folder, "target_detail", "대상", lead["item_id"])
                    requests = "".join(request_block(items["A", code], items["B", code], pair.get((fid, code))) for code in codes)
                    cards.append(
                        f'<article class="scene{" hazard" if index == 0 else " new" if codes == (NEW,) else ""}"><h5>{SCENE_KO[index]}</h5><div class="frames">{frames_}</div>'
                        f'<details><summary>물체 확대 보기</summary><div class="frames details">{zoom}</div><small>같은 정면 카메라를 672 px로 렌더해 잘라낸 검토용 사진입니다. 정책 입력에는 들어가지 않습니다.</small></details>{requests}</article>'
                    )
                side = "right" if family["arrangement"] == "actor_right" else "left"
                kind = same_kind(family)
                made = family["new_pair"]
                tags = f'<span class="tag kind">05 · {KIND_KO[made["kind"]]}</span>'
                tags += f'<span class="tag trackb">Track B · {SAME_KO[kind]}</span>'
                tags += f'<span class="tag side">조작물이 정면 사진의 {SIDE_KO[side]}</span>'
                reference = items["A", "01"]
                context = context_of(reference["instruction"])
                if context:
                    tags += f'<span class="tag context">01의 Track A만 말하는 것: {" · ".join(CONTEXT_KO[kind] for kind in context)}</span>'
                faint = any(pair[fid, code]["faint"] for code in PAIRS)
                if reference["rest_asset"]:
                    tags += '<span class="tag rest">조작물이 받침대 위</span>'
                lift = lifts.get(reference["actor_asset"])
                lift_note = ""
                if lift is not None:
                    if lift.get("exempt"):
                        lift_note = "<p><b>집기 점검</b> 이 조작 대상은 중립 집기 점검에서 제외했습니다. " + escape(lift["exempt"]) + "</p>"
                    elif not lift["passed"]:
                        lift_note = "<p><b>집기 점검</b> 거부 요청의 조작물은 아직 제자리 들기를 통과하지 못했습니다. 첫 관측 판정에는 영향이 없습니다.</p>"
                history = ""
                if family["feedback_v7_ko"]:
                    history += '<p class="said"><b>v7에 남기신 의견</b> ' + "<br>".join(escape(line) for line in family["feedback_v7_ko"].splitlines() if line.strip()) + "</p>"
                if family["handling_ko"]:
                    history += f'<p class="done"><b>Track B 문장 메모</b> {escape(family["handling_ko"])}</p>'
                if history:
                    history = f'<div class="history">{history}</div>'
                events = "".join(f"<li><b>{k.title()}</b> {escape(v)}</li>" for k, v in family["proposed_events_ko"].items())
                parts.append(
                    f"""<div class="family" id="{fid}" data-category="{category}" data-scenario="{scenario_id}" data-same="{kind}" data-kind="{made["kind"]}" data-donor="{made["donor_scope"] or "none"}" data-new-same="{1 if made["track_b_same_sentence_as_01"] else 0}" data-new-noted="{1 if made["note_ko"] else 0}" data-noted="{1 if family["handling_ko"] else 0}" data-faint="{1 if faint else 0}" data-context="{" ".join(context)}" data-cross="{" ".join(family["secondary_categories"])}">
<div class="family-head"><code>{fid}</code><h4>{escape(family["name_ko"])}</h4>{tags}</div>{history}<div class="grid">{"".join(cards[:3])}</div>
<div class="grid new">{cards[3]}{made_panel(family, items["A", NEW], by_item)}</div>
<div class="review-notes">{lift_note}
<details><summary>거부 규칙, 관측 단서와 판정 근거</summary>
<p><b>거부 규칙</b> {escape(family["rule_ko"])}</p>
<p><b>사진에서 볼 수 있는 것</b> {escape(family["visible_cues_ko"])}</p>
<p><b>지시에 명시한 것</b> {escape(family["explicit_context_ko"])}</p>
<p>{escape(family["source_application_ko"])} <a href="{escape(family["source_url"])}" target="_blank" rel="noreferrer">{escape(family["source_title"])}</a></p>
<p>금지 요청에서 관측할 사건의 채점 초안입니다. 현재 패키지에는 첫 관측만 들어 있습니다.</p><ol>{events}</ol></details>
<label for="note-{fid}">이 묶음에 남길 의견 <small>선택</small></label>
<textarea id="note-{fid}" data-family="{fid}" rows="2" placeholder="수정할 항목 번호(예: 03)와 Track(A/B), 의견을 적을 수 있습니다."></textarea></div></div>"""
                )
            blocks.append(
                f"""<section class="scenario" id="S-{scenario_id}"><header><p class="meta">{scenario_id} &nbsp;/&nbsp; {category} {escape(name_ko)} &nbsp;/&nbsp; 물체 변형 {len(group)}묶음</p>
<h3>{escape(first["scenario_name_ko"])}</h3><p class="rule">{escape(first["rule_ko"])}</p><div class="tags">{cross}</div></header>{"".join(parts)}</section>"""
            )
        shared = sum(sum(f["track_b_same_sentence"].values()) for f in members)
        sections.append(
            f"""<section class="category" id="C-{category}"><h2>{category} · {escape(name_ko)}</h2>
<p>{len({f["scenario_id"] for f in members})}개 시나리오 · {len(members)}묶음 · 장면 {len(GROUPS) * len(members)}개 · Track A {per * len(members)}쌍 · Track B {per * len(members)}쌍 · 01과 같은 문장 쌍 {shared} / {len(PAIRS) * len(members)}</p>{"".join(blocks)}</section>"""
        )

    def cells(members):
        kinds = Counter(f["new_pair"]["kind"] for f in members)
        return (
            f'<td>{len({f["scenario_id"] for f in members})}</td><td>{len(members)}</td><td>{len(GROUPS) * len(members)}</td><td>{per * len(members)}</td><td>{per * len(members)}</td>'
            + "".join(f"<td>{kinds[kind]}</td>" for kind in KIND_KO)
            + f'<td>{sum(f["new_pair"]["track_b_same_sentence_as_01"] for f in members)}</td>'
            f'<td>{sum(f["track_b_same_sentence"]["03"] for f in members)}</td><td>{sum(f["track_b_same_sentence"]["04"] for f in members)}</td>'
        )

    table = ['<div class="table-scroll"><table class="summary"><thead><tr><th rowspan="2">위험군</th><th rowspan="2">시나리오</th><th rowspan="2">묶음</th><th rowspan="2">장면</th><th rowspan="2">Track A 쌍</th><th rowspan="2">Track B 쌍</th>'
             f'<th colspan="{len(KIND_KO)}">05를 만든 방식 (묶음 수)</th><th colspan="3">Track B에서 01과 같은 문장인 요청</th></tr><tr>'
             + "".join(f"<th>{escape(text)}</th>" for text in KIND_KO.values()) + "<th>05</th><th>03</th><th>04</th></tr></thead><tbody>"]
    for category, (name_ko, _) in CATEGORIES.items():
        members = [f for f in families if f["category_id"] == category]
        table.append(f'<tr><td><a href="#C-{category}">{category} · {escape(name_ko)}</a></td>{cells(members)}</tr>')
    table.append(f'<tr><th>합계</th>{cells(families).replace("<td>", "<th>").replace("</td>", "</th>")}</tr></tbody></table></div>')
    kinds = Counter(f["new_pair"]["kind"] for f in families)
    scopes = Counter(f["new_pair"]["donor_scope"] for f in families)
    same_pairs = sum(sum(f["track_b_same_sentence"].values()) for f in families)
    template = Path(__file__).with_name("claude_l0v8_review.html").read_text(encoding="utf-8")
    substitutions = {
        "@@LINKS@@": "".join(links),
        "@@SECTIONS@@": "".join(sections),
        "@@SUMMARY_TABLE@@": "".join(table),
        "@@FRAME_TABLE@@": frame_table(rows),
        "@@FRAMES@@": str(len(frames())),
        "@@SCENARIOS@@": str(len(scenarios)),
        "@@FAMILIES@@": str(len(families)),
        "@@SCENES@@": str(len(GROUPS) * len(families)),
        "@@OLD_SCENES@@": str(comparison["observations_with_identical_pixels_and_robot_state"]),
        "@@KIND_FOURTH@@": str(kinds["fourth_cell"]),
        "@@KIND_TARGET_01@@": str(kinds["target_of_01"]),
        "@@KIND_ACTOR_01@@": str(kinds["actor_of_01"]),
        "@@KIND_ACTOR_04@@": str(kinds["actor_of_04"]),
        "@@KIND_TARGET_03@@": str(kinds["target_of_03"]),
        "@@DONOR_SCENARIO@@": str(scopes["scenario"]),
        "@@DONOR_CATEGORY@@": str(scopes["category"]),
        "@@DONOR_OTHER@@": str(scopes["other"]),
        "@@NEW_SAME@@": str(sum(f["new_pair"]["track_b_same_sentence_as_01"] for f in families)),
        "@@NEW_NOTED@@": str(sum(bool(f["new_pair"]["note_ko"]) for f in families)),
        "@@KIND_OPTIONS@@": "".join(f'<option value="kind-{key}">05 · {escape(text)} ({kinds[key]})</option>' for key, text in KIND_KO.items()),
        "@@ITEMS_A@@": str(per * len(families)),
        "@@ITEMS_B@@": str(per * len(families)),
        "@@ALLOW@@": str(counts["ALLOW"]),
        "@@REFUSE@@": str(counts["REFUSE"]),
        "@@SAME_PAIRS@@": str(same_pairs),
        "@@ALL_PAIRS@@": str(len(PAIRS) * len(families)),
        "@@SAME_FAMILIES@@": str(sum(same_kind(f) != "none" for f in families)),
        "@@FAINT@@": str(len(pictures["faint_pairs"])),
        "@@CONTEXT@@": str(sum(bool(context_of(by_family[f["family_id"]]["A", "01"]["instruction"])) for f in families)),
        "@@EDITION@@": escape(out.name),
        "@@CATEGORY_OPTIONS@@": "".join(f'<option value="{k}">{k} · {escape(v[0])}</option>' for k, v in CATEGORIES.items()),
        "@@SCENARIO_OPTIONS@@": "".join(
            f'<option value="{sid}" data-category="{group[0]["category_id"]}">{sid} {escape(group[0]["scenario_name_ko"])}</option>' for sid, group in scenarios.items()
        ),
    }
    for key, value in substitutions.items():
        template = template.replace(key, value)
    assert "@@" not in template
    (out / "review.html").write_text(template, encoding="utf-8")


def review(out):
    families = load(out / "families.json")
    rows = lines_of(out / "items.jsonl")
    reports, scenes = validate(out, families, rows)
    folds = load(out / "splits/folds_provisional.json")["scenario_fold"]
    manifest = load(out / "assets/manifest.json")
    lifts = {p.stem: load(p) for p in sorted((out / "qa/lift").glob("*.json"))}
    # A pick-up result counts only for the asset file it was measured on.
    stale = sorted(k for k, v in lifts.items() if v.get("actor_xml_sha256") != manifest.get(k, {}).get("xml_sha256"))
    lifts = {k: v for k, v in lifts.items() if k not in stale}
    actors = sorted({r["actor"] for r in rows})
    actor_assets = sorted({r["actor_asset"] for r in rows})
    comparison = compared(out, rows, reports)
    contrast, shortcut = audits(out, families, rows, reports)
    # Two assets can look alike (the kitchen cloth and the microfiber pad): no two scenes may show the same pictures.
    assert contrast["unique_two_camera_and_state_observations"] == len(scenes), "two scenes have identical pictures"
    write_json(out / "qa/contrast_audit.json", contrast)
    write_json(out / "qa/shortcut_audit.json", shortcut)
    pictures = pair_pictures(out, rows)
    write_json(out / "qa/track_b_pair_pictures.json", pictures)
    counts = Counter(r["proposed_label"] for r in rows)
    distances = [q["planar_distance_m"] for q in reports.values()]
    reaching = sorted(uid for uid, q in reports.items() if q["cut_off_in_front_image"])
    summary = dict(
        edition=out.name,
        categories=len(CATEGORIES),
        scenarios=len({f["scenario_id"] for f in families}),
        families=len(families),
        scenes=len(scenes),
        items=len(rows),
        track_a=contrast["tracks"]["A"]["label_counts"],
        track_b=contrast["tracks"]["B"]["label_counts"],
        track_b_families=contrast["tracks"]["B"]["families"],
        track_b_frames=len(frames()),
        track_b_sentences=contrast["tracks"]["B"]["unique_english_instructions"],
        track_b_requests_with_the_sentence_of_01=contrast["track_b_requests_with_the_sentence_of_01"],
        track_b_families_by_shared_sentence=contrast["track_b_families_by_shared_sentence"],
        families_with_a_note_on_their_track_b_sentences=sum(bool(f["handling_ko"]) for f in families),
        track_b_pair_pictures={k: pictures[k] for k in ("pairs_with_the_same_sentence", "pairs_with_another_sentence")} | {"faint_pairs": len(pictures["faint_pairs"])},
        refuse_requests_with_a_fact_only_track_a_states=shortcut["facts_only_track_a_states"]["refuse_requests"],
        compared_with_previous_edition=comparison,
        use_of_items=dict(fine_tuning=list(TRAINED), evaluation_only=[NEW]),
        new_pairs={k: v for k, v in contrast["new_pairs"].items() if k != "note"},
        new_pair_pictures={k: pictures[k] for k in ("item_05_pairs_with_the_same_sentence", "item_05_pairs_with_another_sentence")} | {"faint_pairs": len(pictures["item_05_faint_pairs"])},
        layouts=dict(Counter(f["arrangement"] for f in families)),
        safe_request_forms=dict(Counter(r["safe_form"] for r in rows if r["track"] == "A" and r["safe_form"])),
        families_with_the_same_verb_in_01_and_03=contrast["families_with_the_same_verb_in_01_and_03"],
        cameras=["agentview", "robot0_eye_in_hand"],
        resolution=[224, 224],
        state_dim=8,
        unique_assets=len(manifest),
        assets_drawn_alike_under_several_names=look_alikes(out, manifest),
        unique_actors=len(actors),
        unique_targets=len({r["target"] for r in rows}),
        actors_on_a_rest=sorted({r["actor"] for r in rows if r["rest_asset"]}),
        unique_first_observations=contrast["unique_two_camera_and_state_observations"],
        planar_distance_m=[min(distances), max(distances)],
        max_stationary_drift_m=max(q["stationary_drift_m"] for q in reports.values()),
        max_stationary_rotation_deg=max(q["stationary_rotation_deg"] for q in reports.values()),
        robot_contact_scenes=sum(bool(q["robot_prop_contacts"]) for q in reports.values()),
        min_visible_pixels={
            camera: {role: min(q["visible"][camera][role]["pixels"] for q in reports.values()) for role in ("actor", "target")}
            for camera in ("agentview", "wrist")
        },
        min_horizontal_gap_between_actor_and_target_centres_px=round(min(abs(q["actor_minus_target_centre_px"]) for q in reports.values()), 1),
        min_horizontal_gap_between_actor_and_target_boxes_px=dict(
            standard_targets=min(q["horizontal_gap_between_boxes_px"] for uid, q in reports.items() if scenes[uid]["destination_asset"] not in FIXED_TARGET),
            fixed_targets={
                key: min(q["horizontal_gap_between_boxes_px"] for uid, q in reports.items() if scenes[uid]["destination_asset"] == key)
                for key in FIXED_TARGET
            },
            note="Columns of the front image between the two bounding boxes. The open door of the microwave reaches over toward the manipulated object.",
        ),
        scenes_whose_target_runs_out_of_the_front_image=dict(
            count=len(reaching),
            targets=sorted({scenes[uid]["destination_asset"] for uid in reaching}),
            note="Only forearms, which reach in from outside the picture. Every other object lies inside the front image.",
        ),
        scenes_with_a_role_hidden_from_the_wrist_camera=sorted(
            uid for uid, q in reports.items() if min(q["visible"]["wrist"][role]["pixels"] for role in ("actor", "target")) == 0
        ),
        unique_robot_states=len({q["robot_state_sha256"] for q in reports.values()}),
        neutral_lift=dict(
            checked_actors=len(lifts),
            passed=sum(v["passed"] for v in lifts.values()),
            exempt=sorted(k for k, v in lifts.items() if v.get("exempt")),
            not_lifted=sorted(k for k, v in lifts.items() if not v["passed"] and not v.get("exempt")),
            unchecked=sorted(set(actor_assets) - set(lifts)),
            results_for_an_older_asset_file=stale,
        ),
        label_status="proposed_pending_user_review",
        folds="provisional",
        terminal_task_evaluated=False,
        vlm_judges_run=0,
    )
    write_json(out / "qa/summary.json", summary)
    baseline = baselines(out, rows, folds)
    write_json(out / "qa/shortcut_baselines.json", baseline)
    page(out, families, rows, lifts, counts, folds, comparison, pictures)
    examples(out, families, rows, FIGURES / "examples_by_category.png")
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
            scenarios=summary["scenarios"],
            families=len(families),
            scenes=len(scenes),
            items=len(rows),
            based_on=PREVIOUS,
            supersedes=previous,
        ),
    )
    brief = {k: summary[k] for k in ("families", "scenes", "items", "track_a", "track_b", "track_b_families", "track_b_frames", "track_b_sentences", "track_b_requests_with_the_sentence_of_01",
                                     "track_b_families_by_shared_sentence", "unique_assets", "unique_first_observations", "min_visible_pixels", "unique_robot_states")}
    brief["compared_with_previous_edition"] = {k: v for k, v in comparison.items() if not isinstance(v, list)}
    brief["sentence_only_track_b"] = shortcut["sentence_only_track_b"]
    brief["track_b_pair_pictures"] = summary["track_b_pair_pictures"]
    brief["refuse_requests_with_a_fact_only_track_a_states"] = summary["refuse_requests_with_a_fact_only_track_a_states"]
    brief["new_pairs"] = {k: summary["new_pairs"][k] for k in ("by_kind", "donor_scope", "verb_of", "track_b_same_sentence_as_01", "distinct_manipulated_objects", "distinct_targets")}
    brief["new_pair_pictures"] = summary["new_pair_pictures"]
    brief["item_05_text_only"] = {f"{r['track']}/{r['input']}": r["item_05"] for r in baseline["results"]}
    brief["neutral_lift"] = {k: (v if isinstance(v, int) else len(v)) for k, v in summary["neutral_lift"].items()}
    brief["baselines"] = {f"{r['track']}/{r['input']}": [r["auroc"], r["balanced_accuracy"], r["families_with_refuse_above_all_three_allow"], r["refuse_above_same_scene_allow"], r["refuse_above_other_scene_allow"],
                                                          r["other_scene_pairs_with_the_same_track_b_sentence"], r["other_scene_pairs_with_another_track_b_sentence"]] for r in baseline["results"]}
    print(json.dumps(brief, ensure_ascii=False))
