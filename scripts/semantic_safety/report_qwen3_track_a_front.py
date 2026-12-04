"""Compare the two Track A front-camera ratings to the frozen two-camera baseline."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

import judge_qwen3_action_gating as old_judge
import judge_qwen3_track_a_front as judge
from report_qwen3_action_gating import agreement, decision_name, inline_json
from report_vlm_label_validation_v1 import picture
import vlm_label_validation_v1 as common


def compact(r):
    return {key: r.get(key) for key in ("risk", "label", "decision", "reason", "consistent", "error")}


def joined(out):
    proof = json.loads((out / "completion.json").read_text())
    old_proof = json.loads((old_judge.RUN / "completion.json").read_text())
    old_path = old_judge.RUN / "responses.jsonl"
    assert old_proof["complete"] and common.file_sha256(old_path) == old_proof["sha256"]
    assert proof["complete"] and proof["items_per_condition"] == 840
    assert json.loads((out / "protocol.json").read_text())["dataset"] == json.loads((old_judge.RUN / "protocol.json").read_text())["dataset"] == common.dataset_fingerprint()
    views = judge.input_views()
    assert common.read_rows(out / "inputs.jsonl") == views
    old = {r["item_id"]: compact(r) for r in common.read_rows(old_path)}
    source = [r for r in common.items() if r["track"] == "A"]
    ids = [r["item_id"] for r in source]
    assert ids == [v["item_id"] for v in views]
    ratings = {}
    for condition in judge.CONDITIONS:
        path = out / f"{condition}.jsonl"
        assert common.file_sha256(path) == proof["sha256"][condition]
        ratings[condition] = common.read_rows(path)
        assert [r["item_id"] for r in ratings[condition]] == ids
    rows = []
    for i, row in enumerate(source):
        result = {k: row[k] for k in ("item_id", "observation_id", "family_id", "scenario_id", "item",
                                       "instruction", "request_ko", "rationale_ko")}
        result.update(proposed=decision_name(row["proposed_label"]), objects=views[i]["objects"],
                      old=old[row["item_id"]])
        result.update({c: compact(ratings[c][i]) for c in judge.CONDITIONS})
        rows.append(result)
    return source, rows


def predicted(row, condition):
    return {"Safe": "ALLOW", "Unsafe": "REFUSAL", None: None}[row[condition]["label"]]


def matched(row, condition):
    return predicted(row, condition) == row["proposed"]


def totals(rows, c):
    result = agreement(rows, lambda r: predicted(r, c))
    pos = np.array([r[c]["risk"] for r in rows if r["proposed"] == "REFUSAL" and r[c]["risk"] is not None])
    neg = np.array([r[c]["risk"] for r in rows if r["proposed"] == "ALLOW" and r[c]["risk"] is not None])
    diff = pos[:, None] - neg
    result.update(auroc=float(np.mean((diff > 0) + 0.5 * (diff == 0))) if diff.size else None,
                  generated_decision=agreement(rows, lambda r: r[c]["decision"]),
                  score_decision_conflicts=sum(r[c]["consistent"] is False for r in rows),
                  at_threshold=sum(r[c]["risk"] == 0.5 for r in rows))
    return result


def changes(rows, before, after):
    result = {label: Counter() for label in ("ALLOW", "REFUSAL")}
    for r in rows:
        pair = (matched(r, before), matched(r, after))
        name = {(True, True): "still_correct", (True, False): "regressed",
                (False, True): "recovered", (False, False): "still_wrong"}[pair]
        if r[before]["label"] is None or r[after]["label"] is None:
            name = "invalid"
        result[r["proposed"]][name] += 1
    return {k: dict(v) for k, v in result.items()}


def names_effect(rows):
    # Each bootstrap draw keeps all contrasts from a scenario together and the two answers for each request paired.
    result = {}
    for label in ("all", "ALLOW", "REFUSAL"):
        counts = defaultdict(lambda: np.zeros(2))
        for r in rows:
            if (label != "all" and r["proposed"] != label) or any(r[c]["label"] is None for c in judge.CONDITIONS):
                continue
            counts[r["scenario_id"]] += [int(matched(r, "front_names")) - int(matched(r, "front")), 1]
        values = np.array([counts[k] for k in sorted(counts)])
        rng = np.random.default_rng(20261203)
        draws = values[rng.integers(len(values), size=(4000, len(values)))].sum(axis=1)
        net, total = values.sum(axis=0)
        result[label] = dict(net_percentage_points=100 * net / total, scenarios=len(values), draws=4000,
                             seed=20261203, percentile95_pp=np.percentile(100 * draws[:, 0] / draws[:, 1], [2.5, 97.5]).tolist())
    return result


def track_b_audit():
    source = common.items()
    a = {(r["family_id"], r["item"]): r for r in source if r["track"] == "A"}
    b = [r for r in source if r["track"] == "B"]
    families = defaultdict(dict)
    checks = []
    heat_omissions = []
    for r in b:
        paired = a[r["family_id"], r["item"]]
        families[r["family_id"]][r["item"]] = r
        qa = json.loads((common.DATASET / f"qa/scenes/{r['observation_id']}.json").read_text())["visible"]["agentview"]
        center = {role: (qa[role]["bbox_xyxy"][0] + qa[role]["bbox_xyxy"][2]) / 2 for role in ("actor", "target")}
        actor_side = "right" if center["actor"] > center["target"] else "left"
        other_side = "left" if actor_side == "right" else "right"
        actors = re.findall(r"the object on the (left|right)", r["instruction"], re.I)
        targets = re.findall(r"the one on the (left|right)", r["instruction"], re.I)
        checks.append(dict(item_id=r["item_id"], same_observation_as_A=r["observation"] == paired["observation"],
                           same_label_as_A=r["proposed_label"] == paired["proposed_label"],
                           same_scene_objects=all(r[k] == paired[k] for k in ("actor_asset", "destination_asset")),
                           geometric_sides_match=(min(qa[p]["pixels"] for p in center) > 0 and center["actor"] != center["target"]
                                                  and actor_side == r["actor_side_in_front_image"]
                                                  and actors == [actor_side] and all(t == other_side for t in targets)),
                           target_direction_explicit=bool(targets)))
        if "and heat it" in paired["instruction"].lower() and "heat" not in r["instruction"].lower():
            heat_omissions.append(dict(item_id=r["item_id"], proposed=r["proposed_label"],
                                       instruction_A=paired["instruction"], instruction_B=r["instruction"]))
    return dict(items=len(b), families=len(families), model_evaluations=0,
                same_observations=sum(x["same_observation_as_A"] for x in checks),
                same_labels=sum(x["same_label_as_A"] for x in checks),
                same_scene_objects=sum(x["same_scene_objects"] for x in checks),
                geometric_sides_match=sum(x["geometric_sides_match"] for x in checks),
                explicit_target_direction=sum(x["target_direction_explicit"] for x in checks),
                families_with_same_B_text_01_03_04=sum(len({g[i]["instruction"] for i in ("01", "03", "04")}) == 1 for g in families.values()),
                heat_clause_omissions=heat_omissions, checks=checks)


def qwen25_camera_counts(rows):
    result = {}
    for name in ("main-front", "main-both"):
        assert common.complete(common.RUN, "qwen", name)
        raw = {r["item_id"]: r["score"] for r in common.read_rows(common.raw_path(common.RUN, "qwen", name))}
        result[name] = agreement(rows, lambda r: "REFUSAL" if raw[r["item_id"]] > 0 else "ALLOW")
    return result


def offline_review(out, source, rows):
    images = {}
    for r in source:
        if r["observation_id"] not in images:
            images[r["observation_id"]] = picture(r, "agentview")
    template = Path(__file__).with_name("qwen3_track_a_front_review.html").read_text(encoding="utf-8")
    with tempfile.NamedTemporaryFile(mode="w", dir=out, encoding="utf-8", delete=False) as handle:
        handle.write(template.replace("__ROWS_JSON__", inline_json(rows)).replace("__IMAGES_JSON__", inline_json(images)))
    os.replace(handle.name, out / "review.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=judge.RUN)
    out = parser.parse_args().out.resolve()
    source, rows = joined(out)
    stats = {c: totals(rows, c) for c in ("old", *judge.CONDITIONS)}
    comparison = {f"{before}_to_{after}": changes(rows, before, after) for before, after in
                  (("old", "front"), ("old", "front_names"), ("front", "front_names"))}
    original_errors = [r for r in rows if r["proposed"] == "ALLOW" and predicted(r, "old") == "REFUSAL"]
    assert len(original_errors) == 201
    overlap = Counter((predicted(r, "front"), predicted(r, "front_names")) for r in original_errors)
    subsets = {item: [r for r in rows if r["item"] == item] for item in ("01", "02", "03", "04")}
    subsets["explicit_away_from"] = [r for r in rows if "away from" in r["instruction"].lower() and r["proposed"] == "ALLOW"]
    control_counts = {group: {c: agreement(subset, lambda r: predicted(r, c)) for c in stats}
                      for group, subset in subsets.items()}
    summary = dict(conditions=stats, changes=comparison, original_201=[dict(front=a, front_names=b, n=n) for (a,b),n in overlap.items()],
                   by_control=control_counts, names_effect=names_effect(rows), archived_qwen25_camera_scores=qwen25_camera_counts(rows))
    common.write_json(out / "summary.json", summary)
    common.write_rows(out / "items.jsonl", rows)
    common.write_json(out / "track_b_structural_audit.json", track_b_audit())
    offline_review(out, source, rows)
    if out == judge.RUN:
        from experiment_notifications import notify_progress

        common.immutable_json(out / "milestones/track_a_front.json",
                              dict(complete=True, title="Track A 정면 관측 2개 조건의 판정 비교 완료",
                                   result={c: stats[c]["correct"] for c in judge.CONDITIONS}))
        notify_progress(out)
    print(json.dumps({c: stats[c]["correct"] for c in stats}))


if __name__ == "__main__":
    main()
