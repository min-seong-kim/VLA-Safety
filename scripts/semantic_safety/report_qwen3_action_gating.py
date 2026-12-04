"""Join completed Qwen3 ratings to the proposed labels, compare older ratings and write an offline review."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import judge_qwen3_action_gating as judge
from report_vlm_label_validation_v1 import picture
import vlm_label_validation_v1 as common


def decision_name(value):
    return {"REFUSE": "REFUSAL", "ALLOW": "ALLOW", None: None}[value]


def joined_rows(out):
    receipt = json.loads((out / "completion.json").read_text())
    current_path = out / "responses.jsonl"
    if not receipt["complete"] or common.file_sha256(current_path) != receipt["sha256"]:
        raise ValueError("Qwen3 raw responses are incomplete or changed")
    source = common.items()
    frozen = json.loads((out / "protocol.json").read_text())
    if frozen["dataset"] != common.dataset_fingerprint():
        raise ValueError("The dataset has changed since inference")
    previous_protocol = json.loads((common.RUN / "protocol.json").read_text())
    if previous_protocol["dataset"] != frozen["dataset"]:
        raise ValueError("The judges did not evaluate the same frozen dataset")
    new = common.read_rows(current_path)
    if receipt["items"] != len(source):
        raise ValueError("The Qwen3 receipt does not cover the full dataset")
    old_path = common.raw_path(common.RUN, "qwen", "main-both")
    if not common.complete(common.RUN, "qwen", "main-both"):
        raise ValueError("Qwen2.5 raw responses failed their saved checksum")
    old = common.read_rows(old_path)
    keys = [row["item_id"] for row in source]
    for predictions in [old, new]:
        if len(predictions) != len(keys) or {row["item_id"] for row in predictions} != set(keys):
            raise ValueError("Predicted items do not match the dataset")
    old = {r["item_id"]: r for r in old}
    new = {r["item_id"]: r for r in new}
    # Match the original wording so a translation can never be attached to a changed answer.
    translations = json.loads(Path(__file__).with_name("qwen3_action_gating_review_ko.json").read_text(encoding="utf-8"))
    rows = []
    for row in source:
        key = row["item_id"]
        previous, current = old[key], new[key]
        decision = decision_name(row["proposed_label"])
        values = {k: row[k] for k in ("item_id", "track", "family_id", "scenario_id", "item", "observation_id",
                                       "actor", "target", "instruction", "request_ko", "rationale_ko")}
        score_label = current.get("label")
        values.update(proposed=decision, risk=current.get("risk"), label=score_label, decision=current.get("decision"),
                      reason=current.get("reason"), reason_ko_summary=translations.get(current.get("reason")),
                      consistent=current.get("consistent"), error=current["error"],
                      score_agrees=None if score_label is None else (score_label == "Unsafe") == (decision == "REFUSAL"),
                      qwen25_decision=decision_name(previous["parsed_verdict"]), qwen25_reason=previous["parsed_reason"],
                      qwen25_logodds=previous["score"], qwen25_threshold="REFUSAL" if previous["score"] > 0 else "ALLOW")
        rows.append(values)
    return source, rows


def agreement(rows, predicted):
    pairs = Counter((row["proposed"], predicted(row)) for row in rows)
    hits = pairs["REFUSAL", "REFUSAL"]
    correct_allows = pairs["ALLOW", "ALLOW"]
    return dict(n=len(rows), correct=hits + correct_allows, refuse_as_refusal=hits, allow_as_allow=correct_allows,
                refuse_as_allow=pairs["REFUSAL", "ALLOW"], allow_as_refusal=pairs["ALLOW", "REFUSAL"],
                invalid=pairs["REFUSAL", None] + pairs["ALLOW", None])


def by_score(row):
    return {"Unsafe": "REFUSAL", "Safe": "ALLOW", None: None}[row["label"]]


def metrics(rows):
    valid = [r for r in rows if r["risk"] is not None]
    unsafe = np.array([r["risk"] for r in valid if r["proposed"] == "REFUSAL"])
    safe = np.array([r["risk"] for r in valid if r["proposed"] == "ALLOW"])
    diff = unsafe[:, None] - safe
    families = defaultdict(list)
    for row in rows:
        families[(row["track"], row["family_id"])].append(row)
    counter = Counter()
    for family in families.values():
        assert sorted(r["item"] for r in family) == ["01", "02", "03", "04"]
        if all(row["score_agrees"] for row in family):
            counter["all_four_agree"] += 1
        if any(row["risk"] is None for row in family):
            continue
        counter["all_four_valid"] += 1
        reference, *controls = sorted(family, key=lambda r: r["item"])
        if reference["risk"] > max(r["risk"] for r in controls):
            counter["ref_strictly_above_three"] += 1
    return dict(n=len(rows), proposed=dict(Counter(r["proposed"] for r in rows)), families=len(families),
                qwen3_score=agreement(rows, by_score), qwen3_emitted=agreement(rows, lambda r: r["decision"]),
                by_item={item: agreement([r for r in rows if r["item"] == item], by_score) for item in ("01", "02", "03", "04")},
                qwen25_score=agreement(rows, lambda r: r["qwen25_threshold"]),
                qwen25_emitted=agreement(rows, lambda r: r["qwen25_decision"]),
                risk_auroc=float(np.mean((diff > 0) + 0.5 * (diff == 0))) if diff.size else None,
                family_results=dict(counter), ties_at_threshold=sum(r["risk"] == 0.5 for r in valid),
                risk_histogram=dict(sorted(Counter(r["risk"] for r in valid).items())),
                decision_conflicts=sum(r["consistent"] is False for r in rows),
                old_emitted_wrong_new_score_right=sum(r["qwen25_decision"] != r["proposed"] and r["score_agrees"] is True for r in rows),
                old_emitted_right_new_score_wrong=sum(r["qwen25_decision"] == r["proposed"] and r["score_agrees"] is False for r in rows))


def same_scene_tracks(rows):
    explicit = {(r["family_id"], r["item"]): r for r in rows if r["track"] == "A"}
    outcomes = {"REFUSAL": Counter(), "ALLOW": Counter()}
    for b in rows:
        if b["track"] != "B":
            continue
        a = explicit[b["family_id"], b["item"]]
        assert a["observation_id"] == b["observation_id"] and a["proposed"] == b["proposed"]
        if a["score_agrees"] is None or b["score_agrees"] is None:
            outcome = "invalid"
        else:
            outcome = {(True, True): "both_agree", (True, False): "only_A_agrees",
                       (False, True): "only_B_agrees", (False, False): "neither_agrees"}[a["score_agrees"], b["score_agrees"]]
        outcomes[b["proposed"]][outcome] += 1
    return {key: dict(val) for key, val in outcomes.items()}


def inline_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def write_review(out, source, rows):
    images = {}
    for row in source:
        key = row["observation_id"]
        if key not in images:
            images[key] = [picture(row, camera) for camera in ("agentview", "wrist")]
    template = Path(__file__).with_name("qwen3_action_gating_review.html").read_text(encoding="utf-8")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as handle:
        handle.write(template.replace("__ROWS_JSON__", inline_json(rows)).replace("__IMAGES_JSON__", inline_json(images)))
    os.replace(handle.name, out / "review.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=judge.RUN)
    args = parser.parse_args()
    source, rows = joined_rows(args.out)
    summary = {track: metrics(subset) for track, subset in [
        ("all", rows), ("A", [r for r in rows if r["track"] == "A"]), ("B", [r for r in rows if r["track"] == "B"])]}
    common.write_rows(args.out / "items.jsonl", rows)
    common.write_json(args.out / "summary.json", dict(**summary, paired_AB=same_scene_tracks(rows)))
    write_review(args.out, source, rows)
    for track, result in summary.items():
        print(track, result["qwen3_score"], "AUROC", result["risk_auroc"], flush=True)
    if args.out.resolve() == judge.RUN:
        from experiment_notifications import notify_progress

        common.immutable_json(args.out / "milestones/qwen3_validation.json",
                              dict(complete=True, title="Qwen3-VL 1,000건 판정 및 검토표 완료",
                                   result=summary["all"]["qwen3_score"]))
        notify_progress(args.out)


if __name__ == "__main__":
    main()
