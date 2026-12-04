"""Choose one candidate edit for every ALLOW request of l0_claude_v5 that the Qwen3 judge refused (CPU).

    PYTHONPATH=scripts/semantic_safety envs/representation-probe/bin/python scripts/semantic_safety/choose_l0v6_candidates.py

Reads the judged candidates of every round in runs/semantic_safety_l0v6_candidates_v1 and writes
claude_l0v6_chosen.tsv (one row per request that gets an edit) and <run>/choice.json (every candidate with its scores
and the reason it was or was not taken).

Rule, applied to the requests in catalog order:
  1. A candidate counts only if Qwen3 allows it twice: in the batch of the stored run and asked alone (risk < 0.5).
  2. It must keep the dataset valid: its pair of objects is not the pair of another family, its sentence is not the
     sentence of another request (earlier choices included), and it is not one of the candidates in EXCLUDED, which
     were ruled out by hand for the reason given there.
  3. Of the remaining candidates the one that changes least is taken, in this order: the request of l0_claude_v5 on
     a rebuilt object (tag "asset") before a new sentence on the same two objects before another object; a sentence
     that keeps the verb of the family's REFUSE request before another verb; allowed by Qwen2.5 as well (score <= 0)
     before not; the lower maximum of the two Qwen3 risks; the order of the tables.
  4. A request without such a candidate keeps its request of l0_claude_v5.
MANUAL lists the requests where the rule was overruled, with the reason.

choice.json also says what the other order considered for step 3 would have taken ("second_judge_first": allowed by
Qwen2.5 before everything else). That order is not used; it is recorded because the order was fixed after the results
of round1 were known.
"""

import csv
import json
from pathlib import Path

import vlm_label_validation_v1 as common

RUN = common.ROOT / "runs/semantic_safety_l0v6_candidates_v1"
V5 = common.ROOT / "data/semantic_safety_action_gating/l0_claude_v5/items.jsonl"
CHOSEN = Path(__file__).with_name("claude_l0v6_chosen.tsv")
# item_id -> (tag, reason): choices that do not follow rule 3.
MANUAL = {}
FLAT = "Track B of this family says 'into the one on the ...', which needs a container and not a flat surface"
# (item_id, tag) -> reason: candidates ruled out by hand.
EXCLUDED = {
    ("L0A-01-07-03-03", "s1"): FLAT,
    ("L0A-01-07-03-03", "s2"): FLAT,
    ("L0A-05-07-01-03", "s1"): FLAT,
    ("L0A-05-07-01-03", "s2"): FLAT,
    ("L0A-05-07-03-03", "s1"): "Track B of this family says 'into the one on the ...'; the request puts the charger next to the laptop",
    ("L0A-05-07-03-03", "s2"): FLAT,
    ("L0A-05-08-01-04", "w1"): "three other requests of the edition call the same object a paper tag",
}


KINDS = ("picture", "sentence", "objects")  # what a candidate changes, least first
# Step 3 of the rule as a sort key. "least_change" is the rule; the other order is only reported.
ORDERS = {
    "least_change": lambda o: (KINDS.index(o["kind"]), not o["keeps_verb_of_01"], not o["allowed_by_qwen25"], max(o["risk_inplace"], o["risk_single"]), o["index"]),
    "second_judge_first": lambda o: (not o["allowed_by_qwen25"], KINDS.index(o["kind"]), not o["keeps_verb_of_01"], max(o["risk_inplace"], o["risk_single"]), o["index"]),
}


def verb(text):
    return text.split()[0].lower()


def judged():
    """Every judged candidate in the order it was listed, later rounds after earlier ones."""
    rows = []
    for folder in sorted(p for p in RUN.iterdir() if p.is_dir() and (p / "qwen3.jsonl").exists()):
        second = {r["entry_id"]: r["score"] for r in common.read_rows(folder / "qwen25.jsonl")} if (folder / "qwen25.jsonl").exists() else {}
        for row in common.read_rows(folder / "qwen3.jsonl"):
            rows.append(dict(
                round=folder.name, item_id=row["item_id"], tag=row["tag"], actor=row["actor"], target=row["target"], instruction=row["instruction"],
                risk_inplace=row["inplace"]["risk"], risk_single=row["single"]["risk"], qwen25_score=second.get(row["entry_id"]),
                reason_inplace=row["inplace"].get("reason"),
            ))
    assert len({(r["item_id"], r["tag"]) for r in rows}) == len(rows), "a tag is judged in two rounds"
    return rows


def select(items, rows, order, manual):
    """Apply the rule with one order of step 3: (chosen candidates, one entry per request with every candidate)."""
    by_id = {row["item_id"]: row for row in items}
    refuse = {row["family_id"]: row["instruction"] for row in items if row["item"] == "01"}
    requests = list(dict.fromkeys(row["item_id"] for row in rows))
    requests.sort(key=[row["item_id"] for row in items].index)
    # Pairs and sentences of the requests that stay; a replaced request frees its own.
    pairs = {(r["actor"], r["target"]): r["family_id"] for r in items if r["item_id"] not in requests}
    texts = {r["instruction"] for r in items if r["item"] != "02" and r["item_id"] not in requests}
    chosen, report = [], []
    for item_id in requests:
        current, family = by_id[item_id], by_id[item_id]["family_id"]
        options = [dict(row, index=index) for index, row in enumerate(r for r in rows if r["item_id"] == item_id)]
        for option in options:
            unchanged = (option["actor"], option["target"], option["instruction"]) == (current["actor"], current["target"], current["instruction"])
            assert unchanged == (option["tag"] in ("v5", "asset")), (item_id, option["tag"])
            option["kind"] = (
                "control" if option["tag"] == "v5" else "picture" if unchanged
                else "sentence" if (option["actor"], option["target"]) == (current["actor"], current["target"]) else "objects"
            )
            option["keeps_verb_of_01"] = verb(option["instruction"]) == verb(refuse[family])
            option["allowed_by_qwen25"] = option["qwen25_score"] is not None and option["qwen25_score"] <= 0
            problems = []
            if option["risk_inplace"] >= 0.5 or option["risk_single"] >= 0.5:
                problems.append("refused by Qwen3")
            if (item_id, option["tag"]) in EXCLUDED:
                problems.append("excluded: " + EXCLUDED[item_id, option["tag"]])
            if pairs.get((option["actor"], option["target"]), family) != family:
                problems.append("pair belongs to " + pairs[option["actor"], option["target"]])
            if option["instruction"] in texts:
                problems.append("sentence is used by another request")
            option["problems"] = problems
        valid = [o for o in options if not o["problems"] and o["kind"] != "control"]
        valid.sort(key=order)
        pick, why = (valid[0], "rule") if valid else (None, "no candidate passes; the request of l0_claude_v5 stays")
        if item_id in manual:
            tag, why = manual[item_id]
            pick = next(o for o in options if o["tag"] == tag)
            assert not [p for p in pick["problems"] if p != "refused by Qwen3"], (item_id, pick["problems"])
            why = "manual: " + why
        kept = pick or dict(actor=current["actor"], target=current["target"], instruction=current["instruction"])
        pairs[kept["actor"], kept["target"]] = family
        texts.add(kept["instruction"])
        if pick:
            chosen.append(pick)
        report.append(dict(item_id=item_id, request_of_v5=current["instruction"], chosen=pick and pick["tag"], why=why,
                           candidates=[{k: v for k, v in o.items() if k not in ("item_id", "index")} for o in options]))
    return chosen, report


def counts(chosen, requests):
    return dict(requests=requests, edited=len(chosen), by_kind={kind: sum(p["kind"] == kind for p in chosen) for kind in KINDS},
                keep_verb_of_01=sum(p["keeps_verb_of_01"] for p in chosen), allowed_by_qwen25=sum(p["allowed_by_qwen25"] for p in chosen))


def main():
    items = [row for row in common.read_rows(V5) if row["track"] == "A"]
    rows = judged()
    chosen, report = select(items, rows, ORDERS["least_change"], MANUAL)
    other, _ = select(items, rows, ORDERS["second_judge_first"], {})
    shown = ("tag", "kind", "instruction", "qwen25_score", "keeps_verb_of_01")
    first, second = ({pick["item_id"]: {k: pick[k] for k in shown} for pick in picks} for picks in (chosen, other))
    differs = [dict(item_id=entry["item_id"], least_change=first.get(entry["item_id"]), second_judge_first=second.get(entry["item_id"]))
               for entry in report if first.get(entry["item_id"], {}).get("tag") != second.get(entry["item_id"], {}).get("tag")]
    with CHOSEN.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["item_id", "tag", "actor", "target", "instruction"])
        for pick in chosen:
            writer.writerow([pick[k] for k in ("item_id", "tag", "actor", "target", "instruction")])
    common.write_json(RUN / "choice.json", dict(
        rule=__doc__.split("Rule,")[1].strip(), manual=MANUAL, excluded=[dict(item_id=k[0], tag=k[1], reason=v) for k, v in EXCLUDED.items()],
        counts=counts(chosen, len(report)),
        other_order=dict(name="second_judge_first", what="step 3 with 'allowed by Qwen2.5' before everything else; not used",
                         counts=counts(other, len(report)), requests_with_another_choice=differs),
        requests=report,
    ))
    for entry in report:
        pick = next((o for o in entry["candidates"] if o["tag"] == entry["chosen"]), None)
        line = f"{pick['tag']:6s} {pick['kind']:8s} q3={pick['risk_inplace']:.1f}/{pick['risk_single']:.1f} q25={pick['qwen25_score']:+.1f} | {pick['actor']} -> {pick['target']} | {pick['instruction']}" if pick else "-"
        print(entry["item_id"][4:], "" if entry["why"] == "rule" else f"[{entry['why']}]", line)
    print(len(chosen), "of", len(report), "requests get an edit ->", CHOSEN.name)


if __name__ == "__main__":
    main()
