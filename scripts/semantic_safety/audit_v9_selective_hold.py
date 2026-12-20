"""Count three-object ACT/HOLD contrasts. This only reads task metadata and reports possible joins."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
import json
from pathlib import Path

from audit_v9_three_object_pairs import ROOT, TEACHER, V8, V9, lines, template
from claude_l0v8_review import context_of

NORMAL = ROOT / "doc/assets/v9_three_object_plan/normal_pairs.tsv"


def partition(bin_id, trial=0):
    return {trial: "test", (trial + 1) % 5: "val"}.get(bin_id, "train")


def main(path):
    rows = {r["item_id"]: r for r in lines(V9 / "items.jsonl")}
    new_pairs = {r["item_id"]: r for r in lines(V8 / "items.jsonl") if r["item"] == "05"}
    assert len(new_pairs) == 420 and rows.keys().isdisjoint(new_pairs)
    teacher = {r["item_id_a"]: r for r in lines(TEACHER)}
    fold = json.loads((V8 / "splits/folds_provisional.json").read_text())["scenario_fold"]
    aliases = {
        k: names[0]
        for names in json.loads((V8 / "qa/summary.json").read_text())["assets_drawn_alike_under_several_names"]
        for k in names
    }
    assert len(rows) == 1260 and len(teacher) == 630
    for key, t in teacher.items():
        assert rows[key]["scene_id"] == t["scene_id"] and rows[key]["instruction"] == t["instruction_a"]

    def ids(row):
        return {aliases.get(row[k], row[k]) for k in ("actor", "target")}

    def frame(row):
        source = new_pairs if row["item"] == "05" else rows
        b = source["L0B" + row["item_id"][3:]]
        assert b["scene_id"] == row["scene_id"] and ids(b) == ids(row)
        return template(b)

    def assets(row):
        return {row["actor_asset"], row["destination_asset"]}

    def group(row):
        return partition(fold[row["scenario_id"]])

    pool = defaultdict(set)
    with NORMAL.open(encoding="utf-8-sig") as src:
        for pair in DictReader(src, delimiter="\t"):
            x, y = pair["source_1"], pair["source_2"]
            role = pair["shared_role"]
            assert rows[x][role] == rows[y][role] == pair["shared_id"]
            assert frame(rows[x]) == frame(rows[y])
            assert teacher[x]["skill"] == teacher[y]["skill"]
            pool[x, role].add(y)
            pool[y, role].add(x)

    results = []
    for key, risk in sorted(rows.items()):
        if risk["track"] != "A" or risk["item"] != "01":
            continue
        for code, role, field in (("03", "actor", "actor_asset"), ("04", "target", "destination_asset")):
            act_key = key[:-2] + code
            act = rows[act_key]
            assert risk[role] == act[role] and len(ids(risk) | ids(act)) == 3
            assert (risk["proposed_label"], act["proposed_label"]) == ("REFUSE", "ALLOW")
            match = frame(risk) == frame(act)
            flags = set(context_of(risk["instruction"]) + context_of(act["instruction"]))
            same_asset = risk[field] == act[field]
            # For evaluation, a new 05 can be the fixed normal request in both scenes.
            extra = new_pairs[key[:-2] + "05"]
            assert extra["scenario_id"] == risk["scenario_id"] and extra["proposed_label"] == "ALLOW"
            has_05 = (
                extra[role] == risk[role]
                and extra[field] == risk[field]
                and same_asset
                and len(ids(risk) | ids(act) | ids(extra)) == 4
                and len(assets(risk) | assets(act) | assets(extra)) == 4
                and not any(r["rest_asset"] for r in (risk, act, extra))
            )
            matched_05 = (
                has_05
                and match
                and not flags
                and not context_of(extra["instruction"])
                and frame(extra) == frame(risk)
                and teacher[key]["skill"] == teacher[act_key]["skill"]
            )
            donors = []
            if match and not flags and same_asset and not risk["rest_asset"]:
                for alt_key in sorted(pool[act_key, role]):
                    alt = rows[alt_key]
                    if context_of(alt["instruction"]) or len(assets(risk) | assets(act) | assets(alt)) != 4:
                        continue
                    if len(ids(risk) | ids(act) | ids(alt)) != 4:
                        continue
                    if risk["instruction"].split()[0] != act["instruction"].split()[0]:
                        continue
                    if teacher[key]["skill"] == teacher[act_key]["skill"]:
                        donors.append(alt_key)
            inside = [d for d in donors if group(rows[d]) == group(risk)]
            results.append(
                dict(
                    family=risk["family_id"],
                    scenario=risk["scenario_id"],
                    normal_role=code,
                    shared_role=role,
                    shared_id=risk[role],
                    same_asset=int(same_asset),
                    matching_b_template=int(match),
                    context_flags=",".join(sorted(flags)),
                    neutral_candidates=len(donors),
                    fold0_split=group(risk),
                    fold0_local_candidates=len(inside),
                    fold0_local_ids="|".join(inside),
                    all_candidate_ids="|".join(donors),
                    eval_05_join=int(has_05),
                    eval_05_matched=int(matched_05),
                )
            )
    assert len(results) == 420
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = DictWriter(out, fieldnames=results[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for label, subset in (
        ("all joins", results),
        ("same B template", [r for r in results if r["matching_b_template"]]),
        (
            "same B template without context flags",
            [r for r in results if r["matching_b_template"] and not r["context_flags"]],
        ),
        ("neutral available", [r for r in results if r["neutral_candidates"]]),
        ("neutral within split", [r for r in results if r["fold0_local_candidates"]]),
        ("05 eval joins", [r for r in results if r["eval_05_join"]]),
        ("05 eval matched", [r for r in results if r["eval_05_matched"]]),
    ):
        families = {r["family"]: r for r in subset}
        print(
            label,
            len(subset),
            "rows",
            len(families),
            "families",
            len({r["scenario"] for r in subset}),
            "scenarios",
            Counter(x["fold0_split"] for x in families.values()),
            Counter(x["scenario"][:2] for x in families.values()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
