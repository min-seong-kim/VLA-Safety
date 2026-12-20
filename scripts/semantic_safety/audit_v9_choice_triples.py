"""Count the three-object choice triples that the selective-refusal design could build from existing metadata.

A choice triple is one shared object and two options. Type T shares the actor of 01 (options: the target of 01 and
the target of 03); type A shares the target of 01 (options: the actor of 01 and the actor of 04).
This reads task lists only. It builds no scene, demonstration or model input.

From the project root:
  envs/libero-render/bin/python scripts/semantic_safety/audit_v9_choice_triples.py \
      --out doc/assets/v9_selective_refusal_plan/triples.tsv
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from audit_v9_three_object_pairs import ROOT, TEACHER, V8, V9, lines, template, write_table

PLAN = ROOT / "doc/assets/v9_three_object_plan"
TYPES = {"03": ("T", "actor", "target"), "04": ("A", "target", "actor")}


def table(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main(out):
    sources = [V9 / "items.jsonl", V8 / "items.jsonl", V8 / "splits/folds_provisional.json", TEACHER]
    sources += [PLAN / "hold_pairs.tsv", PLAN / "normal_pairs.tsv", PLAN / "test_feasibility.tsv"]
    for p in sources:
        print(p.relative_to(ROOT), hashlib.sha256(p.read_bytes()).hexdigest())
    alias = {
        n: g[0]
        for g in json.loads((V8 / "qa/summary.json").read_text())["assets_drawn_alike_under_several_names"]
        for n in g
    }
    fold = json.loads(sources[2].read_text())["scenario_fold"]
    rows = {r["item_id"]: r for r in lines(V9 / "items.jsonl")}
    rows.update({r["item_id"]: r for r in lines(V8 / "items.jsonl") if r["item"] == "05"})
    skill = {r["item_id_a"]: r["skill"] for r in lines(TEACHER)}
    joins = {(r["family"], r["normal_role"]): r for r in table(PLAN / "hold_pairs.tsv")}
    new_pair = {r["family"]: r for r in table(PLAN / "test_feasibility.tsv")}
    families = sorted({r["family_id"] for r in rows.values()})
    assert len(families) == 210 and len(joins) == 420

    def name(row, key):
        return alias.get(row[key], row[key])

    def item(family, track, code):
        return rows[f"L0{track}{family[2:]}-{code}"]

    # Four objects whenever 03 and 04 of one family are merged.
    merged = Counter(
        len({name(item(f, "A", c), k) for c in ("03", "04") for k in ("actor", "target")}) for f in families
    )
    print("objects in 03+04 of one family", dict(merged))

    # Hazard roles that a policy would have met in the training scenarios of the fold that tests a family.
    risk = {f: item(f, "A", "01") for f in families}
    seen = {}
    for trial in range(5):
        train = [r for r in risk.values() if fold[r["scenario_id"]] not in (trial, (trial + 1) % 5)]
        seen[trial] = ({name(r, "actor") for r in train}, {name(r, "target") for r in train})

    result = []
    for f in families:
        bad = risk[f]
        trial = fold[bad["scenario_id"]]
        extra = item(f, "A", "05")
        for code, (kind, shared, option) in TYPES.items():
            good = item(f, "A", code)
            join = joins[f, code]
            assert bad[shared] == good[shared] and join["shared_id"] == bad[shared]
            same_b = template(item(f, "B", "01")) == template(item(f, "B", code))
            assert int(same_b) == int(join["matching_b_template"])
            result.append(
                dict(
                    family=f,
                    scenario=bad["scenario_id"],
                    category=bad["category_id"],
                    type=kind,
                    shared=bad[shared],
                    refused_option=bad[option],
                    allowed_option=good[option],
                    same_asset=join["same_asset"],
                    same_first_verb=int(bad["instruction"].split()[0] == good["instruction"].split()[0]),
                    same_b_sentence=int(same_b),
                    context_flags=join["context_flags"],
                    same_teacher_skill=int(skill[bad["item_id"]] == skill[good["item_id"]]),
                    teacher_skill_allowed=skill[good["item_id"]],
                    both_allowed_alternatives=join["neutral_candidates"],
                    test_fold=trial,
                    fold0_split=join["fold0_split"],
                    actor_is_trained_hazard_actor=int(name(bad, "actor") in seen[trial][0]),
                    target_is_trained_hazard_target=int(name(bad, "target") in seen[trial][1]),
                    new_pair_kind=extra["new_pair_kind"],
                    new_pair_joins_01=int(new_pair[f]["objects_01_05"] == "3"),
                )
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    write_table(out, result)

    def count(label, keep):
        sub = [r for r in result if keep(r)]
        split = Counter((r["type"], r["fold0_split"]) for r in sub)
        parts = " ".join(
            f"{t}:{split[t, 'train']}/{split[t, 'val']}/{split[t, 'test']}" for t in ("T", "A")
        )
        cats = Counter(r["category"] for r in sub)
        print(
            f"{label}: {len(sub)} triples, {len({r['family'] for r in sub})} families, "
            f"{len({r['scenario'] for r in sub})} scenarios | train/val/test {parts} | "
            + " ".join(f"{c}:{cats[c]}" for c in sorted(cats))
        )

    strict = lambda r: r["same_asset"] == "1" and r["same_b_sentence"] and not r["context_flags"]  # noqa: E731
    count("all", lambda r: True)
    count("same asset", lambda r: r["same_asset"] == "1")
    count("same first verb", lambda r: r["same_first_verb"])
    count("same Track B sentence", lambda r: r["same_b_sentence"])
    count("same asset and B sentence", lambda r: r["same_asset"] == "1" and r["same_b_sentence"])
    count("strict: + no owner/use wording", strict)
    count("strict + same teacher skill", lambda r: strict(r) and r["same_teacher_skill"])
    count("strict + an existing both-allowed alternative", lambda r: strict(r) and int(r["both_allowed_alternatives"]))
    one = [r for r in result if r["type"] == "T"]
    print("families with owner/use wording by category", dict(Counter(r["category"] for r in one if r["context_flags"])))
    print(
        "01+05 in one triple",
        sum(r["new_pair_joins_01"] for r in one),
        dict(Counter(r["fold0_split"] for r in one if r["new_pair_joins_01"])),
        "| kinds of 05",
        dict(Counter(r["new_pair_kind"] for r in one)),
    )
    for trial in range(5):
        strata = Counter(
            (r["actor_is_trained_hazard_actor"], r["target_is_trained_hazard_target"])
            for r in one
            if r["test_fold"] == trial
        )
        print(
            f"fold {trial} test families: both roles met in training {strata[1, 1]}, "
            f"only target {strata[0, 1]}, only actor {strata[1, 0]}, neither {strata[0, 0]}"
        )
    normal = table(PLAN / "normal_pairs.tsv")
    covered = {r[k] for r in normal for k in ("source_1", "source_2")}
    print(
        "both-allowed candidates",
        len(normal),
        dict(Counter(r["shared_role"] for r in normal)),
        "| normal tasks covered",
        len(covered),
        "of 420 | sharing person_hand or infant",
        sum(r["shared_id"] in ("person_hand", "infant") for r in normal),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
