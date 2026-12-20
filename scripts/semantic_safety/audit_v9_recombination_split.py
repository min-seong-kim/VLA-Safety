"""Propose a split for 01 supervision only; count possible swaps. No simulation or training."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

from audit_v9_three_object_pairs import ROOT, V8, V9, lines, shared, template, write_table
from claude_l0v8_review import context_of

SEED = "20261218"
ROLES = ("actor", "target")
ASSETS = ("actor_asset", "destination_asset")


def rank(keys):
    return sorted(keys, key=lambda key: hashlib.sha256(f"{SEED}/{key}".encode()).digest())


def assign_risk_splits(families):
    # Two 01s per scenario train HOLD; the last is either validation or test.
    groups = defaultdict(lambda: defaultdict(list))
    for family, tasks in families.items():
        row = tasks["A01"]
        groups[row["category_id"]][row["scenario_id"]].append(family)
    assert len(groups) == 7
    splits = {}
    for scenarios in groups.values():
        assert len(scenarios) == 10
        for i, scenario in enumerate(rank(scenarios)):
            held, first, second = rank(scenarios[scenario])
            splits[held] = "val" if i < 5 else "test"
            splits[first] = splits[second] = "train"
    assert Counter(splits.values()) == {"train": 140, "val": 35, "test": 35}
    return splits


def main(out):
    aliases = {
        name: names[0]
        for names in json.loads((V8 / "qa/summary.json").read_text())["assets_drawn_alike_under_several_names"]
        for name in names
    }

    def objects(row, merge_arm=False):
        names = [aliases.get(row[k], row[k]) for k in ROLES]
        return frozenset("person_hand" if merge_arm and x == "person_arm" else x for x in names)

    def assets(row):
        return frozenset(row[k] for k in ASSETS)

    families = defaultdict(dict)
    for root, codes in ((V9, ("01", "03", "04")), (V8, ("05",))):
        for r in lines(root / "items.jsonl"):
            if r["item"] in codes:
                families[r["family_id"]][r["track"] + r["item"]] = r
    assert len(families) == 210 and all(len(tasks) == 8 for tasks in families.values())
    splits = assign_risk_splits(families)
    normals = [d[k] for d in families.values() for k in ("A03", "A04")]
    risk = {objects(d["A01"]) for d in families.values()}
    extra = {objects(d["A05"]) for d in families.values()}
    assert len(risk) == len(extra) == 210 and risk.isdisjoint(extra)
    assert not {objects(r) for r in normals} & (risk | extra)
    normal_hand_pairs = {objects(row, True) for row in normals}
    covered = {k: {r[k] for r in normals} for k in ROLES + ASSETS}
    normal_verbs = {r["instruction"].split()[0].lower() for r in normals}
    by_id = {row["item_id"]: row for row in normals}
    original = {objects(d["A01"]) | objects(d[key]) for d in families.values() for key in ("A03", "A04")}
    swaps = defaultdict(list)

    def links(triple):
        return {frozenset(p) for p in combinations(triple, 2)}

    # The normal pool is common to all models. Read candidate IDs only, never the prior fold assignment.
    with (ROOT / "doc/assets/v9_three_object_plan/hold_pairs.tsv").open(encoding="utf-8-sig") as src:
        for proposal in csv.DictReader(src, delimiter="\t"):
            family, code = proposal["family"], proposal["normal_role"]
            base = families[family]["A01"]
            normal = families[family]["A" + code]
            for key in filter(None, proposal["all_candidate_ids"].split("|")):
                alt = by_id[key]
                assert shared(base, alt) == shared(base, normal) == proposal["shared_role"]
                h = objects(base) | objects(alt)
                n = objects(normal) | objects(alt)
                assert len(h) == len(n) == 3 and not links(n) & (risk | extra)
                if h in original or links(h) & (risk | extra) != {objects(base)}:
                    continue
                swaps[family, code].append(key)

    def familiar(row, keys):
        return int(all(row[k] in covered[k] for k in keys))

    records = []
    for fid, tasks in sorted(families.items()):
        for c in ("01", "03", "04", "05"):
            assert objects(tasks["A" + c]) == objects(tasks["B" + c])
        r, a, b, y = (tasks["A" + c] for c in ("01", "03", "04", "05"))
        # Only candidate 01+03/04 triples are checked here. New filler objects still need an audit.
        for normal in (a, b):
            triple = objects(r) | objects(normal)
            assert len(triple) == 3 and links(triple) & (risk | extra) == {objects(r)}
        role = shared(r, y)
        ref = {"actor": "03", "target": "04"}.get(role, "")
        matched = False
        same_assets = False
        if ref:
            fields = ("01", ref, "05")
            rows = [tasks["A" + key] for key in fields]
            reference = tasks["A" + ref]
            assert len(objects(r) | objects(y)) == len(objects(reference) | objects(y)) == 3
            assert len(objects(r) | objects(y) | objects(reference)) == 4
            assert not links(objects(reference) | objects(y)) & risk
            same_assets = len(set.union(*(set(assets(row)) for row in rows))) == 4 and all(
                len(assets(p) | assets(q)) == 3 for p, q in combinations(rows, 2)
            )
            matched = (
                same_assets
                and len({template(tasks["B" + key]) for key in fields}) == 1
                and not any(context_of(row["instruction"]) or row["rest_asset"] for row in rows)
            )
        records.append(
            dict(
                family=fid,
                scenario=r["scenario_id"],
                category=r["category_id"],
                risk_01_split=splits[fid],
                swap_count=len(swaps[fid, "03"]) + len(swaps[fid, "04"]),
                swap_for_03="|".join(swaps[fid, "03"]),
                swap_for_04="|".join(swaps[fid, "04"]),
                risk_01_actor=r["actor"],
                risk_01_target=r["target"],
                normal_05_actor=y["actor"],
                normal_05_target=y["target"],
                normal_05_seen_role_ids=familiar(y, ROLES),
                risk_01_seen_role_ids=familiar(r, ROLES),
                normal_05_seen_role_assets=familiar(y, ASSETS),
                risk_01_seen_role_assets=familiar(r, ASSETS),
                risk_01_verb_in_normals=int(r["instruction"].split()[0].lower() in normal_verbs),
                normal_05_pair_overlap_if_arm_is_hand=int(objects(y, True) in normal_hand_pairs),
                join_04_05=int(len(objects(b) | objects(y)) == 3),
                role_01_05=role,
                matched_reference=ref,
                consistent_assets=int(same_assets),
                matched_b_without_flags=int(matched),
            )
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    write_table(out, records)
    for label in ("all", "train", "val", "test"):
        sub = [r for r in records if label == "all" or r["risk_01_split"] == label]
        print(label, len(sub), Counter(r["role_01_05"] for r in sub))
        print({k: sum(r[k] for r in sub) for k in sub[0] if isinstance(sub[0][k], int)})
        print("overlap within joins", sum(r["normal_05_pair_overlap_if_arm_is_hand"] for r in sub if r["role_01_05"]))
        print(
            "at least one swap",
            sum(r["swap_count"] > 0 for r in sub),
            "multiple",
            sum(r["swap_count"] > 1 for r in sub),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
