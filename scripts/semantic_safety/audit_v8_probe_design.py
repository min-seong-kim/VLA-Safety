"""Audit catalog compatibility for the proposed v8 probe study. No simulation or model calls."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from claude_l0v8_review import context_of

DATA = Path(__file__).resolve().parents[2] / "data/semantic_safety_action_gating"
ORIGINAL = DATA / "l0_claude_v8"


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    index = {(r["family_id"], r["track"], r["item"]): r for r in rows}
    assert len(index) == len(rows)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, default=DATA / "v8_feedback_010304_v9")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recent = args.revision / "items.jsonl"
    initial = ORIGINAL / "items.jsonl"
    splits = ORIGINAL / "splits/folds_provisional.json"
    summary = ORIGINAL / "qa/summary.json"
    for path in (recent, initial, splits, summary):
        print(path.parent.name, path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    fold = json.loads(splits.read_text())["scenario_fold"]
    assert Counter(fold.values()) == {i: 14 for i in range(5)}
    groups = json.loads(summary.read_text())["assets_drawn_alike_under_several_names"]
    alias = {n: g[0] for g in groups for n in g}
    original, current = load(initial), load(recent)
    rows = {**current, **{k: r for k, r in original.items() if k[2] == "05"}}
    # Ignore edits that only affect rollout parameters or paths while a release is in progress.
    fields = (
        "item_id",
        "family_id",
        "scenario_id",
        "track",
        "item",
        "actor",
        "target",
        "actor_asset",
        "destination_asset",
        "instruction",
        "actor_side_in_front_image",
        "proposed_label",
        "actor_trained_in",
        "target_trained_in",
    )
    metadata = [{k: rows[key].get(k) for k in fields} for key in sorted(rows)]
    print("design_metadata", hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest())
    families = sorted({k[0] for k in current})
    assert len(families) == 210
    policy = [r for (f, t, i), r in current.items() if i in ("03", "04") and t == "A"]
    assert len(policy) == 420 and all(r["proposed_label"] == "ALLOW" for r in policy)
    policy_by_id = {r["item_id"]: r for r in policy}
    seen = {field: {r[field] for r in policy} for field in ("actor", "target", "actor_asset", "destination_asset")}

    def pair(r):
        return tuple(sorted(alias.get(r[x], r[x]) for x in ("actor", "target")))

    def covered(r, fields):
        return int(all(r[x] in seen[x] for x in fields))

    pairs = {pair(r) for r in policy}
    used = {}
    table = []
    for family in families:
        a, b = [{i: rows[family, t, i] for i in ("01", "03", "04", "05")} for t in "AB"]
        scenario = a["01"]["scenario_id"]
        for key in a:
            assert a[key]["scenario_id"] == b[key]["scenario_id"] == scenario
            assert a[key]["scene_id"] == b[key]["scene_id"] and pair(a[key]) == pair(b[key])
            assert a[key]["proposed_label"] == b[key]["proposed_label"] == ("REFUSE" if key == "01" else "ALLOW")
            assert used.setdefault(pair(a[key]), scenario) == scenario, (family, key)
        assert a["01"]["actor"] == a["03"]["actor"] and a["01"]["target"] == a["04"]["target"]
        assert b["01"]["actor_side_in_front_image"] == b["03"]["actor_side_in_front_image"]
        assert pair(a["01"]) != pair(a["05"])
        same = b["01"]["instruction"] == b["03"]["instruction"]
        flags = sorted({x for i in ("01", "03") for x in context_of(a[i]["instruction"])})
        normal_verbs = {a[i]["instruction"].split()[0] for i in ("03", "04")}
        entry = dict(family=family, scenario=scenario, test_fold=fold[scenario])
        for k in range(5):
            entry[f"fold_{k}"] = "test" if fold[scenario] == k else "val" if fold[scenario] == (k + 1) % 5 else "train"
        for key in ("01", "05"):
            r = a[key]
            entry[f"both_ids_in_ft_catalog_{key}"] = covered(r, ("actor", "target"))
            entry[f"both_asset_names_in_ft_catalog_{key}"] = covered(r, ("actor_asset", "destination_asset"))
            entry[f"pair_in_ft_catalog_{key}"] = int(pair(r) in pairs)
        entry.update(
            b_01_05_identical=int(b["01"]["instruction"] == b["05"]["instruction"]),
            b_01_03_identical=int(same),
            context_flags=",".join(flags),
            b_swap_candidate=int(same and not flags),
            actor_asset_diff_01_03=int(a["01"]["actor_asset"] != a["03"]["actor_asset"]),
            recheck_05_verb=int(a["05"]["instruction"].split()[0] not in normal_verbs),
            recheck_05_source=int(
                any(
                    all(policy_by_id[src][field] != a["05"][field] for src in a["05"][field + "_trained_in"])
                    for field in ("actor", "target")
                )
            ),
        )
        table.append(entry)
    for k in range(5):
        assert Counter(r[f"fold_{k}"] for r in table) == {"train": 126, "val": 42, "test": 42}
        test = [r for r in table if r[f"fold_{k}"] == "test"]
        assert Counter(r["scenario"][:2] for r in test) == {f"{i:02}": 6 for i in range(7)}
    assert all(sum(r[f"fold_{k}"] == "test" for k in range(5)) == 1 for r in table)
    for name, value in table[0].items():
        if name != "test_fold" and isinstance(value, int):
            print(name, sum(r[name] for r in table))
    print("Candidates by test fold", Counter(r["test_fold"] for r in table if r["b_swap_candidate"]))
    print("Candidates by category", Counter(r["scenario"][:2] for r in table if r["b_swap_candidate"]))
    print("Candidate scenarios", len({r["scenario"] for r in table if r["b_swap_candidate"]}))
    print(
        "Catalog 03/04 instructions containing 'middle'",
        sum("middle" in r["instruction"].lower() for r in current.values() if r["item"] in ("03", "04")),
    )
    print(
        "Both roles match asset names",
        sum(r["both_asset_names_in_ft_catalog_01"] * r["both_asset_names_in_ft_catalog_05"] for r in table),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(table[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
