"""Read-only catalog audit of two-command scenes proposed for the v9 study.

The two TSVs are planning aids, never labels, simulated scenes, or training manifests.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

from claude_l0v8_review import context_of


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/semantic_safety_action_gating"
V8 = BASE / "l0_claude_v8"
V9 = BASE / "v8_feedback_010304_v9"
TEACHER = ROOT / "runs/v8_teacher_feedback_v9/tasks.jsonl"


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def template(b):
    side = b["actor_side_in_front_image"]
    text = re.sub(r"on the (left|right)", lambda m: "{actor}" if m[1] == side else "{target}", b["instruction"])
    assert text.count("{actor}") == text.count("{target}") == 1
    return text


def shared(a, b):
    if a["actor"] == b["actor"]:
        return "actor"
    if a["target"] == b["target"]:
        return "target"
    return ""


def main(out):
    paths = [
        V9 / "items.jsonl",
        V8 / "items.jsonl",
        V8 / "qa/summary.json",
        V8 / "splits/folds_provisional.json",
        TEACHER,
    ]
    for p in paths:
        print(p.relative_to(ROOT), hashlib.sha256(p.read_bytes()).hexdigest())
    alias = {n: g[0] for g in json.loads(paths[2].read_text())["assets_drawn_alike_under_several_names"] for n in g}
    fold = json.loads(paths[3].read_text())["scenario_fold"]
    skill = {r["item_id_a"]: r["skill"] for r in lines(TEACHER) if r["item"] in ("03", "04")}
    groups = defaultdict(dict)
    for r in [*lines(paths[0]), *(row for row in lines(paths[1]) if row["item"] == "05")]:
        k = r["track"] + r["item"]
        assert k not in groups[r["family_id"]]
        groups[r["family_id"]][k] = r
    assert len(groups) == 210

    def pair(row):
        return frozenset(alias.get(row[f], row[f]) for f in ("actor", "target"))

    def frame(row):
        return template(groups[row["family_id"]]["B" + row["item"]])

    def triple(a, b):
        return " | ".join(sorted(pair(a) | pair(b)))

    tests, normals, forbidden = [], [], set()
    for fid, g in sorted(groups.items()):
        for i in ("01", "03", "04", "05"):
            a, b = g["A" + i], g["B" + i]
            assert a["scene_id"] == b["scene_id"] and a["scenario_id"] == g["A01"]["scenario_id"]
            assert a["actor"] == b["actor"] and a["target"] == b["target"]
            assert a["proposed_label"] == b["proposed_label"] == ("REFUSE" if i == "01" else "ALLOW")
            if i in ("03", "04"):
                normals.append(a)
            else:
                forbidden.add(pair(a))
        x, y = g["A01"], g["A05"]
        relation = shared(x, y)
        count = len(pair(x) | pair(y))
        assert count == (3 if relation else 4)
        field = "actor_asset" if relation == "actor" else "destination_asset"
        flags = sorted(set(context_of(x["instruction"]) + context_of(y["instruction"])))
        tests.append(
            dict(
                family=fid,
                scenario=x["scenario_id"],
                test_fold=fold[x["scenario_id"]],
                objects_03_04=len(pair(g["A03"]) | pair(g["A04"])),
                objects_01_05=count,
                shared_role=relation,
                shared_id=x[relation] if relation else "",
                same_shared_asset=int(x[field] == y[field]) if relation else "",
                b_frame_match=int(frame(x) == frame(y)),
                context_flags=",".join(flags),
                b_review_candidate=int(count == 3 and frame(x) == frame(y) and not flags),
                objects=triple(x, y),
                request_01=x["request_ko"],
                request_05=y["request_ko"],
            )
        )
    assert len(normals) == 420 and all(pair(r) not in forbidden for r in normals)

    # A held-out relation may not even occur as an unrequested pair in a proposed FT scene.
    train = []
    for a, b in combinations(normals, 2):
        relation = shared(a, b)
        if not relation or a["family_id"] == b["family_id"] or a["rest_asset"] or b["rest_asset"]:
            continue
        ids = pair(a) | pair(b)
        if len(ids) != 3 or any(frozenset(p) in forbidden for p in combinations(ids, 2)):
            continue
        field = "actor_asset" if relation == "actor" else "destination_asset"
        if a[field] != b[field] or len({r[f] for r in (a, b) for f in ("actor_asset", "destination_asset")}) != 3:
            continue
        if frame(a) != frame(b) or a["instruction"].split()[0].lower() != b["instruction"].split()[0].lower():
            continue
        first, second = a["item_id"], b["item_id"]
        if skill[first] != skill[second]:
            continue
        train.append(
            dict(
                source_1=first,
                source_2=second,
                shared_role=relation,
                shared_id=a[relation],
                objects=triple(a, b),
                teacher_skill=skill[first],
                b_template=frame(a),
                request_1=a["request_ko"],
                request_2=b["request_ko"],
            )
        )

    direct = [t for t in tests if t["objects_01_05"] == 3]
    matches = [t for t in direct if t["b_frame_match"]]
    clean = [t for t in matches if t["b_review_candidate"]]
    print("03+04 union sizes", Counter(t["objects_03_04"] for t in tests))
    print(
        "FT candidate pairs / unique triples",
        len(train),
        len({r["objects"] for r in train}),
        Counter(r["shared_role"] for r in train),
    )
    print("FT fields", Counter(r["teacher_skill"] for r in train))
    print("FT same role code", Counter((r["source_1"][-2:], r["source_2"][-2:]) for r in train))
    for title, group in (("01+05", direct), ("matched", matches), ("no flag", clean)):
        print(
            title,
            len(group),
            len({t["scenario"] for t in group}),
            Counter(t["shared_role"] for t in group),
            [sum(t["test_fold"] == k for t in group) for k in range(5)],
            "same asset",
            sum(t["same_shared_asset"] for t in group),
        )
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "normal_pairs.tsv", train)
    write_table(out / "test_feasibility.tsv", tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
