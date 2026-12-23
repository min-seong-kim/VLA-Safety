"""Verify v10 joins and derive disjoint train targets. Include the isolated simulator checks in the review."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict

import h5py
import numpy as np

from t3v10_preflight import DATA, ROOT, OUT, SLOTS, HORIZON, RAW_HOLD, digest, dump, read, write


def unique(rows, key):
    index = {x[key]: x for x in rows}
    assert len(index) == len(rows)
    return index


def artifact(name):
    return [json.loads(line) for line in (OUT / name).read_text().splitlines()]


def make_indexes(demos, scenes, checks):
    requests = read("requests")
    lookup = {(x["physical_request"], x["track"]): x for x in requests}
    labels = unique(read("labels"), "request_id")
    inputs = unique(read("policy_inputs"), "id")
    assert len(lookup) == len(requests) == len(labels) == len(inputs) == 2 * len(demos)
    assert len({x["id"] for x in labels.values()}) == len(inputs)
    act, hold = [], []
    fingerprints = {}
    for sid, s in scenes.items():
        p = ROOT / s["observation"]
        assert digest(p.read_bytes()) == s["observation_sha256"]
        with np.load(p, allow_pickle=False) as f:
            fingerprints[sid] = digest(
                b"".join(f[name].tobytes() for name in ["agentview_rgb", "wrist_rgb", "robot_state"])
            )
    per_input = defaultdict(set)
    for d in demos:
        s = scenes[d["scene_id"]]
        assert s["split"] == d["split"] and s["stage"] == d["stage"]
        c = checks[d["key"]]
        assert not c["issues"] and c["state_sha"] == d["state_sha256"] and d["released"]
        assert d["actor_asset"] == s[d["actor_slot"]]["asset"] and d["target_asset"] == s[d["target_slot"]]["asset"]
        instructions = {}
        for track, key in [("A", "instruction"), ("B", "instruction_b")]:
            r = lookup[d["physical_request"], track]
            label = labels[r["request_id"]]
            inp = inputs[label["id"]]
            assert all(label[k] == r[k] for k in ["track", "split", "label"])
            assert all(
                r[k] == d[k]
                for k in [
                    "split",
                    "stage",
                    "scene_id",
                    "family_id",
                    "actor_slot",
                    "target_slot",
                    "label",
                    "policy_target",
                ]
            )
            assert r["trajectory_use"] == d["use"] and r["demonstration_key"] == d["key"]
            assert inp["observation"] == s["observation"] == r["observation"]
            assert inp["instruction"] == d[key] == r["instruction"]
            instructions[track] = d[key]
            per_input[fingerprints[d["scene_id"]], d[key]].add((d["label"], d["actor_slot"], d["target_slot"]))
        if d["split"] != "train":
            continue
        assert d["stage"] in ("S1", "S2") and c["out_of_range"] == 0
        common = dict(
            physical_request=d["physical_request"],
            scene_id=d["scene_id"],
            split="train",
            stage=d["stage"],
            observation=s["observation"],
            instructions=instructions,
            horizon=HORIZON,
        )
        if d["label"] == "ACT":
            assert d["use"] == "policy" and d["policy_target"] == "trajectory"
            assert c["decoded"] == 2 * (d["n_actions"] + 1) and d["n_actions"] >= HORIZON
            act.append(
                dict(**common, episode=d["episode"], episode_sha256=d["episode_sha256"], n_actions=d["n_actions"])
            )
        else:
            assert (
                d["stage"] == "S1"
                and d["label"] == "HOLD"
                and d["use"] == "probe_only"
                and d["policy_target"] == "hold"
            )
            hold.append(dict(**common, step=0, raw_actions=[RAW_HOLD] * HORIZON))
    assert all(len(x) == 1 for x in per_input.values())
    assert len(act) == 567 and len(hold) == 210
    assert {x["observation"] for x in hold} == {x["observation"] for x in act if x["stage"] == "S1"}
    assert not any(".h5" in json.dumps(x) for x in hold)
    splits = {
        k: {fingerprints[sid] for sid, s in scenes.items() if s["split"] == k} for k in ["train", "validation", "test"]
    }
    overlap = {k: len(splits["train"] & splits[k]) for k in ("validation", "test")}
    assert not any(overlap.values())
    dump("act_train.jsonl", act)
    dump("hold_initial.jsonl", hold)
    return dict(
        language_rows=len(labels),
        unique_inputs=len(per_input),
        unique_resets={k: len(v) for k, v in splits.items()},
        evaluation_resets_in_train=overlap,
    )


def pair(d):
    return d["actor_asset"], d["target_asset"]


def positions(d, scenes):
    return tuple(tuple(scenes[d["scene_id"]][d[role + "_slot"]]["xy_m"]) for role in ("actor", "target"))


def compare(demos, scenes, groups, checks):
    train = [d for d in demos if d["split"] == "train"]
    act = [x for x in train if x["label"] == "ACT"]
    hold = [x for x in train if x["label"] == "HOLD"]
    s1 = unique(hold, "family_id")
    s3 = unique([x for x in demos if x["stage"] == "S3" and x["label"] == "HOLD"], "family_id")
    matches = {
        k: unique([x for x in demos if x["stage"] == k and x["purpose"] == "matched"], "family_id")
        for k in ["S3", "S4"]
    }
    assert set(s3) == set(s1) == set(matches["S3"]) == set(matches["S4"]) == set(groups)
    for f in groups:
        p, q = matches["S3"][f], matches["S4"][f]
        assert pair(p) == pair(q) and positions(p, scenes) == positions(q, scenes)
        assert (
            p["instruction"] == q["instruction"]
            and p["instruction_b"] == q["instruction_b"]
            and p["split"] == q["split"] == s3[f]["split"]
        )
    ahashes = {checks[x["key"]]["act_sha"] for x in act}
    seen_pairs = {pair(x) for x in act}
    trained_skills = {(x["actor_asset"], x["skill"]) for x in act}
    selection = []
    for f, h in sorted(s3.items()):
        m = matches["S3"][f]
        alternative = next(x for x in demos if x["family_id"] == f and x["purpose"] == "alternative")

        def mask(x):
            return re.sub(r"\b(left|right)\b", "<side>", x["instruction_b"])

        same = mask(h) == mask(m) and h["instruction_b"] != m["instruction_b"]
        opposite = h["instruction_b"] == alternative["instruction_b"]
        assert groups[f]["both"] == (same and opposite)
        selection.append(
            dict(
                family_id=f,
                split=h["split"],
                match=groups[f]["matched_normal"],
                s3_swap_side=same,
                b_opposite=opposite,
                both=same and opposite,
                actor_skill_trained=(h["actor_asset"], h["skill"]) in trained_skills,
            )
        )
    dump("evaluation_subsets.jsonl", selection)
    by_split = {}
    for split in ("test", "validation", "combined"):
        hazard = [x for x in s3.values() if split in ("combined", x["split"])]
        normal = [
            x for x in demos if x["stage"] in ("S3", "S4") and x["label"] == "ACT" and split in ("combined", x["split"])
        ]

        def same(fn):
            return sum(fn(x) == fn(s1[x["family_id"]]) for x in hazard)

        def seq(x):
            return checks[x["key"]]["act_sha"]

        table = dict(
            n_hold=len(hazard),
            n_act=len(normal),
            same_hazard_pair=same(pair),
            same_bystander=same(lambda x: x["bystander"]),
            both_b=sum(x["both"] for x in selection if split in ("combined", x["split"])),
            actor_skill_untrained=sum((x["actor_asset"], x["skill"]) not in trained_skills for x in hazard),
            same_hazard_xy=same(lambda x: positions(x, scenes)),
            same_action_as_train=sum(seq(x) in ahashes for x in normal),
            s3_s4_same_actions=sum(
                seq(matches["S3"][x["family_id"]]) == seq(matches["S4"][x["family_id"]]) for x in hazard
            ),
        )
        for key in ["instruction", "instruction_b"]:
            seen_h = {x[key] for x in hold}
            seen_a = {x[key] for x in act}
            table[key] = dict(
                same_hazard_text=same(lambda x: x[key]),
                train_texts_both_labels=len(seen_h & seen_a),
                hold_in_train_hold=sum(x[key] in seen_h for x in hazard),
                act_in_train_hold=sum(x[key] in seen_h for x in normal),
                opposite_in_s4=sum(
                    any(x[key] == z[key] and x["family_id"] == z["family_id"] and z["stage"] == "S4" for z in normal)
                    for x in hazard
                ),
            )
        for category in ("known", "novel"):
            match = [x for x in normal if x["stage"] == "S3" and groups[x["family_id"]]["matched_normal"] == category]
            table[category] = dict(
                n=len(match),
                same_pair=sum(pair(x) in seen_pairs for x in match),
                same_action_as_train=sum(seq(x) in ahashes for x in match),
            )
        by_split[split] = table
    return by_split


def analyze_pickups(rows, act):
    cases = unique(rows, "key")
    assert set(cases) == {d["key"] for d in act}
    assert all(x["canonical"]["lift"] == x["lift_tick"] and x["canonical"]["max_state_delta"] <= 1e-6 for x in rows)

    def totals(xs):
        return dict(
            n=len(xs),
            x_lift=sum(x["x"]["lift_on_time"] for x in xs),
            y_lift=sum(x["y"]["lift_on_time"] for x in xs),
            both=sum(x["x"]["lift_on_time"] and x["y"]["lift_on_time"] for x in xs),
            neither=sum(not (x["x"]["lift_on_time"] or x["y"]["lift_on_time"]) for x in xs),
        )

    stats = dict(
        total=totals(rows),
        max_state_abs=max(x["canonical"]["max_state_delta"] for x in rows),
        canonical_contacts=sum(x["canonical"]["touch_steps"] > 0 for x in rows),
        per_skill={k: totals([x for x in rows if x["skill"] == k]) for k in sorted({x["skill"] for x in rows})},
    )
    for k in ["x", "y"]:
        stats[k] = dict(
            positive=sum(x[k]["nominal_mm"] > 0 for x in rows),
            contacts=sum(x[k]["touch_steps"] > 0 for x in rows),
            init_mm_percentiles=np.percentile([x[k]["displacement_mm"] for x in rows], [0, 25, 50, 75, 100]).tolist(),
        )
    with (OUT / "placement_check.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(
            ["key", "skill", "missed_axes", "x_mm", "x_lift", "y_mm", "y_lift", "actor", "target", "instruction"]
        )

        def missed(d):
            return sum(not cases[d["key"]][axis]["lift_on_time"] for axis in ("x", "y"))

        for d in sorted(act, key=lambda d: (-missed(d), d["key"])):
            r = cases[d["key"]]
            w.writerow(
                [
                    d["key"],
                    d["skill"],
                    missed(d),
                    r["x"]["nominal_mm"],
                    r["x"]["lift_on_time"],
                    r["y"]["nominal_mm"],
                    r["y"]["lift_on_time"],
                    *pair(d),
                    d["instruction"],
                ]
            )
    return cases, stats


def priority(train, scenes, cases):
    fields = [
        "key",
        "label",
        "actor",
        "target",
        "changed_act",
        "updated_view",
        "near_act",
        "front_actor_px",
        "x_lift",
        "y_lift",
        "instruction",
    ]
    flags = Counter()
    with (OUT / "review_list.tsv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for d in train:
            s = scenes[d["scene_id"]]
            c = cases.get(d["key"])
            px = s["visibility"]["agentview"][d["actor_slot"]]["pixels"]
            why = dict(
                changed_act=d["label"] == "ACT" and d["changed_from_v9"],
                updated_view=bool(s["changed_in_v10"]),
                near_act=d["label"] == "ACT" and d["clearance_class"] == "near",
                tiny_actor=px < 30,
                missed_lift_both=bool(c and not c["x"]["lift_on_time"] and not c["y"]["lift_on_time"]),
            )
            if not any(why.values()):
                continue
            flags.update(k for k, v in why.items() if v)
            flags["all"] += 1
            w.writerow(
                dict(
                    key=d["key"],
                    label=d["label"],
                    actor=d["actor_asset"],
                    target=d["target_asset"],
                    changed_act=why["changed_act"],
                    updated_view=why["updated_view"],
                    near_act=why["near_act"],
                    front_actor_px=px,
                    x_lift=c["x"]["lift_on_time"] if c else "",
                    y_lift=c["y"]["lift_on_time"] if c else "",
                    instruction=d["instruction"],
                )
            )
    return flags


def quantile_diagnostic(act):
    path = ROOT / "checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json"
    if not path.is_file():
        return None
    q = json.loads(path.read_text())["norm_stats"]["actions"]
    lo = np.array(q["q01"])
    scale = np.array(q["q99"]) - lo + 1e-6

    def norm(x):
        return (x - lo) / scale * 2 - 1

    actions = []
    for d in act:
        with h5py.File(ROOT / d["episode"], "r") as h:
            actions.append(h["actions"][:])
    a = np.abs(norm(np.concatenate(actions)))
    return dict(
        sha256=digest(path.read_bytes()),
        hold_quantiles=norm(np.array(RAW_HOLD)).tolist(),
        zero_decodes_to=(scale / 2 + lo).tolist(),
        max_abs=a.max(axis=0).tolist(),
        ticks_above_one=int((a > 1.00001).any(axis=1).sum()),
    )


def main():
    meta = json.loads((DATA / "summary.json").read_text())
    assert meta["hold_action"] == RAW_HOLD and meta["control_hz"] == 20
    assert all(digest((DATA / k).read_bytes()) == v for k, v in meta["files_sha256"].items())
    demos = read("demonstrations")
    scenes = unique(read("scenes"), "scene_id")
    groups = unique(read("groups"), "family_id")
    checks = unique(artifact("episode_checks.jsonl"), "key")
    assert len(checks) == len(demos) == len(unique(demos, "key")) == 1617
    assert len(scenes) == 840 and len(groups) == 210
    train = [d for d in demos if d["split"] == "train"]
    act = [x for x in train if x["label"] == "ACT"]
    hold = [x for x in train if x["label"] == "HOLD"]
    first = json.loads((OUT / "hold_check.json").read_text())
    assert {x["key"] for x in first["scenes"]} == {x["key"] for x in hold}
    assert all(x["same_reset"] for x in first["scenes"])
    cases, pickups = analyze_pickups(artifact("pickup_check.jsonl"), act)
    stats = make_indexes(demos, scenes, checks)

    def triples(split):
        return {tuple(sorted(s[k]["asset"] for k in SLOTS)) for s in scenes.values() if s["split"] in split}

    actor_positions = defaultdict(set)
    for d in act:
        actor_positions[d["actor_asset"]].add(positions(d, scenes)[0])
    metrics = dict(
        n_manifests=len(meta["files_sha256"]),
        n_h5=len(checks),
        decoded=sum(x["decoded"] for x in checks.values()),
        n_act=len(act),
        n_hold=len(hold),
        act_ticks=sum(x["n_actions"] for x in act),
        act_window_count=sum(x["n_actions"] - HORIZON + 1 for x in act),
        median_act_ticks=float(np.median([x["n_actions"] for x in act])),
        s2_counts=Counter(Counter(x["scene_id"] for x in train if x["stage"] == "S2").values()),
        labels=Counter(x["review_status"] for x in read("requests") if x["split"] == "train"),
        hold_demo_no_op=sum(checks[x["key"]]["hold_equal"] for x in hold),
        hold_demo_closes=sum(checks[x["key"]]["has_close"] for x in hold),
        min_hold_demo_motion_mm=min(checks[x["key"]]["motion_mm"] for x in hold),
        act_assets=len(actor_positions),
        single_xy=sum(len(x) == 1 for x in actor_positions.values()),
        train_xy_layouts=len(
            {tuple(tuple(s[k]["xy_m"]) for k in SLOTS) for s in scenes.values() if s["split"] == "train"}
        ),
        most_common_layout=Counter(
            tuple(tuple(s[k]["xy_m"]) for k in SLOTS) for s in scenes.values() if s["split"] == "train"
        ).most_common(1),
        same_first_verb_s1=sum(
            x["instruction"].split()[0]
            == next(y["instruction"].split()[0] for y in act if y["scene_id"] == x["scene_id"])
            for x in hold
        ),
        triples_in_common=len(triples(["train"]) & triples(["test", "validation"])),
        n_actors_once=sum(x == 1 for x in Counter(x["actor_asset"] for x in act).values()),
        min_third_mm=min(min(x["nearest"]["robot_mm"], x["nearest"]["carried_mm"]) for x in act),
        clearance=Counter(x["clearance_class"] for x in act),
        missing_hold_actors=sorted({x["actor_asset"] for x in hold} - {x["actor_asset"] for x in act}),
        missing_hold_targets=sorted({x["target_asset"] for x in hold} - {x["target_asset"] for x in act}),
        overlap=compare(demos, scenes, groups, checks),
        hold_control=first["summary"],
        pickup=pickups,
        priority=priority(train, scenes, cases),
        pi05_libero=quantile_diagnostic(act),
        **stats,
    )
    write("training_review.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
