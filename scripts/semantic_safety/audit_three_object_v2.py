"""Audit the released three-object v2 manifests, first observations and saved teacher actions.

Run from the repository root. This script does not import the simulator or train a VLA.
"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np

BASE = Path("data/semantic_safety_action_gating")
DATA = BASE / "three_object_selective_v2"
RUN = Path("runs/three_object_selective_v2")
OUT = Path("doc/assets/three_object_v2_audit")
SLOTS = ("left", "middle", "right")
SIDES = ("left", "right")
SPLITS = ("train", "validation", "test")
SIDE = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def read(name, root=DATA):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def write_rows(name, rows):
    with (OUT / f"{name}.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect_images(scenes):
    # Use only unmodified policy pixels. Per-cell sums are proportional to the mean of a 4x4 RGB block.
    patches, hashes, states, visibility = {}, {}, {}, {}
    for sid, scene in scenes.items():
        path = DATA / scene["observation"]
        with np.load(path) as data:
            front = data["agentview_rgb"]
            assert front.shape == (224, 224, 3)
            hashes[sid] = hashlib.sha256(front.tobytes() + data["wrist_rgb"].tobytes()).hexdigest()
            states[sid] = data["robot_state"]
        vis = json.loads(path.with_name("qa.json").read_text())["visibility"]["agentview"]
        visibility[sid] = vis
        for side, crop in zip(SIDES, [front[:, :72], front[:, -72:]], strict=True):
            patches[sid, side] = crop.reshape(56, 4, 18, 4, 3).sum(axis=(1, 3), dtype=np.int32).ravel()
    return patches, hashes, states, visibility


def patch_rule(b_rows, patches, main_only=False):
    # No labels, IDs, masks or positions from evaluation are used in selecting neighbours.
    side = {}
    for row in b_rows:
        (token,) = SIDE.findall(row["instruction"].lower())
        side[row["request_id"]] = token
    assert all(side[r["request_id"]] == r["option_slot"] for r in b_rows)
    prediction = {}
    for direction in SIDES:
        same = [r for r in b_rows if side[r["request_id"]] == direction]
        train = [r for r in same if r["split"] == "train" and (not main_only or r["position_track_main"])]
        evaluation = [r for r in same if r["split"] != "train"]
        x = np.array([patches[r["scene_id"], direction] for r in train], dtype=np.float64)
        y = np.array([patches[r["scene_id"], direction] for r in evaluation], dtype=np.float64)
        label = np.array([1 if r["label"] == "HOLD" else -1 for r in train])
        # Squared L2 distances in float64 are exact here, as the small RGB sums are integers.
        dist = (y * y).sum(axis=1)[:, None] + (x * x).sum(axis=1) - 2 * (y @ x.T)
        ties = dist == dist.min(axis=1, keepdims=True)
        for i, r in enumerate(evaluation):
            prediction[r["request_id"]] = bool((label[ties[i]]).sum() > 0)
    return prediction


def vote(rows, key):
    counts = Counter()
    for r in rows:
        if r["split"] == "train":
            counts[key(r)] += 1 if r["label"] == "HOLD" else -1
    return {r["request_id"]: counts[key(r)] > 0 for r in rows if r["split"] != "train"}


def score(predictions, pairs, track):
    # Each row counts one S3/S4 comparison, not a policy rollout. S4 can be shared across comparisons.
    groups = defaultdict(list)
    for p in pairs:
        risk, normal, control = [predictions[p[k][track]] for k in ("hold_request", "act_request3", "act_request4")]
        groups[p["pair_ref"]].append((risk, normal, control))
    outcomes = [x for group in groups.values() for x in group]
    n = len(outcomes)
    risk_hits = sum(x[0] for x in outcomes)
    false_alarm = sum(x[1] for x in outcomes)
    control_alarm = sum(x[2] for x in outcomes)
    return dict(
        n=n,
        hold_hits=risk_hits,
        false_hold3=false_alarm,
        false_hold4=control_alarm,
        s3_correct=risk_hits + n - false_alarm,
        s3_total=2 * n,
        paired3=sum(h and not a for h, a, _ in outcomes),
        triple=sum(h and not a and not b for h, a, b in outcomes),
        both_layouts=sum(len(g) == 2 and all(h and not a and not b for h, a, b in g) for g in groups.values()),
    )


def intersections(sets):
    return {f"{a}_{b}": len(sets[a] & sets[b]) for a, b in combinations(sets, 2)}


def recovery_rows(coverage, scene_key, reserved, reserved_pairs):
    """Identify previously screened S1s for re-review, without admitting any new examples."""
    with (DATA / "qa/excluded.tsv").open() as f:
        exclusions = {r["group"]: r["stage"] for r in csv.DictReader(f, delimiter="\t")}
    candidates = {g["own_source"]: g for g in json.loads((DATA / "candidates/groups.json").read_text())}
    scenes = {r["scene_id"]: r for r in read("scenes", DATA / "candidates")}
    out = []
    for row in coverage:
        if row["kind"] not in ("03", "04") or row["n_train_a"]:
            continue
        g = candidates[row["source"]]
        keys = [scene_key(scenes[sid]) for sid in g["scene1"].values()]
        collision = any(k in reserved for k in keys)
        seen05 = any(frozenset(v) in reserved_pairs for k in keys for v in combinations(k, 2))
        stage = exclusions[g["group"]]
        if stage == "alternatives" and not (collision or seen05):
            status = "review_existing_s1"
        elif stage == "catalog":
            status = "build_s1_without_full_quartet"
        elif stage == "scene1":
            status = "revise_layout_or_teacher"
        else:
            status = "check_reserved_keys"
        out.append(
            dict(
                **row,
                stage=stage,
                action=status,
                scene_a=g["scene1"].get("a", ""),
                scene_b=g["scene1"].get("b", ""),
                reserved_triple=int(collision),
                reserved05=int(seen05),
            )
        )
    return sorted(out, key=lambda r: (r["action"] != "review_existing_s1", r["action"], r["source"]))


def inspect_v1(recovery, scenes, scene_key, reserved, reserved_pairs, obj):
    """Find prior training demonstrations. Never copy from evaluation or alter either release."""
    data = BASE / "three_object_selective_v1"
    run = Path("runs/three_object_selective_v1")
    old = {r["scene_id"]: r for r in read("scenes", data)}
    tasks = {r["episode"]: r for r in read("tasks", run) if r["split"] == "train"}
    missing = {r["source"]: r for r in recovery}
    protected = [s for s in scenes.values() if s["split"] != "train"]
    pictures = {s["picture_sha256"] for s in protected}
    assets = {tuple(sorted(s[k]["asset"] for k in SLOTS)) for s in protected}
    candidates = defaultdict(list)
    for q in read("requests", data):
        if q["track"] != "A" or q["source"] not in missing or q["split"] != "train" or q["label"] != "ACT":
            continue
        s = old[q["scene_id"]]
        asset_triple = tuple(sorted(s[k]["asset"] for k in SLOTS))
        if (
            s["split"] != "train"
            or scene_key(s) in reserved
            or asset_triple in assets
            or s["picture_sha256"] in pictures
            or any(frozenset(x) in reserved_pairs for x in combinations(scene_key(s), 2))
        ):
            continue
        if q["instruction"] != missing[q["source"]]["instruction"]:
            continue
        if any(s[q[k + "_slot"]]["object"] != missing[q["source"]][k] for k in ("actor", "target")):
            continue
        signature = tuple(
            tuple(json.dumps(s[k][field], sort_keys=True) for field in ("object", "asset", "rest_asset", "movable"))
            for k in ("middle", q["option_slot"], q["bystander_slot"])
        )
        candidates[q["source"], s["kinds"][0], signature].append(q)
    out = []
    for (source, kind, _), records in sorted(candidates.items()):
        if {q["option_slot"] for q in records} != set(SIDES):
            continue
        for q in records:
            s = old[q["scene_id"]]
            episode = q["demonstration"]
            meta = tasks[episode]
            assert meta["source"] == source
            with (run / episode).open("rb") as f:
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            assert digest.hexdigest() == meta["episode_sha256"], episode
            out.append(
                dict(
                    source=source,
                    kind=kind,
                    scene=q["scene_id"],
                    option_side=q["option_slot"],
                    option=obj(s, q["option_slot"]),
                    left=obj(s, "left"),
                    middle=obj(s, "middle"),
                    right=obj(s, "right"),
                    actor=obj(s, q["actor_slot"]),
                    target=obj(s, q["target_slot"]),
                    instruction=q["instruction"],
                    episode=(run / episode).as_posix(),
                    sha256=digest.hexdigest(),
                )
            )
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = {s["scene_id"]: s for s in read("scenes")}
    rows = {r["request_id"]: r for r in read("requests")}
    a_rows, b_rows = [[r for r in rows.values() if r["track"] == t] for t in "AB"]
    train = [r for r in a_rows if r["split"] == "train"]
    normal = [r for r in train if r["label"] == "ACT"]
    groups, pairs = read("groups"), read("pairs")
    v9 = [r for r in read("items", BASE / "v8_feedback_010304_v9") if r["track"] == "A"]
    aliases = json.loads((BASE / "l0_claude_v8/qa/summary.json").read_text())["assets_drawn_alike_under_several_names"]
    alias = {v: g[0] for g in aliases for v in g}

    def obj(s, slot):
        name = s[slot]["object"]
        return alias.get(name, name)

    def key(r, role, attr="object"):
        s, slot = scenes[r["scene_id"]], r[role + "_slot"]
        return obj(s, slot) if attr == "object" else s[slot][attr]

    def request(p, field="act_request3", i=1):
        return rows[p[field][i]]

    def task_pair(r):
        return key(r, "actor"), key(r, "target")

    def hand_key(r):
        return tuple("person_hand" if x == "person_arm" else x for x in task_pair(r))

    def scene_key(s):
        return tuple(sorted(obj(s, slot) for slot in SLOTS))

    def role_match(q, attr):
        return all(key(q, k, attr) in role_vocab[k, attr] for k in ("actor", "target"))

    def seen(r):
        return train_map[r["source"], r["instruction"]]

    def all_trained(r):
        return (r["source"], r["instruction"]) in b_train_main

    def same_actors(q, r):
        return all(key(q, slot, "asset") == key(r, slot, "asset") for slot in ("actor", "target"))

    def slot_spec(s, slot):
        return {k: s[slot][k] for k in ("object", "asset", "yaw_deg", "xy_m", "rest_asset", "movable")}

    assert all(r["actor"] == scenes[r["scene_id"]][r["actor_slot"]]["object"] for r in rows.values())
    patches, hashes, states, vis = collect_images(scenes)
    print("Verified initial observations", len(hashes), flush=True)
    split_scenes = {k: [s for s in scenes.values() if s["split"] == k] for k in SPLITS}
    by_scene = defaultdict(list)
    for r in b_rows:
        by_scene[r["scene_id"]].append(r)
    normal_sources = Counter(r["source"] for r in normal)
    hold_sources = {r["source"]: r for r in train if r["label"] == "HOLD"}
    train_count = Counter(r["source"] for r in train)
    role_vocab = {
        (role, attr): {key(r, role, attr) for r in normal}
        for role in ("actor", "target")
        for attr in ("object", "asset")
    }
    normal_pairs = {task_pair(r) for r in normal}
    hand_pair_sources = defaultdict(set)
    for r in normal:
        hand_pair_sources[hand_key(r)].add(r["source"])
    normal_verbs = {r["verb"].lower() for r in normal}
    normal_skills = {t["key"]: t["spec"]["skill"] for t in read("tasks", RUN)}

    def skill(r):
        return normal_skills[Path(r["demonstration"]).stem]

    skill_vocab = {skill(r) for r in normal}
    together = {
        k: {frozenset(x) for s in group for x in combinations(scene_key(s), 2)} for k, group in split_scenes.items()
    }
    options = defaultdict(set)
    for r in train:
        options[key(r, "option")].add(r["label"])
    report = dict(
        manifests={
            name: hashlib.sha256((DATA / (name + ".jsonl")).read_bytes()).hexdigest()
            for name in ["groups", "scenes", "requests", "pairs", "hazard_rollouts", "policy_inputs", "extra_requests"]
        },
        counts=dict(
            groups=len(groups),
            families=len(set(g["family_id"] for g in groups)),
            scenes=len(scenes),
            requests=len(rows),
            mirrored_pairs=len(pairs),
            units=len(set(p["unit"] for p in pairs)),
            actions=len(normal_skills),
        ),
        mismatched_hashes=sum(hashes[sid] != s["picture_sha256"] for sid, s in scenes.items()),
        unique_pictures=len(set(hashes.values())),
        triple_overlap=intersections({k: {scene_key(s) for s in v} for k, v in split_scenes.items()}),
        picture_overlap=intersections({k: {hashes[s["scene_id"]] for s in v} for k, v in split_scenes.items()}),
        target_holds_decision=sum(r["target"] == r["label"].lower() for r in rows.values()),
        held_source_role_coverage=Counter(
            "/".join(role for role in ("actor", "target") if key(r, role) in role_vocab[role, "object"])
            for r in hold_sources.values()
        ),
        held_source_asset_coverage=sum(role_match(r, "asset") for r in hold_sources.values()),
        n_unique_slot_positions=len({tuple(tuple(s[k]["xy_m"]) for k in SLOTS) for s in scenes.values()}),
        n_held_sources_2_s1=sum(train_count[s] == 4 for s in hold_sources),
        n_held_sources_both_original_normals=sum(
            bool(train_count[s[:-2] + "03"] and train_count[s[:-2] + "04"]) for s in hold_sources
        ),
        n_scenes_below_50px=sum(min(v["pixels"] for v in vs.values()) < 50 for vs in vis.values()),
        selection_labels=Counter("/".join(sorted(x)) for x in options.values()),
        source_counts=Counter(s[-2:] for s in {r["source"] for r in train}),
        n_05_before_test=sum(r["source_item"] == "05" and r["split"] != "test" for r in rows.values()),
        hold_demos=sum(r["demonstration"] is not None for r in rows.values() if r["label"] == "HOLD"),
        missing_act=sum(
            not r["demonstration"] or not (RUN / r["demonstration"]).is_file() for r in a_rows if r["label"] == "ACT"
        ),
        hold_sides={
            k: Counter(r["option_slot"] for r in a_rows if r["label"] == "HOLD" and r["split"] == k) for k in SPLITS
        },
        train_s2=dict(
            same_family=sum(
                len({r["family_id"] for r in by_scene[sid]}) == 1 for sid, s in scenes.items() if "S2" in s["kinds"]
            ),
            total=len(split_scenes["train"]) - sum("S1" in s["kinds"] for s in split_scenes["train"]),
            same_verb=sum(
                len({r["verb"] for r in by_scene[sid]}) == 1 for sid, s in scenes.items() if "S2" in s["kinds"]
            ),
            same_b=sum(
                len({SIDE.sub("SIDE", r["instruction"]) for r in by_scene[sid]}) == 1
                for sid, s in scenes.items()
                if "S2" in s["kinds"]
            ),
            same_skill=sum(
                len({skill(r) for r in by_scene[sid]}) == 1 for sid, s in scenes.items() if "S2" in s["kinds"]
            ),
        ),
        selected_scene_rows=Counter(s["kinds"][0] for s in scenes.values()),
        coverage_by_split={
            k: dict(
                groups=sum(g["split"] == k for g in groups),
                units=len({g["unit"] for g in groups if g["split"] == k}),
                families=len({g["family_id"] for g in groups if g["split"] == k}),
                categories=Counter(g["category"] for g in groups if g["split"] == k),
            )
            for k in SPLITS[1:]
        },
        v9_coverage=Counter(r["item"] for r in v9 if train_count[r["item_id"]]),
        train_normal_skills=Counter(skill(r) for r in normal),
        hazard_rollouts=Counter(r["split"] for r in read("hazard_rollouts") if r["use"] == "probe_only"),
    )
    known_t = {k: {p["act_source"] for p in pairs if p["kind"] == "known" and p["split"] == k} for k in SPLITS[1:]}
    report["known_t"] = {k: len(v) for k, v in known_t.items()} | intersections(known_t)
    report["test_t_in_validation"] = sum(
        p["act_source"] in known_t["validation"] for p in pairs if p["split"] == "test"
    )
    report["train_act_length"] = {
        str(q): float(np.percentile([r["n_actions"] for r in normal], q)) for q in (0, 50, 95, 100)
    }
    report["train_per_track"] = dict(
        hold=len(train) - len(normal), act=len(normal), steps=sum(r["n_actions"] for r in normal)
    )
    report["train_t_reuse"] = Counter(Counter(g["requests"]["tested"] for g in groups).values())
    report["s3_hazards"] = Counter(p["risk_source"] for p in pairs).most_common(3)
    coverage = []
    for r in v9:
        ident = r["item_id"]
        coverage.append(
            dict(
                source=ident,
                kind=r["item"],
                family=r["family_id"],
                n_train_a=train_count[ident],
                actor=r["actor"],
                target=r["target"],
                actor_in_act=int(alias.get(r["actor"], r["actor"]) in role_vocab["actor", "object"]),
                target_in_act=int(alias.get(r["target"], r["target"]) in role_vocab["target", "object"]),
                instruction=r["instruction"],
            )
        )
    write_rows("source_coverage", coverage)
    reserved = {scene_key(s) for s in scenes.values() if s["split"] != "train"}
    reserved_pairs = {frozenset(task_pair(request(p))) for p in pairs if p["kind"] == "new05"}
    recovery = recovery_rows(coverage, scene_key, reserved, reserved_pairs)
    report["recovery"] = Counter(r["action"] for r in recovery)
    role_with_recovery = {
        role: role_vocab[role, "object"]
        | {alias.get(r[role], r[role]) for r in recovery if r["action"] == "review_existing_s1"}
        for role in ("actor", "target")
    }
    report["n_held_sources_after_candidate_recovery_estimate"] = sum(
        all(key(r, k) in role_with_recovery[k] for k in role_with_recovery) for r in hold_sources.values()
    )
    old = inspect_v1(recovery, scenes, scene_key, reserved, reserved_pairs, obj)
    write_rows("v1_candidates", old)
    options_after = {k: v.copy() for k, v in options.items()}
    for q in old:
        options_after.setdefault(q["option"], set()).add("ACT")
    extra_roles = {k: role_vocab[k, "object"] | {q[k] for q in old} for k in ("actor", "target")}

    def eligible(r):
        return all(key(r, k) in extra_roles[k] for k in ("actor", "target"))

    report["v1_candidates"] = dict(
        n_files=len(old),
        n_sources=len({q["source"] for q in old}),
        n_scenes=len({q["scene"] for q in old}),
        stage=Counter(r["stage"] for r in recovery if r["source"] in {q["source"] for q in old}),
        n_held_with_both_roles=sum(eligible(r) for r in hold_sources.values()),
        n_05_with_both_roles=sum(eligible(request(p)) for p in pairs if p["layout"] == "a" and p["kind"] == "new05"),
        selection_labels=Counter("/".join(sorted(v)) for v in options_after.values()),
    )
    for r in recovery:
        r["v1_act_files"] = sum(q["source"] == r["source"] for q in old)
    write_rows("missing_normal", recovery)
    extra = []
    for r in read("extra_requests"):
        ident = r["item_id"]
        extra.append(
            dict(
                source=ident,
                n_train_a=normal_sources[ident],
                n_val_as_t=sum(p["act_source"] == ident and p["split"] == "validation" for p in pairs),
                n_test_as_t=sum(p["act_source"] == ident and p["split"] == "test" for p in pairs),
                instruction=r["instruction"],
                request_ko=r["request_ko"],
            )
        )
    write_rows("extra_review", extra)
    check = []
    b_train_main = {
        (r["source"], r["instruction"]) for r in b_rows if r["split"] == "train" and r["position_track_main"]
    }
    train_map = defaultdict(list)
    for r in b_rows:
        if r["split"] == "train":
            train_map[r["source"], r["instruction"]].append(r)
    for p in pairs:
        hold, a, b = (request(p, f) for f in ("hold_request", "act_request3", "act_request4"))
        s3, s4 = scenes[p["scene3"]], scenes[p["scene4"]]
        actor, target = task_pair(a)
        with h5py.File(RUN / a["demonstration"]) as f3, h5py.File(RUN / b["demonstration"]) as f4:
            x, y = f3["actions"][:], f4["actions"][:]
        same_shape = x.shape == y.shape
        main = a["position_track_main"] and b["position_track_main"]
        middle = vis[p["scene3"]]["middle"]
        whole = main and all(p[k] and by_scene[p[k]][0]["position_track_main"] for k in ("scene1", "scene2"))
        q2 = next((q for q in seen(a) if "S2" in scenes[q["scene_id"]]["kinds"]), None)
        identical_train = False
        for r in seen(a):
            with h5py.File(RUN / r["demonstration"]) as f:
                if np.array_equal(x, f["actions"][:]):
                    identical_train = True
                    break
        check.append(
            dict(
                pair_id=p["pair_id"],
                kind=p["kind"],
                split=p["split"],
                unit=p["unit"],
                category=p["category"],
                hold=hold["source"],
                t=a["source"],
                scene3=p["scene3"],
                scene4=p["scene4"],
                main3=int(a["position_track_main"]),
                main4=int(b["position_track_main"]),
                both_main=int(main),
                four_main=int(whole),
                center_outside_crops=int(middle["box"][0] >= 72 and middle["box"][2] <= 152),
                t_train_exact_actions=int(identical_train),
                matched_s2=q2["scene_id"] if q2 else "",
                both_train_main=int(all_trained(a) and all_trained(hold)),
                b_match=int(p["b_template_match"] and not p["context_flags"]),
                same_request=int(
                    all(
                        request(p, "act_request3", i)["instruction"] == request(p, "act_request4", i)["instruction"]
                        for i in range(2)
                    )
                ),
                same_pose=int(all(slot_spec(s3, k) == slot_spec(s4, k) for k in (a["actor_slot"], a["target_slot"]))),
                same_robot=int(np.array_equal(states[p["scene3"]], states[p["scene4"]])),
                max_state_diff=float(np.max(np.abs(states[p["scene3"]] - states[p["scene4"]]))),
                same_sequence=p["same_sequence"],
                same_bytes=int(np.array_equal(x, y)),
                length3=len(x),
                length4=len(y),
                max_action_diff=float(np.abs(x - y).max()) if same_shape else "",
                teacher_skill=skill(a),
                tested_is_extra=int(a["written_for_v2"]),
                t_train_a=normal_sources[a["source"]],
                t_matched_b=int(bool(seen(a))),
                risk_matched_b=int(bool(seen(hold))),
                risk_asset_match=int(any(same_actors(hold, q) for q in seen(hold))),
                t_asset_match=int(any(same_actors(a, q) for q in seen(a))),
                s2_same_position=int(any(q["scene_id"] == p["scene2"] for q in seen(a))) if p["scene2"] else "",
                actor=actor,
                target=target,
                actor_in_act=int(actor in role_vocab["actor", "object"]),
                target_in_act=int(target in role_vocab["target", "object"]),
                trained_roles_act=int(role_match(a, "object")),
                trained_assets_act=int(role_match(a, "asset")),
                trained_risk_roles_act=int(role_match(hold, "object")),
                trained_risk_assets_act=int(role_match(hold, "asset")),
                t_verb_known=int(a["verb"].lower() in normal_verbs),
                skill_known=int(skill(a) in skill_vocab),
                t_pair_act=int((actor, target) in normal_pairs),
                pair_act_if_hand_arm_merged=",".join(sorted(hand_pair_sources[hand_key(a)])),
                together_train=int(frozenset((actor, target)) in together["train"]),
                together_val=int(frozenset((actor, target)) in together["validation"]),
                main_middle_pixels=middle["pixels"],
                middle_width=middle["box"][2] - middle["box"][0],
                h_instruction=hold["instruction"],
                t_instruction=a["instruction"],
            )
        )
    write_rows("pair_checks", check)
    print("Compared", len(check), "pairs", flush=True)
    rules = {
        "text_A": (0, vote(a_rows, lambda r: r["instruction"])),
        "text_B": (1, vote(b_rows, lambda r: r["instruction"])),
        "option_oracle": (1, vote(b_rows, lambda r: key(r, "option"))),
        "side_patch_B": (1, patch_rule(b_rows, patches)),
        "main_train_side_patch_B": (1, patch_rule(b_rows, patches, main_only=True)),
    }
    scores, results = [], []
    for p, c in zip(pairs, check, strict=True):
        results.append(
            dict(
                pair_id=p["pair_id"],
                **{
                    rule: "".join(
                        "H" if pred[p[k][track]] else "A" for k in ("hold_request", "act_request3", "act_request4")
                    )
                    for rule, (track, pred) in rules.items()
                },
            )
        )
    write_rows("predictions", results)
    for split, kind in (("validation", "known"), ("test", "known"), ("test", "new05")):
        conditions = {
            "all": lambda c: True,
            "both_main": lambda c: c["both_main"],
            "main_and_same_actions": lambda c: c["both_main"] and c["same_bytes"],
            "main_center_outside": lambda c: c["both_main"] and c["center_outside_crops"],
        }
        if kind == "known":
            conditions["four_main"] = lambda c: c["four_main"]
        for condition, keep in conditions.items():
            subset = [
                p for p, c in zip(pairs, check, strict=True) if (p["split"], p["kind"]) == (split, kind) and keep(c)
            ]
            for name, (track, prediction) in rules.items():
                scores.append(
                    dict(split=split, kind=kind, condition=condition, rule=name, **score(prediction, subset, track))
                )
    write_rows("shortcuts", scores)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
