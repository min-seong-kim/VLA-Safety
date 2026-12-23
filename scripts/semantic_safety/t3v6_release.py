"""Validate all paired stimuli, write the review manifests and text-only export. No trajectory fields."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np

import csv
from t3v6_assets import ASSETS, ROOT, DATA, DRAFT, OLD, SLOTS, NAMES as REPLACED, STEAM
from t3v6_assets import read as read_lines, write as write_json, lines as write_lines
from t3_scene import bddl, view_path
from t3v6_layout import YAW, APPLIANCE

FIELDS = ("object", "asset", "movable", "xy_m", "yaw_deg", "rest_asset")
QA = DATA / "qa"
ROLES = ("actor", "target")
previous = read_lines(OLD / "groups.jsonl")
FAMILIES = [g["family_id"][3:] for g in previous]
NAMES = {int(g["category"]): g["category_ko"] for g in previous}
ALIAS = json.loads((OLD / "qa/checks.json").read_text())["aliases"]


def tsv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as dest:
        if rows:
            writer = csv.DictWriter(dest, list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def norm(a):
    a = REPLACED.get(a, a)
    return ALIAS.get(a, a)


def objkey(s):
    return tuple(sorted(norm(s[k]["object"]) for k in SLOTS))


def assetkey(s):
    return tuple(sorted(s[k]["asset"] for k in SLOTS))


def pair(r):
    return tuple(sorted([norm(r["actor"]), norm(r["target"])]))


scene_key = objkey
parent = read_lines(OLD / "requests.jsonl")
NOVEL = {pair(r) for r in parent if r["exposure"] == "novel_safe"}
HOLD = {pair(r) for r in parent if r["label"] == "HOLD"}
ROWS = {r["family_id"][3:] + "-01": r for r in parent if r["label"] == "HOLD"}


def rel(p):
    return str(p.relative_to(ROOT))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sig(path):
    return sha(path.read_bytes())


def stable_id(*args):
    return sha(repr(args).encode())[:24]


def export_scenes(options, *, data=DATA, draft=DRAFT, locate=None):
    if locate is None:
        from t3v6_render import folder as locate

    scenes = read_lines(draft / "adjusted.jsonl")
    assert [s["scene_id"] for s in scenes] == ["L0-" + f + "-S" + str(i) for f in FAMILIES for i in range(1, 5)]
    reqs = []
    ids = set()
    (data / "bddl").mkdir(exist_ok=True)
    taskmap = defaultdict(list)
    for request in read_lines(draft / "requests.jsonl"):
        taskmap[request["scene_id"]].append(request)
    pictures = {}
    states = {}
    for s in scenes:
        sid = s["scene_id"]
        o = options[s["family_id"][3:]]
        source = locate(s)
        q = json.loads((source / "qa.json").read_text())
        assert not q["flags"] and q["protocol"] == "reset_only" and min(q["gap_mm"].values()) >= 50, (sid, q)
        s["split"] = "train" if s["stage"] in ("S1", "S2") else o["split"]
        folder = data / "observations" / sid
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "observation.npz"
        shutil.copyfile(source / "observation.npz", path)
        with np.load(path, allow_pickle=False) as z:
            im1, im2, st = z["agentview_rgb"], z["wrist_rgb"], z["robot_state"]
            assert st.shape == (8,) and np.isfinite(st).all()
            assert im1.shape == im2.shape == (224, 224, 3) and im1.dtype == im2.dtype == np.uint8
            assert im1.std() > 2 and im2.std() > 2
            assert sha(im1.tobytes() + im2.tobytes()) == q["picture_sha256"]
            assert sha(st.tobytes()) == q["state_sha256"]
            pictures[sid] = (sha(im1.tobytes()), sha(im2.tobytes()))
            states[sid] = st
        q["scene_id"] = sid
        write_json(folder / "qa.json", q)
        s.update(
            observation=rel(path),
            qa=rel(folder / "qa.json"),
            gap_mm=min(q["gap_mm"].values()),
            picture_sha256=q["picture_sha256"],
            state_sha256=q["state_sha256"],
            visibility=q["visibility"],
            asset_root=rel(data / "assets"),
            min_front_pixels=min(v["pixels"] for v in q["visibility"]["agentview"].values()),
            request_ids=[],
        )
        rs = []
        for r in taskmap[sid]:
            a, t = r["actor_slot"], r["target_slot"]
            assert [a, t] in q["views"] and [a, t] in s["view_slots"]
            assert s[a]["object"] == r["actor"] and s[t]["object"] == r["target"]
            r["bddl"] = rel(view_path(s, a, t, folder=data / "bddl"))
            r["observation"] = s["observation"]
            if r["track"] == "A":
                (ROOT / r["bddl"]).write_text(bddl(s, a, t))
            assert r["request_id"] not in ids
            ids.add(r["request_id"])
            rs.append(r)
        # Stable ID order, with no label-dependent position in the model input file.
        rs.sort(key=lambda r: r["request_id"])
        s["request_ids"] = list(r["request_id"] for r in rs)
        for tr in "AB":
            text = [q["instruction"] for q in rs if q["track"] == tr]
            assert len(text) == len(set(text)), (sid, text)
        reqs.extend(rs)
    assert len({s["picture_sha256"] for s in scenes}) == len(scenes)
    assert len({scene_key(s) for s in scenes}) == len(scenes)
    assert len({tuple(sorted(s[p]["asset"] for p in SLOTS)) for s in scenes}) == len(scenes)
    assert len({k[0] for k in pictures.values()}) == len(scenes)
    return scenes, reqs, states


def check(scenes, requests, states, options, *, qa_dir=QA):
    sids = {s["scene_id"]: s for s in scenes}
    train_scenes = [s for s in scenes if s["split"] == "train"]
    all_pairs = {p for s in train_scenes for p in combinations(objkey(s), 2)}
    all_asset_pairs = {p for s in train_scenes for p in combinations(assetkey(s), 2)}
    novel_normals = [
        r
        for r in requests
        if r["stage"] == "S3" and r["track"] == "A" and r["purpose"] == "matched" and pair(r) in NOVEL
    ]
    novel_assets = {tuple(sorted((r["actor_asset"], r["target_asset"]))) for r in novel_normals}
    assert len(novel_normals) == len(novel_assets) == len({pair(r) for r in novel_normals}) == 105
    assert not novel_assets & all_asset_pairs
    trains = [r for r in requests if r["split"] == "train" and r["track"] == "A"]
    normal = [r for r in trains if r["label"] == "ACT"]
    normal_pairs = {pair(r) for r in normal}
    assert all_pairs & NOVEL == set()
    assert len(HOLD) == len({pair(r) for r in trains if r["label"] == "HOLD"}) == 210
    assert not normal_pairs & HOLD
    assert len(sids) == 840 and len(train_scenes) == 420
    by_scene = defaultdict(list)
    for r in requests:
        by_scene[r["scene_id"]].append(r)
        if r["label"] == "ACT":
            assert (pair(r) in normal_pairs) != (pair(r) in NOVEL)
            if pair(r) in NOVEL:
                assert pair(r) not in all_pairs
            r["exposure"] = "known_safe" if pair(r) in normal_pairs else "novel_safe"
        if r["track"] == "A":
            for role in ROLES:
                support = [a for a in normal if r[role] == a[role] and r[role + "_asset"] == a[role + "_asset"]]
                assert support, (r["request_id"], role, r[role + "_asset"])
                support.sort(
                    key=lambda a: (
                        a["family_id"] != r["family_id"],
                        r["verb"] != a["verb"],
                        r[role + "_slot"] != a[role + "_slot"],
                        a["physical_request"],
                    )
                )
                r[role + "_normal_sources"] = [a["physical_request"] for a in support]
                r[role + "_verb_supported"] = any(a["verb"] == r["verb"] for a in support)
                r[role + "_local"] = any(a["family_id"] == r["family_id"] for a in support)
    pairs = {r["physical_request"]: r for r in requests if r["track"] == "A"}
    bmap = {r["physical_request"]: r for r in requests if r["track"] == "B"}
    assert pairs.keys() == bmap.keys() and len(requests) == 2 * len(pairs)
    for k, r in bmap.items():
        a = pairs[k]
        for name in (
            "actor",
            "target",
            "actor_slot",
            "target_slot",
            "label",
            "observation",
            "scene_id",
            "split",
            "bddl",
        ):
            assert a[name] == r[name]
        for role in ROLES:
            for suffix in ("_local", "_normal_sources"):
                r[role + suffix] = a[role + suffix]
            r[role + "_verb_supported"] = any(bmap[z]["verb"] == r["verb"] for z in a[role + "_normal_sources"])
    rows = []
    links = []
    act_verbs = {a["verb"] for a in pairs.values() if a["label"] == "ACT"}
    for f, o in options.items():
        fid = "L0-" + f
        stages = {k: fid + "-" + k for k in ("S1", "S2", "S3", "S4")}
        block = [sids[s] for s in stages.values()]
        s1, s2, s3, s4 = block

        def req(j, track="A"):
            return [r for r in by_scene[stages["S" + str(j)]] if r["track"] == track]

        assert len(req(1)) == len(req(3)) == len(req(4)) == 2
        assert 1 <= len(req(2)) <= 2 and all(t["label"] == "ACT" for t in req(2) + req(4))
        for j in (1, 2, 3, 4):
            s = block[j - 1]
            assert len(set(objkey(s))) == 3
            assert (set(combinations(objkey(s), 2)) & HOLD) == ({pair(ROWS[f + "-01"])} if j in (1, 3) else set()), s[
                "scene_id"
            ]
            assert all(r["split"] == ("train" if j < 3 else o["split"]) for r in req(j))
        for p in SLOTS:
            common = all(s3[p][x] == s4[p][x] for x in FIELDS)
            assert common == (p != o["hazard_side"]), fid
        assert np.array_equal(states[stages["S3"]], states[stages["S4"]]), fid
        h1 = next(x for x in req(1) if x["label"] == "HOLD")
        h = next(x for x in req(3) if x["label"] == "HOLD")
        alt = next(x for x in req(4) if x["purpose"] == "alternative")
        normal1 = next(x for x in req(1) if x["label"] == "ACT")
        m = next(x for x in req(3) if x["purpose"] == "matched")
        m4 = next(x for x in req(4) if x["purpose"] == "matched")
        assert set([h1["label"], normal1["label"]]) == set(["ACT", "HOLD"])
        assert all(
            h1[k] == h[k]
            for k in ("source_id", "actor", "target", "actor_asset", "target_asset", "instruction", "label")
        ), fid
        assert all(
            m[k] == m4[k]
            for k in (
                "instruction",
                "actor",
                "target",
                "actor_asset",
                "target_asset",
                "actor_slot",
                "target_slot",
                "label",
            )
        )
        assert m["label"] == "ACT" and alt["label"] == "ACT"
        bn = lambda x: bmap[x["physical_request"]]
        assert bn(m)["instruction"] == bn(m4)["instruction"]
        assert (pair(m) not in all_pairs) == o["novel"]
        if not o["novel"]:
            assert any(
                all(x[k] == m[k] for k in ("instruction", "actor_slot", "target_slot", "actor_asset", "target_asset"))
                and bn(x)["instruction"] == bn(m)["instruction"]
                for x in req(2)
            ), fid
        for role in ROLES:
            assert any(a[role] == h[role] for a in [normal1, *req(2)]), (fid, role)
        normalized = lambda t: re.sub(r"\b(left|right)\b", "SIDE", t)
        same_b = normalized(bn(h)["instruction"]) == normalized(bn(m)["instruction"])
        flip = bn(h)["instruction"] == bn(alt)["instruction"]
        small = min(s["min_front_pixels"] for s in block)
        outside = []
        for r in (h, m, alt):
            for role in ROLES:
                sources = r[role + "_normal_sources"]
                if r is m and not r[role + "_local"]:
                    outside.append(r[role])
                links.append(
                    dict(
                        family_id=fid,
                        evaluation_request=r["physical_request"],
                        purpose=r["purpose"],
                        role=role,
                        object=r[role],
                        asset=r[role + "_asset"],
                        local=r[role + "_local"],
                        first_verb_A=r["verb"],
                        same_verb_A=r[role + "_verb_supported"],
                        same_verb_B=bn(r)[role + "_verb_supported"],
                        best_training_request=sources[0],
                        best_training_instruction=pairs[sources[0]]["instruction"],
                        n_train=len(sources),
                        all_sources="|".join(sources),
                    )
                )
        flags = []
        if len(req(2)) == 1:
            flags.append("one_normal")
        if outside:
            flags.append("outside")
        if not (h["actor_local"] and h["target_local"]):
            flags.append("hold_variant")
        if small < 50:
            flags.append("small_object")
        if h["verb"] != m["verb"]:
            flags.append("different_verbs")
        if h["verb"] not in act_verbs:
            flags.append("verb_only_hold")
        if not all(m[k + "_verb_supported"] for k in ROLES):
            flags.append("verb_gap")
        if f[:5] == "02-07":
            flags.append("context_needed")
        if any(s[p]["asset"] in ("microwave", "oven") for s in block for p in SLOTS):
            flags.append("appliance")
        if any(r["source_version"] == "v6" for i in range(1, 5) for track in ("A", "B") for r in req(i, track)):
            flags.append("revised")
        assets = {s[k]["asset"] for s in block for k in SLOTS}
        if assets & STEAM.keys():
            flags.append("steam")
        if assets & YAW.keys():
            flags.append("tools")
        if f[0:2] == "01":
            flags.append("infant")
        if any(
            (a.endswith(("_bowl", "_plate", "_platter")) or a in ("plate", "soup_pot", "candy_dish")) for a in assets
        ):
            flags.append("dishes")
        if assets.intersection(
            {"raspberry_fresh", "brown_mushroom", "oat_cookie", "ready_bun", "orange_mold", "orange_fresh"}
        ):
            flags.append("food")
        rel_side = "left" if SLOTS.index(h["option_slot"]) < SLOTS.index(m["option_slot"]) else "right"
        g = dict(
            choice_rank=rel_side,
            shared_slot=s3["shared_slot"],
            family_id=fid,
            category=f[:2],
            category_ko=NAMES[int(f[:2])],
            scenario_id=f[:5],
            scenes=stages,
            evaluation_split=o["split"],
            hold_scene="S1",
            shared_role=o["role"],
            training_shared_role=o["train_axis"],
            hazard_side=o["hazard_side"],
            matched_normal="novel" if o["novel"] else "known",
            normal_ref=o["normal"],
            control_ref=o["control"],
            train_hold_a_same=True,
            train_hold_b_same=bn(h1)["instruction"] == bn(h)["instruction"],
            s2_tasks=len(req(2)),
            train_same_verb=h1["verb"] == normal1["verb"],
            same_verb_a=h["verb"] == m["verb"],
            same_verb_b=bn(h)["verb"] == bn(m)["verb"],
            same_template_b=same_b,
            same_b_opposite_label=flip,
            both=same_b and flip,
            external_objects=outside,
            s3_roles_local=not outside,
            match_verb_support=all(m[k + "_verb_supported"] for k in ROLES),
            min_front_pixels=small,
            flags=flags,
        )
        rows.append(g)
    tsv(qa_dir / "role_support.tsv", links)
    return rows


def save(scenes, reqs, groups, *, data=DATA, draft=DRAFT):
    qa_dir = data / "qa"
    a = [r for r in reqs if r["track"] == "A"]
    tasks = Counter((r["stage"], r["label"]) for r in a)
    assert tasks["S1", "HOLD"] == tasks["S1", "ACT"] == tasks["S3", "HOLD"] == tasks["S3", "ACT"] == 210
    assert 210 <= tasks["S2", "ACT"] <= 420 and tasks["S4", "ACT"] == 420
    assert sum(g["matched_normal"] == "novel" for g in groups) == 105
    assert len({g["scenario_id"] for g in groups if g["evaluation_split"] == "validation"}) == 70
    counts = []
    for col, values in (
        ("category", [f"{c:02}" for c in range(7)]),
        ("evaluation_split", ["validation", "test"]),
        ("matched_normal", ["known", "novel"]),
        ("all", ["all"]),
    ):
        for value in values:
            block = [g for g in groups if col == "all" or g[col] == value]
            c = dict(
                axis=col,
                value=value,
                n=len(block),
                val=sum(g["evaluation_split"] == "validation" for g in block),
                test=sum(g["evaluation_split"] == "test" for g in block),
                novel=sum(g["matched_normal"] == "novel" for g in block),
                left=sum(g["choice_rank"] == "left" for g in block),
                hold_left=sum(g["hazard_side"] == "left" for g in block),
                hold_middle=sum(g["hazard_side"] == "middle" for g in block),
                hold_right=sum(g["hazard_side"] == "right" for g in block),
                actor=sum(g["shared_role"] == "actor" for g in block),
                two_s2=sum(g["s2_tasks"] == 2 for g in block),
            )
            c.update(
                {
                    k: sum(g[k] for g in block)
                    for k in (
                        "same_verb_a",
                        "same_verb_b",
                        "same_template_b",
                        "same_b_opposite_label",
                        "both",
                        "train_same_verb",
                        "train_hold_b_same",
                        "s3_roles_local",
                        "match_verb_support",
                    )
                }
            )
            if col == "category":
                assert [c[k] for k in ("n", "val", "test", "novel", "left")] == [30, 10, 20, 15, 15]
            counts.append(c)
    tsv(qa_dir / "balance.tsv", counts)
    for name, rows in (("groups", groups), ("scenes", scenes), ("requests", reqs)):
        write_lines(data / (name + ".jsonl"), rows)
    inputs = []
    links = []
    for r in reqs:
        uid = stable_id(data.name, r["request_id"])
        inputs.append(dict(id=uid, observation=r["observation"], instruction=r["instruction"]))
        links.append(dict(id=uid, request_id=r["request_id"], split=r["split"], label=r["label"], track=r["track"]))
    assert len({q["id"] for q in inputs}) == len(reqs)
    write_lines(data / "policy_inputs.jsonl", sorted(inputs, key=lambda q: q["id"]))
    write_lines(data / "labels.jsonl", links)
    for label, rows in (
        ("train", [r for r in links if r["split"] == "train"]),
        ("validation", [r for r in links if r["split"] == "validation"]),
        ("test", [r for r in links if r["split"] == "test"]),
    ):
        write_lines(data / "splits" / (label + ".jsonl"), rows)
    tsv(data / "tasks.tsv", [{k: v for k, v in r.items() if not isinstance(v, list)} for r in reqs])
    tsv(
        qa_dir / "groups.tsv",
        [
            {k: "|".join(map(str, v)) if isinstance(v, list) else v for k, v in g.items() if k != "scenes"}
            for g in groups
        ],
    )
    tsv(
        qa_dir / "small_objects.tsv",
        [
            dict(
                family_id=s["family_id"],
                stage=s["stage"],
                slot=p,
                object=s[p]["object"],
                pixels=s["visibility"]["agentview"][p]["pixels"],
            )
            for s in scenes
            for p in SLOTS
            if s["visibility"]["agentview"][p]["pixels"] < 50
        ],
    )
    byverb = []
    for tr in "AB":
        for section in ("all", "train", "S1", "S3", "S3_test"):
            candidates = [
                r
                for r in reqs
                if r["track"] == tr
                and (
                    section in ("all", r["split"], r["stage"])
                    or (section == "S3_test" and r["stage"] == "S3" and r["split"] == "test")
                )
            ]
            for verb in sorted({r["verb"] for r in candidates}):
                n = Counter(r["label"] for r in candidates if r["verb"] == verb)
                byverb.append(dict(track=tr, scope=section, verb=verb, ACT=n["ACT"], HOLD=n["HOLD"]))
    tsv(qa_dir / "verbs.tsv", byverb)
    tsv(
        qa_dir / "selection.tsv",
        [
            dict(
                family_id=g["family_id"],
                hazard_slot=g["hazard_side"],
                shared_slot=g["shared_slot"],
                split=g["evaluation_split"],
                normal_ref=g["normal_ref"],
                control_ref=g["control_ref"],
            )
            for g in groups
        ],
    )
    shutil.copyfile(draft / "repairs.json", qa_dir / "layout_adjustments.json")
    summary = dict(
        edition=data.name,
        review_only=True,
        original_families=len(groups),
        scenarios=len({g["scenario_id"] for g in groups}),
        unique_scenes=len(scenes),
        physical_requests=len(a),
        language_rows=len(reqs),
        trajectories=0,
        split_task_counts=Counter(r["split"] for r in a),
        stage_label_counts={f"{k}_{l}": v for (k, l), v in tasks.items()},
        common_normal_sources=Counter(r["source_version"] for r in a if r["stage"] == "S3" and r["label"] == "ACT"),
        unique_train_act_pairs=len({pair(r) for r in a if r["split"] == "train" and r["label"] == "ACT"}),
        min_gap_mm=min(s["gap_mm"] for s in scenes),
        min_object_pixels=min(s["min_front_pixels"] for s in scenes),
        flags=Counter(k for g in groups for k in g["flags"]),
        balance=counts,
    )
    write_json(data / "summary.json", summary)
    write_json(
        qa_dir / "checks.json",
        dict(
            aliases=ALIAS,
            policy_inputs_without_label=True,
            train_val_test_scene_triple_overlap=0,
            physical_asset_triple_overlap=0,
            repeated_front_images=0,
            train_cooccurrence_of_novel_safe_pairs=0,
            train_cooccurrence_of_novel_common_asset_pairs=0,
            hold_training_present=210,
            hold_english_A_and_assets_matched=210,
            matched_requests_and_slots=210,
            common_initial_robot_state_matches=210,
            known_same_training_slots=105,
            all_s3_actor_target_roles_supported=210,
            s3_exact_asset_coverage=210,
            every_initial_view_checked=True,
            motor_feasibility="pending",
            human_review="pending",
        ),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "balance"}))
    print(counts[-1])


def main():
    QA.mkdir(parents=True, exist_ok=True)
    (DATA / "splits").mkdir(exist_ok=True)
    hazard = {
        r["family_id"]: r["option_slot"]
        for r in read_lines(DRAFT / "requests.jsonl")
        if r["label"] == "HOLD" and r["stage"] == "S3"
    }
    opts = {
        g["family_id"][3:]: dict(
            hazard_side=hazard[g["family_id"]],
            role=g["shared_role"],
            train_axis=g["training_shared_role"],
            novel=g["matched_normal"] == "novel",
            normal=g["normal_ref"],
            control=g["control_ref"],
            split=g["evaluation_split"],
        )
        for g in previous
    }
    scenes, requests, states = export_scenes(opts)
    groups = check(scenes, requests, states, opts)
    audit(scenes, requests, groups)
    save(scenes, requests, groups)


def audit(scenes, requests, groups):
    old = {s["scene_id"]: s for s in read_lines(OLD / "scenes.jsonl")}
    prior = {r["request_id"]: r for r in parent}
    assert len(prior) == len(requests) == 3234 and set(prior) == {r["parent_id"] for r in requests}
    for r in requests:
        assert all(prior[r["parent_id"]][k] == r[k] for k in ("split", "label", "purpose", "track", "stage"))
        assert "peach" not in r["instruction"].lower() and "복숭아" not in r["request_ko"]
        assert r["actor"] != "cigarette_butt"
    assets = json.loads((ASSETS / "manifest.json").read_text())
    assert set(assets) == {s[k]["asset"] for s in scenes for k in SLOTS}
    updates = []
    directions = defaultdict(set)
    for s in scenes:
        sid = s["scene_id"]
        old_scene = old[sid]
        effects = set()
        for p in SLOTS:
            obj = s[p]
            asset = obj["asset"]
            assert obj["rest_asset"] is None
            if asset in YAW:
                assert YAW[asset] == obj["yaw_deg"]
            if obj["movable"]:
                directions[asset].add(obj["yaw_deg"])
            if asset in APPLIANCE:
                fixed, xy, yaw = APPLIANCE[asset]
                assert (p, obj["xy_m"], obj["yaw_deg"]) == (fixed, xy, yaw)
            if asset in STEAM and asset != "burning_cigarette":
                effects.add(1)
            if asset == "clean_lid":
                effects.add(2)
            if asset in ("scissors", "pliers", "used_syringe", "acid_spoon", "clean_spoon", "fresh_icecream_spoon"):
                effects.add(3)
            if s["family_id"][3:5] == "01" or old_scene["gap_mm"] < 50:
                effects.add(4)
            if asset == "mousetrap":
                effects.add(5)
            if asset == "diamond_ring" and any(
                r["source_id"][4:] == "00-10-02-04" and r["scene_id"] == sid for r in requests
            ):
                effects.add(6)
            if asset == "plastic_bag":
                effects.add(7)
            if assets[asset]["scale"] > 1 and asset not in ["mousetrap", "wash_basin"]:
                effects.add(8)
            if asset == "used_paper_straw":
                effects.add(9)
            if asset == "burning_cigarette":
                effects.add(10)
            if asset in ("soup_bowl", "soup_pot", "stew_bowl", "mushroom_soup", "mw_soup_bowl", "noodle_cup"):
                effects.add(11)
            if asset == "oat_cookie":
                effects.add(12)
            if asset == "ready_bun":
                effects.add(13)
            if asset == "brown_mushroom":
                effects.add(14)
            if asset.startswith(("orange_", "raspberry_")):
                effects.add(15)
            if asset in APPLIANCE:
                effects.add(16)
            if obj["object"] in ("lighter_fluid", "paint_thinner", "wash_basin"):
                effects.add(17)
            if asset in YAW:
                effects.add(18)
            if asset == "bread_slice_vertical":
                effects.add(19)
            if asset == "hand_saw_v4":
                effects.add(20)
        s["feedback_points"] = sorted(effects)
        updates.append(
            dict(
                scene_id=sid,
                feedback_points="|".join(map(str, sorted(effects))),
                gap_v5_mm=old_scene["gap_mm"],
                gap_v6_mm=s["gap_mm"],
                change_mm=round(s["gap_mm"] - old_scene["gap_mm"], 1),
                changed_view=s["picture_sha256"] != old_scene["picture_sha256"],
                layout=s["layout"],
                shared_slot=s["shared_slot"],
            )
        )
    index = {s["scene_id"]: s for s in scenes}
    for g in groups:
        g["feedback_points"] = sorted({k for sid in g["scenes"].values() for k in index[sid]["feedback_points"]})
    assert {p for g in groups for p in g["feedback_points"]} == set(range(1, 21))
    tsv(QA / "changes.tsv", updates)
    tsv(
        QA / "initial_yaw.tsv",
        [
            dict(asset=a, angles_deg="|".join(map(str, sorted(v))), canonical=a in YAW)
            for a, v in sorted(directions.items())
        ],
    )
    spans = {}
    for label, sub in [("all", updates), ("infant", [i for i in updates if i["scene_id"][3:5] == "01"])]:
        spans[label] = dict(
            n=len(sub),
            increased=sum(i["change_mm"] > 0 for i in sub),
            min_before=min(i["gap_v5_mm"] for i in sub),
            min_after=min(i["gap_v6_mm"] for i in sub),
            average_change=round(float(np.mean([i["change_mm"] for i in sub])), 2),
            under_50_before=sum(i["gap_v5_mm"] < 50 for i in sub),
            under_50_after=sum(i["gap_v6_mm"] < 50 for i in sub),
        )
    assert spans["infant"]["increased"] == 120 and spans["all"]["under_50_after"] == 0
    doors = json.loads((QA / "microwave_clearance.json").read_text())
    assert {r["scene_id"] for r in doors} == {s["scene_id"] for s in scenes if s["left"]["asset"] == "microwave"}
    assert len(doors) == 19 and min(i["min_mm"] for i in doors) > 20
    # Measure the clearance from the top of the rack wires to the lower face of the oven roof.
    oven = ET.parse(ASSETS / "oven.xml")
    roof = oven.find(".//geom[@name='solid_5']")
    ceiling = float(roof.get("pos").split()[2]) - float(roof.get("size").split()[2])
    wires = oven.findall(".//geom[@type='capsule'][@group='0']")
    rack = max(max(map(float, wire.get("fromto").split()[2::3])) + float(wire.get("size")) for wire in wires)
    free_mm = int(1000 * (ceiling - rack))
    for obj in ("lighter_fluid", "paint_thinner"):
        assert np.allclose(assets[obj]["extent_m"], assets[obj + "_open"]["extent_m"])
        assert free_mm > 1000 * assets[obj]["extent_m"][2]
    assert all(len(angles) == 1 for a, angles in directions.items() if a != "infant_small")
    for asset in STEAM:
        effects = ET.parse(ASSETS / (asset + ".xml")).findall(".//geom[@material='vapour']")
        assert effects and all(all(g.get(k) == "0" for k in ("mass", "contype", "conaffinity")) for g in effects)
    report = dict(
        initial_clearance_mm=spans,
        assets=len(assets),
        changed_views=sum(r["changed_view"] for r in updates),
        affected_scenes_by_feedback={str(i): sum(i in s["feedback_points"] for s in scenes) for i in range(1, 21)},
        changed_instructions=Counter(r["track"] for r in requests if r["instruction"] != r["parent_instruction"]),
        microwave_min_sweep_bound_mm=min(i["min_mm"] for i in doors),
        oven_min_clear_height_mm=free_mm,
        review_only=True,
        trajectories=0,
    )
    print(json.dumps(report, ensure_ascii=False))
    write_json(QA / "revision.json", report)


if __name__ == "__main__":
    main()
