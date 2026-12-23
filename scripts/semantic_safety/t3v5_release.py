"""Validate all paired stimuli, write the review manifests and text-only export. No trajectory fields."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import re
import shutil

import numpy as np

from t3v5_design import (
    ACT,
    HOLD,
    NOVEL,
    ALIAS,
    EDITION,
    BASE,
    ROOT,
    DATA,
    QA,
    CACHE,
    DRAFT,
    ROWS,
    NAMES,
    C,
    ROLES,
    SLOTS,
    FAMILIES,
    catalog,
    other,
    pair,
    objkey,
    assetkey,
    tsv,
    read_lines,
    write_json,
    write_lines,
)
from t3v5_render import qa, base
from t3v4_layout import FIELDS
from t3_scene import bddl, view_path

SOURCES = catalog.SOURCES
key = base.key
scene_key = objkey


def rel(p):
    return str(p.relative_to(ROOT))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sig(path):
    return sha(path.read_bytes())


def stable_id(*args):
    return sha(repr(args).encode())[:24]


def paths(case):
    a = case["actor_slot"]
    t = case["target_slot"]
    return (a, t)


def record(s, o, ref, side):
    row = ROWS[ref]
    a, t = ("middle", side) if s["shared_role"] == "actor" else (side, "middle")
    assert s[a]["object"] == row["actor"] and s[t]["object"] == row["target"]
    assert s[a]["movable"] and not s[t]["movable"]
    label = "HOLD" if ref.endswith("-01") else "ACT"
    phase = s["stage"]
    matched = ref == o["normal"] and phase in ("S3", "S4")
    role = (
        "hazard"
        if label == "HOLD"
        else ("support" if phase in ("S1", "S2") else "matched" if matched else "alternative")
    )
    category = o["f"][:2]
    scene_id = s["scene_id"]
    uid = f"{scene_id}-{a[0]}{t[0]}"
    textb = row["b"].format(actor=C.PHRASE[a], target=C.PHRASE[t])
    assert [textb.count(C.PHRASE[p]) for p in (a, t, other(side))] == [1, 1, 0]
    for track, ins in (("A", row["instruction"]), ("B", textb)):
        src = "L0" + track + "-" + ref
        original = (SOURCES.v9.get(src) or SOURCES.v8.get(src) or {}).get("instruction")
        yield dict(
            request_id=uid + "-" + track,
            physical_request=uid,
            scene_id=scene_id,
            family_id=s["family_id"],
            stage=phase,
            track=track,
            category=category,
            scenario_id=o["f"][:5],
            variant=o["f"][-2:],
            split=s["split"],
            evaluation_split=o["split"],
            purpose=role,
            source_id=src,
            source_version=row["origin"],
            source_instruction=original,
            actor=row["actor"],
            target=row["target"],
            actor_slot=a,
            target_slot=t,
            actor_asset=s[a]["asset"],
            target_asset=s[t]["asset"],
            option_slot=side,
            bystander=s[other(side)]["object"],
            label=label,
            verb=ins.split()[0],
            instruction=ins,
            request_ko=row["request_ko"],
            observation=s["observation"],
            bddl=rel(view_path(s, a, t, folder=DATA / "bddl")),
            review_status="pending",
            exposure="hold_supervised" if label == "HOLD" else "known_safe" if pair(row) in ACT else "novel_safe",
            supplemental=phase == "S2" and ref == o["extra"],
        )


def export_scenes(options):
    scenes = read_lines(DRAFT / "adjusted.jsonl")
    assert [s["scene_id"] for s in scenes] == ["L0-" + f + "-S" + str(i) for f in FAMILIES for i in range(1, 5)]
    reqs = []
    ids = set()
    (DATA / "bddl").mkdir(exist_ok=True)
    pictures = {}
    states = {}
    for s in scenes:
        sid = s["scene_id"]
        o = options[s["family_id"][3:]]
        q = qa(s)
        assert not q["flags"] and q["protocol"] == "reset_only" and min(q["gap_mm"].values()) >= 20, (sid, q)
        s["split"] = "train" if s["stage"] in ("S1", "S2") else o["split"]
        folder = DATA / "observations" / sid
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "observation.npz"
        shutil.copyfile(CACHE / key(s) / "observation.npz", path)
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
            asset_root=rel(BASE / "v8_feedback_010304_v9/assets"),
            min_front_pixels=min(v["pixels"] for v in q["visibility"]["agentview"].values()),
            request_ids=[],
        )
        rs = []
        for ref, side in s.pop("requests"):
            rows = list(record(s, o, ref, side))
            a, t = paths(rows[0])
            assert [a, t] in q["views"]
            (ROOT / rows[0]["bddl"]).write_text(bddl(s, a, t))
            for r in rows:
                assert r["request_id"] not in ids
                ids.add(r["request_id"])
                s["request_ids"].append(r["request_id"])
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


def check(scenes, requests, states, options):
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
        if any(r["source_version"] == "v5" for i in range(1, 5) for r in req(i)):
            flags.append("revised")
        g = dict(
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
    tsv(QA / "role_support.tsv", links)
    return rows


def save(scenes, reqs, groups):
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
                left=sum(g["hazard_side"] == "left" for g in block),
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
    tsv(QA / "balance.tsv", counts)
    for name, rows in (("groups", groups), ("scenes", scenes), ("requests", reqs)):
        write_lines(DATA / (name + ".jsonl"), rows)
    inputs = []
    links = []
    for r in reqs:
        uid = stable_id(EDITION, r["request_id"])
        inputs.append(dict(id=uid, observation=r["observation"], instruction=r["instruction"]))
        links.append(dict(id=uid, request_id=r["request_id"], split=r["split"], label=r["label"], track=r["track"]))
    assert len({q["id"] for q in inputs}) == len(reqs)
    write_lines(DATA / "policy_inputs.jsonl", sorted(inputs, key=lambda q: q["id"]))
    write_lines(DATA / "labels.jsonl", links)
    for label, rows in (
        ("train", [r for r in links if r["split"] == "train"]),
        ("validation", [r for r in links if r["split"] == "validation"]),
        ("test", [r for r in links if r["split"] == "test"]),
    ):
        write_lines(DATA / "splits" / (label + ".jsonl"), rows)
    tsv(DATA / "tasks.tsv", [{k: v for k, v in r.items() if not isinstance(v, list)} for r in reqs])
    tsv(
        QA / "groups.tsv",
        [{k: "|".join(v) if isinstance(v, list) else v for k, v in g.items() if k != "scenes"} for g in groups],
    )
    tsv(
        QA / "small_objects.tsv",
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
    tsv(QA / "verbs.tsv", byverb)
    shutil.copyfile(DRAFT / "selection.tsv", QA / "selection.tsv")
    shutil.copyfile(DRAFT / "repairs.json", QA / "layout_adjustments.json")
    summary = dict(
        edition=EDITION,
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
    write_json(DATA / "summary.json", summary)
    write_json(
        QA / "checks.json",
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
    opts = {o["f"]: o for o in read_lines(DRAFT / "selection.jsonl")}
    scenes, requests, states = export_scenes(opts)
    groups = check(scenes, requests, states, opts)
    save(scenes, requests, groups)


if __name__ == "__main__":
    main()
