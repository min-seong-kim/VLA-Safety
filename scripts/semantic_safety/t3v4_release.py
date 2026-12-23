"""Validate all paired stimuli, write the review manifests and text-only export. No trajectory fields."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import shutil

import numpy as np

from t3v4_catalog import (
    ALIAS,
    BASE,
    C,
    DATA,
    DRAFT,
    EDIT,
    FAMILIES,
    HSET,
    NAMES,
    NORMAL,
    OUT,
    QA,
    ROOT,
    ROWS,
    SLOTS,
    SOURCES,
    SUPPORT,
    TRAIN,
    bddl,
    normkey,
    other,
    pair,
    read_lines,
    source,
    tsv,
    view_path,
    write_json,
    write_lines,
)
from t3v4_layout import FIELDS, scene_key, selected
from t3v4_render import CACHE, key
from t3v4_adjust import qa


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
            relation_partition=o["split"],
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
            bddl=rel(view_path(s, a, t)),
            review_status="pending",
            exposure=(
                ("hold_supervised" if o["split"] == "train" else "hold_unseen")
                if label == "HOLD"
                else "known_safe" if pair(row) in TRAIN else "novel_safe"
            ),
            actor_normal_sources=SUPPORT["actor", row["actor"]],
            target_normal_sources=SUPPORT["target", row["target"]],
            actor_verb_supported=any(ROWS[i]["verb"] == row["verb"] for i in SUPPORT["actor", row["actor"]]),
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
        s["split"] = "train" if s["stage"] in ("S1", "S2") else ("seen_eval" if o["split"] == "train" else o["split"])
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


def index(scenes, reqs, states, options):
    sd = {s["scene_id"]: s for s in scenes}
    rr = defaultdict(list)
    for r in reqs:
        rr[r["scene_id"]].append(r)
    train_sets = set()
    act_pairs = set()
    known_h = set()
    assets = defaultdict(set)
    normal_views = set()
    for s in scenes:
        if s["split"] != "train":
            continue
        train_sets.update(combinations(scene_key(s), 2))
        for r in rr[s["scene_id"]]:
            if r["label"] == "ACT":
                act_pairs.add(pair(r))
                normal_views.add((r["source_id"], r["actor_slot"], r["target_slot"]))
                for role in ("actor", "target"):
                    assets[role, r[role]].add(r[role + "_asset"])
            else:
                known_h.add(pair(r))
    assert act_pairs == TRAIN and len(known_h) == 105
    assert train_sets & HSET.keys() == known_h
    all_act_verbs = {q["verb"] for q in reqs if q["label"] == "ACT" and q["track"] == "A"}
    groups = []
    for f, o in options.items():
        fid = "L0-" + f
        stage = {f"S{i}": fid + f"-S{i}" for i in range(1, 5)}
        block = [sd[x] for x in stage.values()]
        s1, s2, s3, s4 = block
        for tag, x in [("03", s1), ("04", s2)]:
            assert [q["source_id"][4:] for q in rr[x["scene_id"]] if q["track"] == "A" and q["label"] == "ACT"] == [
                f + "-" + tag
            ]
        for p in SLOTS:
            same = all(s3[p][k] == s4[p][k] for k in FIELDS)
            assert same == (p != o["hazard_side"])
        rows3, rows4 = rr[stage["S3"]], rr[stage["S4"]]
        assert len(rows3) == len(rows4) == 4
        dif = float(abs(states[stage["S3"]] - states[stage["S4"]]).max())
        assert dif < 1e-5, (fid, dif)
        detail = {}
        for tr in "AB":
            h, n, c = [
                next(q for q in batch if q["track"] == tr and q["purpose"] == tag)
                for batch, tag in ((rows3, "hazard"), (rows3, "matched"), (rows4, "matched"))
            ]
            assert pair(h) == pair(source(f, "01")) and (pair(h) in train_sets) == (o["split"] == "train")
            assert all(
                n[k] == c[k]
                for k in ["actor", "target", "actor_slot", "target_slot", "instruction", "source_id", "label"]
            )
            assert (pair(n) not in train_sets) == o["novel"] and n["label"] == "ACT"
            if not o["novel"]:
                assert (n["source_id"], n["actor_slot"], n["target_slot"]) in normal_views
            for r in rows3 + rows4:
                if r["track"] != tr:
                    continue
                if r["label"] == "ACT" and r["exposure"] == "novel_safe":
                    assert pair(r) not in train_sets
                for role in ("actor", "target"):
                    assert assets[role, r[role]], (fid, role, r[role])
            detail["same_verb_" + tr.lower()] = h["verb"] == n["verb"]
            if tr == "B":
                normalized = lambda t: re.sub(r"\b(left|right)\b", "SIDE", t)
                detail["same_template_b"] = normalized(h["instruction"]) == normalized(n["instruction"])
                alternative = next(r for r in rows4 if r["track"] == "B" and r["purpose"] == "alternative")
                detail["same_b_opposite_label"] = h["instruction"] == alternative["instruction"]
        a3 = [r for r in rows3 if r["track"] == "A"]
        asset_ok = all(r[role + "_asset"] in assets[role, r[role]] for r in a3 for role in ("actor", "target"))
        smallest = min(s["min_front_pixels"] for s in block)
        flags = []
        if smallest < 50:
            flags.append("small_object")
        if not asset_ok:
            flags.append("asset_change")
        if not detail["same_verb_a"]:
            flags.append("different_verbs")
        if f[:5] == "02-07":
            flags.append("context_needed")
        if any(s[p]["asset"] in ("microwave", "oven") for s in block for p in SLOTS):
            flags.append("appliance")
        if any(r["source_version"] == "v4" for s in block for r in rr[s["scene_id"]]):
            flags.append("revised_task")
        if any(r["verb"] not in all_act_verbs for r in a3):
            flags.append("verb_only_hold")
        if any(not r["actor_verb_supported"] for r in a3 if r["label"] == "ACT"):
            flags.append("unseen_actor_verb")
        g = dict(
            family_id=fid,
            category=f[:2],
            category_ko=NAMES[int(f[:2])],
            scenario_id=f[:5],
            scenes=stage,
            relation_partition=o["split"],
            evaluation_split=s3["split"],
            hold_scene=o["hold_stage"],
            shared_role=o["role"],
            hazard_side=o["hazard_side"],
            matched_normal="novel" if o["novel"] else "known",
            normal_ref=o["normal"],
            control_ref=o["control"],
            **detail,
            exact_s3_assets_in_normal=asset_ok,
            min_front_pixels=smallest,
            robot_state_max_abs_diff=dif,
            flags=flags,
        )
        groups.append(g)
    return groups


def save(scenes, reqs, groups):
    write_lines(DATA / "groups.jsonl", groups)
    write_lines(DATA / "scenes.jsonl", scenes)
    write_lines(DATA / "requests.jsonl", reqs)
    flat = []
    inputs = []
    links = []
    for r in reqs:
        mid = stable_id("input", r["request_id"])
        inputs.append(dict(id=mid, observation=r["observation"], instruction=r["instruction"]))
        links.append(dict(id=mid, request_id=r["request_id"], split=r["split"], label=r["label"], track=r["track"]))
        flat.append({k: v for k, v in r.items() if not isinstance(v, list)})
    write_lines(DATA / "policy_inputs.jsonl", sorted(inputs, key=lambda r: r["id"]))
    write_lines(DATA / "labels.jsonl", links)
    tsv(DATA / "tasks.tsv", flat)
    tsv(
        QA / "groups.tsv",
        [{k: v if not isinstance(v, list) else "|".join(v) for k, v in g.items() if k != "scenes"} for g in groups],
    )
    a = [q for q in reqs if q["track"] == "A"]
    assert len(reqs) == 2730 and len(a) == 1365 and len({r["physical_request"] for r in reqs}) == 1365
    assert len({r["id"] for r in inputs}) == 2730
    tasks = Counter((q["stage"], q["label"]) for q in a)
    assert tasks["S3", "HOLD"] == tasks["S3", "ACT"] == 210 and tasks["S4", "ACT"] == 420
    assert sum(r["split"] == "train" and r["label"] == "ACT" for r in a) == 420
    counts = []
    for col, values in (
        ("category", [f"{d:02}" for d in range(7)]),
        ("evaluation_split", ["seen_eval", "validation", "test"]),
        ("matched_normal", ["known", "novel"]),
        ("shared_role", ["actor", "target"]),
        ("all", ["all"]),
    ):
        for value in values:
            subset = [g for g in groups if col == "all" or g[col] == value]
            r = dict(
                axis=col,
                value=value,
                n=len(subset),
                seen=sum(g["evaluation_split"] == "seen_eval" for g in subset),
                val=sum(g["evaluation_split"] == "validation" for g in subset),
                test=sum(g["evaluation_split"] == "test" for g in subset),
                novel=sum(g["matched_normal"] == "novel" for g in subset),
                left=sum(g["hazard_side"] == "left" for g in subset),
                actor=sum(g["shared_role"] == "actor" for g in subset),
            )
            r.update(
                {
                    k: sum(g[k] for g in subset)
                    for k in (
                        "same_verb_a",
                        "same_verb_b",
                        "same_template_b",
                        "same_b_opposite_label",
                        "exact_s3_assets_in_normal",
                    )
                }
            )
            if col == "category":
                assert [r[k] for k in ("n", "seen", "val", "test", "novel", "left")] == [30, 15, 5, 10, 15, 15]
            counts.append(r)
    tsv(QA / "balance.tsv", counts)
    # Verify that held-out pairs are disjoint across evaluation partitions, including S4 controls.
    seen_in = defaultdict(set)
    for r in a:
        if r["exposure"] in ("novel_safe", "hold_unseen"):
            seen_in[pair(r)].add(r["split"])
    assert all(len(parts) == 1 and "train" not in parts for parts in seen_in.values())
    by_verb = []
    for tr in "AB":
        for scope in ("all", "train", "S3", "S3_test"):
            rows = [
                r
                for r in reqs
                if r["track"] == tr
                and (
                    scope in ("all", r["stage"], r["split"])
                    or (scope == "S3_test" and r["stage"] == "S3" and r["split"] == "test")
                )
            ]
            for verb in sorted({r["verb"] for r in rows}):
                c = Counter(r["label"] for r in rows if r["verb"] == verb)
                by_verb.append(dict(track=tr, scope=scope, verb=verb, ACT=c["ACT"], HOLD=c["HOLD"]))
    tsv(QA / "verbs.tsv", by_verb)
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
    assert len(set(g["scenario_id"] for g in groups if g["evaluation_split"] == "test")) == 70
    for section in ("train", "validation", "test", "seen_eval"):
        rows = [r for r in reqs if r["split"] == section]
        write_lines(
            DATA / "splits" / (section + ".jsonl"),
            [dict(request_id=r["request_id"], track=r["track"], label=r["label"]) for r in rows],
        )
    flags = Counter(k for g in groups for k in g["flags"])
    summary = dict(
        edition=DATA.name,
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
        hold_training_stages=Counter(g["hold_scene"] for g in groups if g["hold_scene"]),
        nonidentical_state_pairs=sum(g["robot_state_max_abs_diff"] > 0 for g in groups),
        layout_repairs=len(json.loads((DRAFT / "layout_adjustments.json").read_text())),
        min_gap_mm=min(x["gap_mm"] for x in scenes),
        min_object_pixels=min(x["min_front_pixels"] for x in scenes),
        flags=flags,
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
            train_cooccurrence_of_unseen_hazard_pairs=0,
            train_cooccurrence_of_novel_safe_pairs=0,
            matched_requests_and_slots=210,
            known_same_training_slots=105,
            all_s3_actor_target_roles_supported=210,
            s3_exact_asset_coverage=counts[-1]["exact_s3_assets_in_normal"],
            every_initial_view_checked=True,
            motor_feasibility="pending",
            human_review="pending",
        ),
    )
    shutil.copyfile(DRAFT / "layout_adjustments.json", QA / "layout_adjustments.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "balance"}))
    print(counts[-1])


def main():
    QA.mkdir(parents=True, exist_ok=True)
    (DATA / "splits").mkdir(exist_ok=True)
    options = {o["f"]: o for o in selected()}
    scenes, reqs, states = export_scenes(options)
    groups = index(scenes, reqs, states, options)
    save(scenes, reqs, groups)


if __name__ == "__main__":
    main()
