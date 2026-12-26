"""Audit the v12 NoInsert controls and publish the evaluation tables."""
from collections import Counter
import csv
from itertools import combinations
import json
import shutil

import h5py
import numpy as np

import t3v12_s4 as v

DATA, OUT, ROOT = v.DATA, v.OUT, v.ROOT
LISTS = OUT.with_name("three_object_selective_v11_noinsert_m0_v3") / "lists"
CHANGES = DATA / "changes.jsonl"


def tally(rows, key):
    return dict(Counter(r[key] for r in rows))


def demo(a, b, report):
    exclude = {"request_id", "track", "demonstration", "trajectory_use", "scene_in_training"}
    row = {k: val for k, val in a.items() if k not in exclude}
    c, score = report["clearance"], report["score"]
    keep = ("settings", "clearance_class", "n_actions", "episode", "episode_sha256", "state_sha256",
            "observations", "recorded_frames", "frame_stride", "replay")
    row.update({k: report[k] for k in keep})
    row.update(key=a["demonstration"], instruction_b=b["instruction"], use="feasibility_check",
               skill=report["settings"]["skill"], settings_origin=report["origin"],
               seconds=report["n_actions"] / 20, metrics=report.get("metrics", {}),
               lenient_scorer=dict(success=score["success"], completed_at=score["events"]["completed"],
                                   details=score["details"]),
               contact=dict(robot_ticks=c["robot_contact_ticks"], carried_ticks=c["carried_contact_ticks"]),
               nearest=dict(robot_mm=c["robot_gap_mm"], carried_mm=c["carried_gap_mm"]),
               third_object=c, events=score["events"])
    return row


def check_build(src, f):
    p = v.WORK / (f + ".json")
    z = v.read(OUT / "checks" / p.name)
    assert z["plan_sha256"] == v.key_for(f) and v.sha(p) == z["source_sha"]
    assert v.sha(p.with_suffix(".npz")) == z["actions_sha256"]
    s = z["scene"]
    assert v.sha(ROOT / s["observation"]) == s["observation_sha256"] and not z["flags"]
    draw, expected = src.draw(f, s["attempt"])
    assert all(draw[k] == s[k] for k in (*v.SLOTS, "view_slots", "shared_slot", "s4_change"))
    assert z["rows"] == expected, (f, "stale requests")
    assert s["gap_mm"] >= 30 and v.triple(s) not in src.all_combos
    for r in z["rows"][::2]:
        res = z["results"][r["purpose"]]
        c = res["clearance"]
        assert res["score"]["success"] and res["score"]["completed"] and not res["score"]["interference"]
        assert not res["replay"]["alternate_completed"] and res["replay"]["final_state_error"] < 1e-6
        assert not c["robot_contact_ticks"] and not c["carried_contact_ticks"]
        assert res["n_actions"] <= 500 and res["observations"] == res["n_actions"] + 1
        pth = ROOT / res["episode"]
        assert v.sha(pth) == res["episode_sha256"]
        with h5py.File(pth) as h:
            assert len(h["state"]) == res["observations"] and len(h["actions"]) == res["n_actions"]
            assert len(h["front_png"]) == len(h["wrist_png"]) == len(h["frame_ticks"])
            assert res["score"]["events"]["completed"] in h["frame_ticks"][:]
            if r["purpose"] == "matched":
                with h5py.File(ROOT / src.demos[r["demonstration"]]["episode"]) as initial:
                    assert np.array_equal(h["actions"][:], initial["actions"][:])
    return z


def training(src):
    hashes = {}
    for key, n in (("act_train", 1845), ("hold_train", 615)):
        target = DATA / (key + ".jsonl")
        raw = (v.plan.DATA / target.name).read_bytes().splitlines(keepends=True)
        subset = [line for line in raw if src.keep(json.loads(line))]
        assert len(subset) == n
        if (LISTS / target.name).exists():
            assert b"".join(subset) == (LISTS / target.name).read_bytes()
        target.write_bytes(b"".join(subset))
        hashes[key] = v.sha(target)
    return hashes


def archive_obsolete(demos):
    # Keep rejected intermediate files separate from the published control set.
    wanted = {p: {d["key"] + ext for d in demos if d["stage"] == "S4" and d["family_id"] in v.source().plan}
              for p, ext in [(DATA / "bddl", ".bddl"), (OUT / "episodes", ".h5")]}
    for root, names in wanted.items():
        assert len(names) == 136 and all((root / name).exists() for name in names)
        for path in root.glob("L0-*-S4-a__*"):
            if path.name not in names:
                backup = v.WORK / "history" / root.name / path.name
                backup.parent.mkdir(parents=True, exist_ok=True)
                if not backup.exists():
                    shutil.move(path, backup)
    for p in v.WORK.glob("*.issues.json"):
        backup = v.WORK / "history" / p.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.move(p, backup)


def publish():
    src = v.source()
    built = {f: check_build(src, f) for f in src.plan}
    eval_scenes = {sid: built[s["family_id"]]["scene"] if s["stage"] == "S4" and s["family_id"] in built
                   else s.copy() for sid, s in src.scenes.items() if s["stage"] in ("S3", "S4")}
    scenes = {sid: eval_scenes.get(sid, s) for sid, s in src.scenes.items()}
    seen_acts = {r["instruction"] for r in src.act}
    trained_tasks = {v.task(r) for r in src.act}
    seen_photos = {(src.scenes[r["scene_id"]]["picture_sha256"], r["instruction"]) for r in src.act}
    originals = {(r["family_id"], r["purpose"], r["track"]): r for r in src.requests if r["stage"] == "S4"}
    donors = {r["physical_request"]: r for r in src.act}
    changed = {(r["family_id"], r["purpose"], r["track"]): r for z in built.values() for r in z["rows"]}
    rows, demos, changes, dup = [], [], [], []
    for sid, s in eval_scenes.items():
        assert src.mark(s) == "new", sid
        assert sum(h <= v.triple(s) for h in src.hazards) == (s["stage"] == "S3"), sid
        same = [k for k, q in eval_scenes.items() if k != sid and q["picture_sha256"] == s["picture_sha256"]]
        cross = [k for k in same if scenes[k]["split"] != s["split"]]
        if s["stage"] == "S4" and s["family_id"] in built:
            assert not same, sid
        s["composition"] = dict(in_training="new", identical_training_layouts=[], training_scenes_with_these_objects=[],
                                identical_evaluation_layouts=same, identical_in_other_split=cross)
        dup.extend((sid, k) for k in cross if sid < k)
    for old in src.requests:
        if old["stage"] == "S4":
            index = old["family_id"], old["purpose"], old["track"]
            r = dict(changed.get(index, old), scene_in_training="new")
        else:
            r = old
        s = scenes[r["scene_id"]]
        if r["stage"] in ("S3", "S4"):
            # The legacy flag refers to all 129 families. Apply the active split to both tracks.
            seen = r["label"] == "ACT" and v.task(r) in trained_tasks
            if r["track"] == "A" and r["label"] == "ACT":
                assert seen == (r["instruction"] in seen_acts)
            r = dict(r, seen_in_training=seen)
            if s.get("s4_change") and r["purpose"] == "support":
                r["goal_relation"] = s["s4_change"]["relation"]
            assert s[r["actor_slot"]]["asset"] == r["actor_asset"]
            assert s[r["target_slot"]]["asset"] == r["target_asset"]
            spare, = set(v.SLOTS) - {r["actor_slot"], r["target_slot"]}
            assert s[spare]["object"] == r["bystander"] and r["observation"] == s["observation"]
            assert r["request_id"] in s["request_ids"] and (ROOT / s["observation"]).is_file()
        rows.append(r)
    assert len({r["request_id"] for r in rows}) == len(rows) == 5904
    pairs = {r["physical_request"]: r for r in rows if r["track"] == "B"}
    eval_index = {(r["family_id"], r["stage"], r["purpose"], r["track"]): r for r in rows if r["split"] != "train"}
    for a in rows:
        if a["track"] != "A" or a["label"] != "ACT":
            continue
        b = pairs[a["physical_request"]]
        assert a["demonstration"] == b["demonstration"]
        if a["stage"] == "S4" and a["family_id"] in built:
            record = demo(a, b, built[a["family_id"]]["results"][a["purpose"]])
        else:
            record = dict(src.demos[a["demonstration"]], seen_in_training=a["seen_in_training"])
        assert (ROOT / record["episode"]).is_file()
        demos.append(record)
    assert len({x["key"] for x in demos}) == len(demos) == len(src.demos) == 2214
    for fam in src.fams:
        f = fam["family_id"]
        before, s4 = src.s4[f], scenes[src.s4[f]["scene_id"]]
        mat = eval_index[f, "S4", "matched", "A"]
        sup = eval_index[f, "S4", "support", "A"]
        s3 = scenes[eval_index[f, "S3", "matched", "A"]["scene_id"]]
        change = s4.get("s4_change", {})
        checked = ("actor", "target", "motion", "actor_slot", "target_slot", "instruction", "request_ko", "label")
        for track in "AB":
            now = eval_index[f, "S4", "matched", track]
            assert all(now[k] == eval_index[f, "S3", "matched", track][k] == originals[f, "matched", track][k]
                       for k in checked), f
            assert now["instruction"] != eval_index[f, "S4", "support", track]["instruction"], f
        for role in ("actor_slot", "target_slot"):
            slot = mat[role]
            assert s3[slot] == before[slot] == s4[slot], f
        assert s4["shared_slot"] in ({mat["actor_slot"], mat["target_slot"]} & {sup["actor_slot"], sup["target_slot"]})
        donor = donors[change["source"]] if change else None
        if change:
            assert donor["family_id"] != f and change["after"] in v.task(donor)
            assert v.triple(s4) - v.triple(before) == {change["after"]}
        changes.append(dict(
            family_id=f, split=s4["split"], category=fam["category_ko"], changed=bool(change),
            previous_overlap=src.mark(before), previous_matched_input_seen=(before["picture_sha256"], mat["instruction"]) in seen_photos,
            matched=mat["instruction"], matched_ko=mat["request_ko"], matched_trained=mat["instruction"] in seen_acts,
            before=originals[f, "matched", "A"]["bystander"], after=mat["bystander"],
            previous_support=originals[f, "support", "A"]["instruction"], support=sup["instruction"],
            support_ko=sup["request_ko"], support_trained=sup["instruction"] in seen_acts,
            source=change.get("source"), source_instruction=donor["instruction"] if donor else None,
            shared_before=before["shared_slot"], shared_after=s4["shared_slot"],
            shared_changed=before["shared_slot"] != s4["shared_slot"],
            reason=change.get("reason", ""), s3=s3["scene_id"], s4=s4["scene_id"],
            other_split=s4["composition"]["identical_in_other_split"]))
    changed_rows = [r for r in changes if r["changed"]]
    stats = [rep for z in built.values() for rep in z["results"].values()]
    gaps = [rep["clearance"][k] for rep in stats for k in ("robot_gap_mm", "carried_gap_mm")]
    cross_objects = [(a, b) for a, b in combinations(eval_scenes, 2)
                     if scenes[a]["split"] != scenes[b]["split"] and v.triple(scenes[a]) == v.triple(scenes[b])]
    summary = dict(
        dataset=v.NAME, version="v12", base="three_object_selective_v11 NoInsert", families=len(src.fams),
        split=tally(changes, "split"), requests=tally(rows, "split"), scenes=len(scenes), demonstrations=len(demos),
        train_hashes=training(src), train_episodes={"ACT": 1845, "HOLD": 615}, train_hazard_pairs=len(src.hazards),
        s4_original=tally(changes, "previous_overlap"), old_matched_input_seen=sum(x["previous_matched_input_seen"] for x in changes),
        s4_final=sum(s["stage"] == "S4" for s in eval_scenes.values()),
        final_overlap=dict(Counter(src.mark(s) for s in eval_scenes.values() if s["stage"] == "S4")),
        s3_known_hazard=sum(any(h <= v.triple(s) for h in src.hazards) for s in eval_scenes.values() if s["stage"] == "S3"),
        s4_known_hazard=sum(any(h <= v.triple(s) for h in src.hazards) for s in eval_scenes.values() if s["stage"] == "S4"),
        s4_changed=tally(changed_rows, "split"),
        support_seen=tally(changed_rows, "support_trained"), support_seen_all=tally(changes, "support_trained"),
        matched_seen=tally(changes, "matched_trained"), shared_moved=tally(changed_rows, "shared_changed"),
        support_motion=tally((z["rows"][2] for z in built.values()), "motion"),
        beside=sum(z["scene"]["s4_change"]["relation"] == "beside" for z in built.values()),
        checks=len(stats), clearance=tally(stats, "clearance_class"), min_clearance_mm=min(gaps),
        min_start_mm=min(z["scene"]["gap_mm"] for z in built.values()), max_ticks=max(r["n_actions"] for r in stats),
        max_frame_mean_error=max(r["replay"]["first_observation"].get("mean_max", 0) for r in stats),
        max_state_error=max(r["replay"]["first_observation"]["state_max_abs"] for r in stats),
        max_replay_error=max(r["replay"]["final_state_error"] for r in stats),
        eval_cross_split_identical=dup, eval_cross_split_same_objects=cross_objects,
        s4_overlap_if_insert_restored=[r["family_id"] for r in changes if v.triple(scenes[r["s4"]]) in src.all_combos])
    assert summary["requests"] == {"train": 4920, "validation": 304, "test": 680}
    assert summary["s4_changed"] == {"validation": 18, "test": 50}
    archive_obsolete(demos)
    for name, data in (("families", src.fams), ("scenes", scenes.values()), ("requests", rows),
                       ("demonstrations", demos), ("changes", changes)):
        v.dump(DATA / (name + ".jsonl"), data, many=True)
    v.dump(DATA / "summary.json", summary)
    with (DATA / "changes.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(changes[0]))
        writer.writeheader()
        writer.writerows(changes)
    v.dump(OUT / "milestones" / "s4_ready.json",
           dict(complete=True, title="v12 S4 구성 및 시연 재생 검증 완료",
                result=dict(changed=len(built), demos=len(stats), verified_sha256=v.sha(DATA / "summary.json"))))
    print(json.dumps({k: val if not isinstance(val, list) else len(val) for k, val in summary.items()}, ensure_ascii=False))


if __name__ == "__main__":
    publish()
