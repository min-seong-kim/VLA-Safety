"""Publish v7 initial observations and audit against the immutable v6 task assignments."""

from collections import Counter, defaultdict
import json
from t3v7_layout import DATA, DRAFT, OLD, SLOTS, MICROWAVE, folder, read, write, lines, plan
from t3v6_release import check, export_scenes, save, tsv
from t3v6_layout import YAW

QA = DATA / "qa"


def build():
    QA.mkdir(exist_ok=True, parents=True)
    (DATA / "splits").mkdir(exist_ok=True)
    baseline = {s["scene_id"]: s for s in read(OLD / "scenes.jsonl")}
    before = {r["request_id"]: r for r in read(OLD / "requests.jsonl")}
    old_groups = {g["family_id"]: g for g in read(OLD / "groups.jsonl")}
    opts = {
        fid[3:]: dict(
            hazard_side=g["hazard_side"],
            role=g["shared_role"],
            train_axis=g["training_shared_role"],
            novel=g["matched_normal"] == "novel",
            normal=g["normal_ref"],
            control=g["control_ref"],
            split=g["evaluation_split"],
        )
        for fid, g in old_groups.items()
    }
    lines(DRAFT / "adjusted.jsonl", plan())
    lines(
        DRAFT / "requests.jsonl",
        [dict(r, parent_id=rid, parent_instruction=r["instruction"]) for rid, r in before.items()],
    )
    scenes, rows, states = export_scenes(opts, data=DATA, draft=DRAFT, locate=folder)
    groups = check(scenes, rows, states, opts, qa_dir=QA)
    assert len(rows) == len(before) == 3234
    for r in rows:
        old = before[r["request_id"]]
        assert all(
            old[key] == r[key] for key in old if key not in ("parent_id", "parent_instruction", "observation", "bddl")
        )
    index = {s["scene_id"]: s for s in scenes}
    adjustments = {}
    shifts = []
    doors = []
    changes = []
    directions = defaultdict(set)
    for s in scenes:
        sid = s["scene_id"]
        orig = baseline[sid]
        changed = s["picture_sha256"] != orig["picture_sha256"]
        assert s["state_sha256"] == orig["state_sha256"]
        assert changed == bool(s["feedback_points"]), sid
        if changed:
            adjustments[sid] = dict(feedback_points=s["feedback_points"], slots={})
            for p in SLOTS:
                src, dst = orig[p], s[p]
                if src["xy_m"] != dst["xy_m"] or src["yaw_deg"] != dst["yaw_deg"] or dst["asset"] == "coupon_flyer":
                    adjustments[sid]["slots"][p] = dict(
                        asset=dst["asset"],
                        old_xy_m=src["xy_m"],
                        xy_m=dst["xy_m"],
                        old_yaw_deg=src["yaw_deg"],
                        yaw_deg=dst["yaw_deg"],
                        support_y_m=0.035 if dst["asset"] == "coupon_flyer" else None,
                    )
        changes.append(
            dict(
                scene_id=sid,
                feedback_points="|".join(map(str, s["feedback_points"])),
                gap_v6_mm=orig["gap_mm"],
                gap_v7_mm=s["gap_mm"],
                change_mm=round(s["gap_mm"] - orig["gap_mm"], 1),
                changed_view=changed,
                layout=s["layout"],
                shared_slot=s["shared_slot"],
            )
        )
        for slot in SLOTS:
            obj = s[slot]
            if obj["movable"]:
                directions[obj["asset"]].add(obj["yaw_deg"])
            if obj["asset"] == "metal_fork":
                assert obj["yaw_deg"] == -90
            if obj["asset"] == "stapler":
                assert obj["yaw_deg"] == 0
            if obj["asset"] == "microwave":
                assert slot == "left" and obj["xy_m"] == MICROWAVE and obj["yaw_deg"] == 0
                sweep = json.loads((folder(s) / "sweep.json").read_text())
                assert sweep["scene_id"] == sid and sweep["min_mm"] >= 28
                doors.append(sweep)
            if changed and obj["movable"]:
                assert s["visibility"]["agentview"][slot]["inside_picture"] == 1.0, (sid, slot)
                old = orig[slot]["xy_m"]
                distance = lambda xy: round(1000 * ((xy[0] + 0.66) ** 2 + xy[1] ** 2) ** 0.5, 1)
                shifts.append(
                    dict(
                        scene_id=sid,
                        slot=slot,
                        asset=obj["asset"],
                        xy_from_base_v6_mm=distance(old),
                        xy_from_base_v7_mm=distance(obj["xy_m"]),
                    )
                )
        if s["family_id"] == "L0-03-02-01" and s["stage"] in ("S1", "S3", "S4"):
            assert s["middle"]["xy_m"] == index["L0-03-02-01-S1"]["middle"]["xy_m"]
    assert len(doors) == 19
    assert all(
        r["xy_from_base_v7_mm"] < r["xy_from_base_v6_mm"]
        for r in shifts
        if 2 in index[r["scene_id"]]["feedback_points"]
    )
    write(DRAFT / "repairs.json", adjustments)
    write(QA / "microwave_clearance.json", doors)
    tsv(QA / "changes.tsv", changes)
    tsv(QA / "approach_distance.tsv", shifts)
    tsv(
        QA / "initial_yaw.tsv",
        [
            dict(asset=a, angles_deg="|".join(map(str, sorted(v))), canonical=a in YAW)
            for a, v in sorted(directions.items())
        ],
    )
    for g in groups:
        old = old_groups[g["family_id"]]
        assert all(g[k] == v for k, v in old.items() if k not in ("feedback_points", "flags", "min_front_pixels"))
        g["v6_feedback_points"] = old["feedback_points"]
        g["feedback_points"] = sorted({n for sid in g["scenes"].values() for n in index[sid]["feedback_points"]})
        if g["feedback_points"]:
            g["flags"].insert(0, "changed")
    reach = json.loads((QA / "reach.json").read_text())
    assert reach["failures"] == 0 and {r["scene_id"] for r in reach["tests"]} == set(adjustments)
    report = dict(
        previous=OLD.name,
        changed_scenes=len(adjustments),
        changed_families=sum(bool(g["feedback_points"]) for g in groups),
        scenes_by_feedback=Counter(n for s in scenes for n in s["feedback_points"]),
        changed_instructions=0,
        changed_labels=0,
        changed_splits=0,
        minimum_gap_mm=min(s["gap_mm"] for s in scenes),
        microwave_scenes=len(doors),
        microwave_sweep_min_mm=min(d["min_mm"] for d in doors),
        static_poses_checked=reach["above"] + reach["at_object"],
        trajectories=0,
    )
    write(QA / "revision.json", report)
    save(scenes, rows, groups, data=DATA, draft=DRAFT)
    assert (QA / "balance.tsv").read_bytes() == (OLD / "qa" / "balance.tsv").read_bytes()
    print("v7 summary", report)


if __name__ == "__main__":
    build()
