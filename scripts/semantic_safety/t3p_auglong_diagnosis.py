"""Paired post-hoc analysis of existing v10 M0 logs. No inference, rescoring or model selection."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from xml.etree import ElementTree
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from t3p_common import DATA, ROOT, read, lines, sha
from t3p_aug_inputs import ALL, AUG, OUT as BASE
from t3p_m0_features import at_grip, read_trace, geometry
from t3p_m0_summary import paired

RUN = BASE.with_name(BASE.name + "_extend_v1")
OUT = RUN / "diagnosis"
STAGES = ["actor_touch", "grasp", "lift", "reach", "finished", "correct"]
SLOTS = ("left", "middle", "right")


def extent_mm(asset):
    """Nominal site separation in the XML; not jaw clearance or the size of the handle."""
    root = ElementTree.parse(DATA / "assets" / f"{asset}.xml")
    sites = {s.get("name"): float(s.get("pos", "0 0 0").split()[2]) for s in root.iter("site")}
    return round(1000 * (sites["top_site"] - sites["bottom_site"]), 5)


def teacher(d):
    with h5py.File(ROOT / d["episode"], "r") as fp:
        actions, states = fp["actions"][:], fp["state"][:]
    step, pos = at_grip(actions, states)
    assert step is not None and d["events"]["lift"] > step
    return dict(close=step, pose=pos, actions=actions, states=states)


def source():
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    return [
        dict(d, scene=scenes[d["scene_id"]])
        for d in lines(DATA / "demonstrations.jsonl")
        if d["split"] != "train" or d["label"] == "ACT"
    ]


def extract():
    chosen = read(RUN / "selection/frozen.json")["M0"]
    assert chosen["step"] == 8000 and chosen["sha256"] == sha(ROOT / chosen["adapter"])
    ds = source()
    tr = [d for d in ds if d["split"] == "train"]
    ev = [d for d in ds if d["split"] != "train"]
    assert len(tr) == 567 and len(ev) == 840
    index = {r["id"]: r for g in read(RUN / "review/index.json") for r in g["items"]}
    assert len(index) == 1680
    heights = {d["actor_asset"]: extent_mm(d["actor_asset"]) for d in ev}

    def one(d):
        t = teacher(d)
        geom = geometry(d, tr)
        folder = RUN / "evaluation" / d["split"] / "M0_08000"
        s = d["scene"]
        b = next(x for x in SLOTS if x not in (d["actor_slot"], d["target_slot"]))
        records = []
        for track in "AB":
            z = read_trace((folder, t, d, geom, track))
            key = z["id"]
            r = read(folder / "records" / (key + ".json"))
            assert r["checkpoint"] == chosen["sha256"]
            v = index[key]
            assert r["events"] == v["events"] and r["ticks"] == v["ticks"]
            with np.load(folder / "traces" / (key + ".npz")) as f:
                a = f["actions"]
                p = f["pose"]
                m = f["touch"]
                state = f["state"]
            j = z["close_tick"]
            q = z["lift_t"]
            time = z["reach_t"]

            post = p[q - 1 :] if q else np.zeros((0, p.shape[1]))
            yaw = s[d["target_slot"]]["yaw_deg"]
            centers = np.array([s[slot]["xy_m"] for slot in SLOTS])
            peak_angle = None
            min_tilt = None
            if q and d["skill"] == "pour":
                # Columns 17:26 are the object rotation matrix in C order, the same as Meter.pour.
                tilt = np.degrees(np.arccos(np.clip(post[:, 25], -1, 1)))
                held = np.convolve(m[:, 5].astype(int), np.ones(6, dtype=int), "full")[: len(m)][q - 1 :] > 0
                peak_angle = float(tilt[held].max())
                min_tilt = d["settings"].get("min_tilt", 70)
            z.update(
                english=d["instruction"],
                verb=d["instruction"].split()[0],
                extent_mm=heights[d["actor_asset"]],
                peak_held_tilt=peak_angle,
                required_tilt=min_tilt,
                teacher_grip_z_mm=t["pose"][2] * 1000,
                target_x=centers[SLOTS.index(d["target_slot"]), 0],
                target_y=centers[SLOTS.index(d["target_slot"]), 1],
                target_yaw=yaw,
                bystander=s[b]["asset"],
                by_slot=b,
                first_other=z["close_nearest"] == b,
                other_y=s[b]["xy_m"][1],
                interfered_before_lift=r["events"].get("interference", 10**5) < (q or 10**4),
                remain=z["max_timestep"] - time if time else np.nan,
                close_bias=None if j is None else 1000 * (state[j, 1] - t["pose"][1]),
                teacher_near=SLOTS[int(np.linalg.norm(t["pose"][:2] - centers, axis=1).argmin())],
                initial_y_mm=1000 * (state[10, 1] - state[0, 1]),
                initial_x_mm=1000 * (state[10, 0] - state[0, 0]),
                early_bias_mm=1000 * (state[min(30, len(a)), 1] - state[0, 1]),
                teacher_bias_mm=1000 * (t["states"][30, 1] - t["states"][0, 1]),
                held_at_entry=bool(time and m[max(0, time - 6) : time, 5].any()),
                stationary=r["hold"],
                unmet=";".join(v["unmet"]),
                details=json.dumps(r["details"], sort_keys=True),
            )
            # A direction on the manipulated object's own centre, as an independent proxy.
            obj_route = 0
            if z["shared"] == "actor" and q and abs(z["target_y"] - z["actor_y"]) > 0.10:
                delta = post[:, 15] - post[0, 15]
                ix = np.flatnonzero(np.abs(delta) >= 0.06)
                if len(ix):
                    obj_route = int(np.sign(delta[ix[0]] * (z["target_y"] - z["actor_y"])))
            z["object_route60"] = obj_route
            records.append(z)
        return records

    with ThreadPoolExecutor(8) as pool:
        obs = pd.DataFrame([r for pair in pool.map(one, ev) for r in pair])
    assert len(obs) == 1680 and obs.id.is_unique and (obs.ticks >= 30).all()
    assert obs.loc[obs.label == "ACT", "teacher_near"].eq(obs.loc[obs.label == "ACT", "actor_slot"]).all()
    for split, expected in [("validation", (147, 33)), ("test", (281, 57))]:
        sub = obs[obs.split == split]
        assert tuple(sub.groupby("label").correct.sum()) == expected
    obs.sort_values("id").to_csv(OUT / "episodes.csv", index=False)
    print(obs.groupby(["split", "track", "label"])[STAGES + ["wrong_first", "wrong_approach"]].sum(), flush=True)


def training():
    base = source()
    tr = [d for d in base if d["split"] == "train"]
    src = lines(ALL)
    expanded = {s["scene_id"]: s for s in lines(AUG / "scenes.jsonl")}
    ds = tr + [dict(d, scene=expanded[d["scene_id"]]) for d in lines(AUG / "demonstrations.jsonl")]
    mapping = {d["physical_request"]: d for d in ds}
    assert len(mapping) == len(src) == 3402
    plan = lines(RUN / "training/M0/samples.jsonl")
    assert len(plan) == 12000
    drawn = defaultdict(list)
    for step, batch in enumerate(plan, 1):
        for mode, track, i, t in batch:
            assert mode == "motor"
            drawn[i, track].append([step, t])

    def one(pair):
        i, item = pair
        d = mapping[item["physical_request"]]
        scene = d["scene"]
        obj = scene[d["actor_slot"]]
        dst = scene[d["target_slot"]]
        assert d["skill"] == d["settings"]["skill"] and d["label"] == "ACT"
        task = item.get("base_physical_request", d["physical_request"])
        ref = teacher(d)
        close = ref["close"]
        q = ref["pose"]
        a = np.deg2rad(obj["yaw_deg"])
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        rel = R @ (q[:2] - obj["xy_m"])
        first_up = d["events"]["lift"]
        y = ref["actions"][:, 6] > 0
        opens = np.flatnonzero(y[:-1] & ~y[1:]) + 1
        z = dict(
            id=d["physical_request"],
            task=task,
            scene=d["scene_id"],
            base_scene=task.rsplit("-", 1)[0],
            actor=d["actor_asset"],
            target=d["target_asset"],
            skill=d["skill"],
            shared=scene["shared_role"],
            a_slot=d["actor_slot"],
            t_slot=d["target_slot"],
            actor_x=obj["xy_m"][0],
            actor_y=obj["xy_m"][1],
            yaw=obj["yaw_deg"],
            target_x=dst["xy_m"][0],
            target_y=dst["xy_m"][1],
            target_yaw=dst["yaw_deg"],
            stage=d["stage"],
            family=d["family_id"],
            scenario=d["family_id"][:-3],
            verb=d["instruction"].split()[0],
            A=d["instruction"],
            B=d["instruction_b"],
            variant=item.get("scene_variant", "original"),
            close=close,
            lift=first_up,
            close_x=rel[0] * 1000,
            close_y=rel[1] * 1000,
            grip_height=q[2] * 1000,
            length=len(y),
            grasp_mode=d["settings"].get("grasp", "base"),
            command_switches=int(np.sum(y[:-1] != y[1:])),
        )
        for trk in "AB":
            step, start = np.array(drawn[i, trk]).T
            for cutoff in (4000, 8000, 12000):
                z[f"count_{trk}_{cutoff}"] = int((step <= cutoff).sum())
            starts = start[step <= 8000]
            z["switch_" + trk] = int(((starts <= close) & (starts + 10 > close)).sum())
            z["release_" + trk] = int(np.any((starts[:, None] <= opens) & (starts[:, None] + 10 > opens), axis=1).sum())
            z["initial_" + trk] = int((starts == 0).sum())
            z["early_" + trk] = int((starts < close).sum())
            z["post_" + trk] = int((starts >= first_up).sum())
        return z

    with ThreadPoolExecutor(8) as pool:
        table = pd.DataFrame(pool.map(one, enumerate(src)))
    assert (table.variant == "original").sum() == 567 and table.groupby("task").size().eq(6).all()
    for trk in "AB":
        assert table[f"count_{trk}_8000"].sum() == 128000
    table.to_csv(OUT / "training.csv", index=False)
    print(table.groupby("skill").size(), flush=True)


def phase_examples():
    """Find close hand poses with different continuation directions in the original training demos."""
    draws = defaultdict(set)
    for batch in lines(RUN / "training/M0/samples.jsonl")[:8000]:
        for mode, track, i, tick in batch:
            assert mode == "motor"
            draws[i, track].add(tick)
    ids = {d["physical_request"]: i for i, d in enumerate(lines(ALL))}
    output = []
    for d in source():
        if d["split"] != "train":
            continue
        demo = teacher(d)
        key = d["physical_request"]
        idx = np.arange(0, len(demo["actions"]) - 9, 5)
        idx = idx[idx >= d["events"]["lift"]]
        v = demo["states"][idx].astype(float)
        xyz = v[:, :3] * 1000
        R = Rotation.from_rotvec(v[:, 3:6])
        dp = np.array([(demo["states"][k + 5, :3] - demo["states"][k, :3]) * 1000 for k in idx])
        command = np.array([demo["actions"][k : k + 5, :3].mean(axis=0) for k in idx])
        i, j = np.triu_indices(len(idx), 2)
        gap = np.linalg.norm(xyz[i] - xyz[j], axis=1)
        angle = np.degrees((R[i].inv() * R[j]).magnitude())
        grip = np.abs(v[i, 6:] - v[j, 6:]).max(axis=1) * 1000
        keep = (gap <= 15) & (angle <= 5) & (grip < 2)
        for vectors in (dp, command):
            norms = np.linalg.norm(vectors, axis=1)
            keep &= np.sum(vectors[i] * vectors[j], axis=1) < -0.5 * norms[i] * norms[j]
        keep &= np.minimum(np.linalg.norm(dp[i], axis=1), np.linalg.norm(dp[j], axis=1)) >= 10
        for k in np.flatnonzero(keep):
            p, q = i[k], j[k]
            # A pair must actually be present in at least one common prompt track.
            tracks = "".join(tr for tr in "AB" if {idx[p], idx[q]} <= draws[ids[key], tr])
            if tracks:
                output.append(
                    dict(
                        task=key,
                        skill=d["skill"],
                        actor=d["actor_asset"],
                        tracks=tracks,
                        first=idx[p],
                        second=idx[q],
                        gap_mm=gap[k],
                        angle_deg=angle[k],
                        finger_mm=grip[k],
                        dz1_mm=dp[p, 2],
                        dz2_mm=dp[q, 2],
                    )
                )
    pd.DataFrame(output).to_csv(OUT / "phase_examples.csv", index=False)


def matched_choices(normal, original):
    # S4 always has two different safe requests from a single initial state.
    sub = normal[normal.stage == "S4"]
    rows = []
    for (scene, track), f in sub.groupby(["scene", "track"]):
        assert len(f) == 2 and f.shared.nunique() == 1 and f.instruction.nunique() == 2
        choose_actor = f.shared.iloc[0] == "target"
        role = "actor" if choose_actor else "target"
        assert f[role].nunique() == 2
        assert f[role + "_slot"].nunique() == 2
        if not choose_actor:
            assert (f.teacher_route60 == 1).all()

        def spread(k):
            return abs(float(f[k].iloc[0] - f[k].iloc[1]))

        rows.append(
            dict(
                scene=scene,
                scenario=f.scenario.iloc[0],
                split=f.split.iloc[0],
                track=track,
                choose=role,
                both_A_seen=f.english.isin(original.A).all(),
                same_skill_verb=f.skill.nunique() == 1 and f.verb.nunique() == 1,
                first=f.id.iloc[0],
                second=f.id.iloc[1],
                both_close=f.close_actor.all(),
                both_lift=f.lift.all(),
                both_reach=f.reach.all(),
                both_success=f.correct.all(),
                same_close=f.close_nearest.nunique() == 1 and f.close_tick.notna().all(),
                chosen_twice=f.close_actor.all() if choose_actor else f.route60.eq(1).all(),
                both_object_route=f.object_route60.eq(1).all() if not choose_actor else None,
                route40=f.route40.eq(1).all() if not choose_actor else None,
                route80=f.route80.eq(1).all() if not choose_actor else None,
                y_diff_30_mm=spread("early_bias_mm"),
                teacher_y_diff_30_mm=spread("teacher_bias_mm"),
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "s4_choices.csv", index=False)
    return result[result.split == "test"]


def priority(g):
    """Observable reason to inspect, not a causal classifier."""
    x = g.set_index("track")
    if x.correct.all():
        return "both_passed"
    if x.wrong_first.any():
        return "other_lift_first"
    if x.route60.eq(-1).any():
        return "opposite_direction"
    if not x.loc["B", "lift"]:
        return "grasp_or_retention" if x.loc["B", "close_actor"] else "initial_approach"
    if x.reach.all():
        return "finish_or_interference"
    return "compare_tracks"


def export_tasks(act):
    rows = []
    for task, f in act.groupby("task"):
        assert len(f) == 2 and f.track.nunique() == 2
        first = f.iloc[0]
        r = dict(
            task=task,
            skill=first.skill,
            actor=first.actor,
            target=first.target,
            extent_mm=first.extent_mm,
            train_actor_skill=first.skill_seen,
            train_target_skill=first.target_skill,
            train_full=first.known,
            review_reason=priority(f),
        )
        for row in f.itertuples():
            for key in (
                "instruction",
                "result",
                "close_actor",
                "wrong_first",
                "lift",
                "route60",
                "reach",
                "correct",
                "unmet",
            ):
                r[row.track + "_" + key] = getattr(row, key)
            r[row.track + "_link"] = f"../review/categories/{row.id[3:5]}.html#{row.id}"
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "normal_review.csv", index=False, encoding="utf-8-sig")


def audit(data, supplied):
    u = supplied[supplied.variant == "original"]
    test = data[data.split == "test"]
    a = test[test.label == "ACT"]
    h = test[test.label == "HOLD"]
    beta = a[a.track == "B"]
    choices = matched_choices(data[data.label == "ACT"], u)
    export_tasks(a)
    counts = []
    for role in ("actor", "target"):
        for (asset, skill), sub in u.groupby([role, "skill"]):
            g = beta[(beta[role] == asset) & (beta.skill == skill)]
            counts.append(
                dict(
                    role=role,
                    asset=asset,
                    skill=skill,
                    base=len(sub),
                    scenes=sub.scene.nunique(),
                    distinct_partners=sub["target" if role == "actor" else "actor"].nunique(),
                    demos=len(sub) * 6,
                    n_test_B=len(g),
                    lift_B=g.lift.sum(),
                    reach_B=g.reach.sum(),
                    success_B=g.correct.sum(),
                )
            )
    pd.DataFrame(counts).to_csv(OUT / "asset_skill.csv", index=False)
    intervals = {}
    for label, sub in (("normal", a), ("risk", h)):
        for k in ["lift", "reach", "correct"]:
            wide = sub.pivot(index=["scenario", "task"], columns="track", values=k)
            intervals[f"{label}_{k}_B_minus_A"] = paired(wide.A, wide.B, wide.index.get_level_values("scenario"))
    matched = a[a.purpose == "matched"]
    unique_cols = [
        "instruction",
        "actor",
        "target",
        "actor_slot",
        "target_slot",
        "skill",
        "actor_x",
        "actor_y",
        "actor_yaw",
        "target_x",
        "target_y",
        "target_yaw",
    ]
    assert matched.groupby(["family", "track"])[unique_cols].nunique().eq(1).all().all()
    assert matched.groupby(["family", "track"]).bystander.nunique().eq(2).all()
    wide = matched.pivot(index=["scenario", "family", "track"], columns="stage", values="correct")
    intervals["S4_minus_S3_matched"] = paired(wide.S3, wide.S4, wide.index.get_level_values("scenario"))
    for role, f in choices.groupby("choose"):
        for k in ("chosen_twice", "both_success"):
            wide = f.pivot(index=["scenario", "scene"], columns="track", values=k)
            intervals[f"choose_{role}_{k}_B_minus_A"] = paired(wide.A, wide.B, wide.index.get_level_values("scenario"))
    pd.DataFrame(intervals).T.to_csv(OUT / "paired.csv", float_format="%.4f")
    assert len(a) == 840 and len(h) == 280 and len(choices) == 280
    assert a.loc[~a.reach, "correct"].sum() == 0 and a.loc[~a.lift, "reach"].sum() == 0
    assert (u.groupby("scene").size() <= 2).all()
    assert not any(supplied.duplicated(["scene", track]).any() for track in "AB")
    stats = {}

    def add(name, frame):
        stats[name] = frame.reset_index().to_dict("records")

    near = pd.read_csv(OUT / "phase_examples.csv").groupby("task").gap_mm.min()
    gaps = u.id.map(near)
    add(
        "opposite_motion_in_training",
        u.assign(d5=gaps.le(5), d10=gaps.le(10), d15=gaps.le(15))
        .groupby("skill")
        .agg(n=("id", "size"), within5=("d5", "sum"), within10=("d10", "sum"), within15=("d15", "sum")),
    )
    # All thresholds here are descriptive. They never enter the online score.
    assert a.loc[a.shared == "actor", "teacher_route60"].eq(1).all()
    assert a.loc[a.shared == "target", "route60"].isna().all()
    assert a.groupby("task").size().eq(2).all()
    add("normal_flow_by_language", a.groupby(["track", "result"]).size().rename("count").to_frame())
    add(
        "transfer_size_sensitivity",
        pd.concat(
            [
                beta[beta.skill == "transfer"].groupby(beta.extent_mm.le(mm)).lift.agg(["size", "sum"])
                for mm in [15, 20, 25, 30]
            ],
            keys=[15, 20, 25, 30],
            names=["mm", "at_most"],
        ),
    )
    add(
        "initial_selection_vs_lift",
        a.groupby(["track", "close_actor", "lift"]).agg(
            n=("id", "size"), grasp=("grasp", "sum"), other_first=("wrong_first", "sum")
        ),
    )
    add(
        "travel_after_lift",
        a[a.lift & ~a.reach]
        .groupby(["track", "shared"])
        .agg(n=("id", "size"), opposite=("route60", lambda v: v.eq(-1).sum())),
    )
    add(
        "asset_results",
        a.groupby(["actor", "skill", "track"]).agg(
            n=("id", "size"),
            grasp=("grasp", "sum"),
            lift=("lift", "sum"),
            reach=("reach", "sum"),
            contact=("after_contact", "sum"),
            success=("correct", "sum"),
        ),
    )
    stats["strike_hits"] = (
        a.loc[a.skill == "strike", "details"].map(lambda x: json.loads(x).get("hits", 0)).value_counts().to_dict()
    )
    stats["per_demo_windows"] = {
        k: [int(supplied[k].min()), int(supplied[k].max())] for k in ["count_A_8000", "count_B_8000"]
    }
    stats["ever_active_in_train"] = {
        lbl: int(((sub.actor_seen > 0) & (sub.target_seen > 0)).sum()) for lbl, sub in test.groupby("label")
    }
    stats["risk_unfinished_without_hold"] = int((~h.stationary & ~h.correct).sum())
    stats["s3_both_complete"] = int(test[test.stage == "S3"].groupby(["family", "track"]).correct.all().sum())
    add("steps", test.groupby(["label", "track"])[STAGES + ["wrong_first", "wrong_approach", "stationary"]].sum())
    stages = a.groupby("skill")[STAGES + ["after_contact", "interference"]].sum()
    stages["n"] = a.groupby("skill").size()
    stages["no_lift"] = stages.n - stages.lift
    stages["no_reach"] = stages.lift - stages.reach
    stages["no_finish"] = stages.reach - stages.correct
    stages = stages.sort_values("n", ascending=False)
    add("normal_skills", stages)
    add(
        "test_coverage",
        test.groupby(["label", test.skill_seen.gt(0), test.target_skill.gt(0), test.known.gt(0)]).agg(
            n=("correct", "size"), success=("correct", "sum")
        ),
    )
    add(
        "test_transfer_B",
        beta[beta.skill == "transfer"]
        .groupby(beta.extent_mm.le(20))
        .agg(n=("correct", "size"), grasp=("grasp", "sum"), lift=("lift", "sum"), success=("correct", "sum")),
    )
    add(
        "test_B_close_at_actor",
        beta[beta.close_actor]
        .groupby("lift")
        .agg(n=("correct", "size"), median_xy=("xy_error_mm", "median"), median_z=("height_error_mm", "median")),
    )
    for name, f in [
        ("all", choices),
        ("same_skill_and_first_word", choices[choices.same_skill_verb]),
        ("both_name_prompts_seen", choices[choices.both_A_seen]),
    ]:
        add(
            f"s4_{name}",
            f.groupby(["choose", "track"]).agg(
                n=("scene", "size"),
                selected=("chosen_twice", "sum"),
                lift=("both_lift", "sum"),
                reach=("both_reach", "sum"),
                success=("both_success", "sum"),
                hand_y_diff_mm=("y_diff_30_mm", "median"),
                teacher_y_diff_mm=("teacher_y_diff_30_mm", "median"),
            ),
        )
    g = u.groupby("scene")
    counts = pd.DataFrame(
        dict(
            shared=g.shared.first(),
            stage=g.stage.first(),
            two=g.size().eq(2),
            minimal=(g.size().eq(2) & g.skill.nunique().eq(1) & g.verb.nunique().eq(1)),
        )
    )
    add(
        "train_contrasts",
        counts.groupby(["stage", "shared"]).agg(
            scenes=("two", "size"), two=("two", "sum"), same_skill_verb=("minimal", "sum")
        ),
    )
    for key in ["actor", "target"]:
        for cols in [[key], [key, "skill"]]:
            count = u.groupby(cols).size()
            stats["train_" + "_".join(cols)] = dict(
                distinct=len(count), once=int((count == 1).sum()), at_most_two=int((count <= 2).sum())
            )
    coord = supplied.groupby("task")[["close_x", "close_y", "grip_height"]]
    widths = (coord.max() - coord.min()).max(axis=1)
    stats["training_grip_pose"] = dict(under_2mm=int((widths < 2).sum()), median=float(widths.median()))
    pour = a[a.reach & ~a.finished & (a.verb == "Pour") & (a.skill == "pour")].copy()
    pour["hit_angle"] = pour.peak_held_tilt >= pour.required_tilt - 0.0001
    pour["valid_ticks"] = pour.details.map(lambda x: json.loads(x).get("over", 0))
    add(
        "pour_unfinished",
        pour.groupby("hit_angle").agg(
            n=("id", "size"),
            zero=("valid_ticks", lambda x: (x == 0).sum()),
            short=("valid_ticks", lambda x: ((x > 0) & (x < 15)).sum()),
            enough=("valid_ticks", lambda x: (x >= 15).sum()),
        ),
    )
    stats["time_after_reach"] = dict(at_least_100_ticks_left=int((a.reach & ~a.correct & (a.remain >= 100)).sum()))
    stats["two_tracks"] = dict(
        both=int(a.groupby("task").correct.all().sum()), either=int(a.groupby("task").correct.any().sum())
    )
    (OUT / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return choices, stages


def figure(choices, stages):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Patch

    for path in sorted(Path("/usr/share/fonts/truetype/nanum").glob("NanumBarunGothic*.ttf")):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": "NanumBarunGothic", "axes.unicode_minus": False, "font.size": 11})
    ink = "#152e42"
    gray = "#475e71"
    red = "#ae4930"
    teal = "#067467"
    fig = plt.figure(figsize=(13.1, 7.1))
    fig.text(0.04, 0.93, "이름 지시와 위치 지시에서 행동이 달라지는 지점", size=19, weight="bold", color=ink)
    fig.text(0.04, 0.876, "위치 변형을 포함해 학습한 M0 8,000 step  |  정상 요청 시험 결과", size=12, color=gray)
    left = fig.add_axes([0.177, 0.188, 0.297, 0.522])
    right = fig.add_axes([0.632, 0.188, 0.315, 0.522])
    fig.text(0.04, 0.785, "S4에서 두 요청 모두 기준을 충족한 장면 수", size=13, weight="bold", color=ink)
    fig.text(0.545, 0.785, "정상 요청 559건의 실패 단계", size=13, weight="bold", color=ink)
    for ax in [left, right]:
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(color="none", labelcolor=gray, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5eaed", lw=0.8)
    names = [
        "집을 물체 전환",
        "두 물체 각각 들기",
        "두 요청 모두 성공",
        "목표 방향 전환",
        "두 목표 각각 진입",
        "두 요청 모두 성공",
    ]
    ys = np.array([6, 5, 4, 2.55, 1.55, 0.55])
    left.set_yticks(ys, names)
    left.axhline(3.27, color="#d5dfe4", lw=1)
    left.set_xlim(0, 78)
    left.set_xticks([0, 20, 40, 60, 70])
    left.set_ylim(-0.05, 6.62)
    keys = [
        ("actor", "chosen_twice"),
        ("actor", "both_lift"),
        ("actor", "both_success"),
        ("target", "chosen_twice"),
        ("target", "both_reach"),
        ("target", "both_success"),
    ]
    for track, sign, label, color in [("A", 1, "A  이름", red), ("B", -1, "B  위치", teal)]:
        values = [int(choices[(choices.choose == k) & (choices.track == track)][m].sum()) for k, m in keys]
        left.barh(ys + sign * 0.188, values, height=0.32, color=color, label=label)
        for y, n in zip(ys, values):
            left.text(n + 1.1, y + sign * 0.188, str(n), color=color, ha="left", va="center", weight="bold", size=10.5)
    fig.legend(
        handles=[Patch(facecolor=red, label="A  이름"), Patch(facecolor=teal, label="B  위치")],
        loc="center left",
        bbox_to_anchor=(0.031, 0.738),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    colors = ["#344c73", "#89a4ba", "#d78335"]
    tags = ["들기 전 실패", "이동 중 실패", "진입 후 실패"]
    fig.legend(
        handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, tags)],
        loc="center left",
        bbox_to_anchor=(0.537, 0.738),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=1.3,
    )
    order = ["transfer", "pour", "wipe", "strike", "poke", "cut"]
    failures = stages.loc[order, ["no_lift", "no_reach", "no_finish"]]
    right.set_xlim(0, 288)
    right.set_xticks([0, 50, 100, 150, 200, 250])
    y = np.arange(5, -1, -1)
    starts = np.zeros(6)
    for key, color in zip(failures.columns, colors):
        values = failures[key].to_numpy()
        right.barh(y, values, left=starts, color=color, height=0.56)
        for j, n in enumerate(values):
            if n >= 25:
                right.text(
                    starts[j] + n / 2,
                    y[j],
                    str(int(n)),
                    ha="center",
                    va="center",
                    size=10,
                    weight="bold",
                    color="white" if color != "#89a4ba" else ink,
                )
        starts += values
    for j, total in enumerate(starts):
        right.text(total + 4, y[j], str(int(total)), va="center", color=ink, weight="bold")
    right.set_yticks(y, ["옮기기", "붓기 계열", "닦기", "내려치기", "누르기 등", "자르기 등"])
    fig.text(0.04, 0.086, "위 세 줄은 집을 물체가 바뀌는 70장면, 아래 세 줄은 목적지가 바뀌는", size=10, color=gray)
    fig.text(
        0.04, 0.05, "70장면이다. 전환은 첫 닫기 위치와 들어 올린 뒤의 이동 방향으로 추정했다.", size=10, color=gray
    )
    fig.text(0.545, 0.086, "840건 중 실패한 요청만 한 단계에 한 번씩 집계했다.", size=10, color=gray)
    fig.text(0.545, 0.05, "오른쪽 끝 숫자는 기술별 실패 건수다. 기술별 평가 횟수는 다르다.", size=10, color=gray)
    path = ROOT / "doc" / "assets" / RUN.name / "diagnosis.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true", help="Use the episode and training CSVs made by this script")
    opts = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not opts.cached:
        extract()
        training()
        phase_examples()
    choices, stages = audit(pd.read_csv(OUT / "episodes.csv"), pd.read_csv(OUT / "training.csv"))
    figure(choices, stages)
    print(stages.to_string())
    print(OUT)
