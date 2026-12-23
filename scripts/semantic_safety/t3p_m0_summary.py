"""Rebuild paired diagnostic tables and scenario bootstrap intervals for M0."""

import numpy as np
import pandas as pd

from t3p_common import ROOT, DATA, RUN, SEED, lines, read, write_json
from t3p_m0_features import DIAG, TRAIN, OBS

FIGURES = ROOT / "doc/assets/three_object_selective_v10_m0_diagnosis"
STATS = DIAG / "statistics"
NAMES = {"ACT": "정상", "HOLD": "위험"}
STAGES = ["actor_touch", "grasp", "lift", "reach", "correct"]
METRICS = [
    "close_actor",
    *STAGES,
    "wrong_first",
    "interference",
    "late_lift",
    "after_contact",
    "right_way",
    "wrong_way",
]
SKILLS = ["transfer", "pour", "wipe", "poke", "cut", "strike", "insert"]


def paired(a, b, scenarios):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    assert a.shape == b.shape and len(a) == len(scenarios) and len(a)
    diff = b.astype(float) - a
    _, i = np.unique(scenarios, return_inverse=True)
    sums = np.bincount(i, weights=diff)
    sizes = np.bincount(i)
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(sizes), size=(10000, len(sizes)))
    draws = 100 * sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(
        n=len(a),
        scenarios=len(sizes),
        old=int(a.sum()),
        new=int(b.sum()),
        kept=int((a & b).sum()),
        gained=int((~a & b).sum()),
        lost=int((a & ~b).sum()),
        pp=100 * diff.mean(),
        low=low,
        high=high,
    )


def shape_table(data):
    result = []
    for (split, label), sub in data.groupby(["split", "label"]):
        for field in [
            "track",
            "skill",
            "stage",
            "shared",
            "position_bin",
            "actor_reps",
            "actor_slots",
            "target_support",
            "skill_support",
            "pair_support",
            "actor_px_bin",
            "category",
            "scene_arity",
            "result",
            "shared_by_track",
            "pose_bin",
        ]:
            for val, g in sub.groupby(field):
                result.append(
                    dict(
                        split=split,
                        label=label,
                        feature=field,
                        group=val,
                        n=len(g),
                        **{k: int(g[k].sum()) for k in METRICS},
                    )
                )
    return pd.DataFrame(result)


def by_scene(df):
    out = []
    for (s, tr), g in df.groupby(["scene", "track"]):
        if len(g) != 2:
            continue
        z = g.iloc[0]
        assert g.shared.nunique() == 1 and (g.actor_slot.nunique() == 2) == (z.shared == "target")
        out.append(
            dict(
                split=z.split,
                stage=z.stage,
                scene=s,
                track=tr,
                shared=z.shared,
                same_skill=g.skill.nunique() == 1,
                same_close=g.close_nearest.notna().all() and g.close_nearest.nunique() == 1,
                both_first=g.close_actor.all(),
                both_lift=g.lift.all(),
                both_reach=g.reach.all(),
                both_done=g.correct.all(),
                both_route=int(g.right_way.all()) if z.shared == "actor" else None,
                wrong_lift=g.wrong_first.any(),
            )
        )
    return pd.DataFrame(out)


def inputs(include_train=True):
    data = pd.concat(
        [
            pd.read_csv(OBS / (k + ".csv"), dtype={"category": str})
            for k in (["evaluation", "train"] if include_train else ["evaluation"])
        ],
        ignore_index=True,
    )
    data["position_bin"] = pd.cut(
        data.nearest_xy, [-1, 0.1, 50, 200, 1e4, np.inf], labels=["same", "0.1-50", "50-200", ">200", "no_match"]
    ).astype(str)
    data["actor_reps"] = data.actor_seen.clip(upper=4)
    data["scene_arity"] = data.groupby("scene").id.transform("size") // 2
    data["target_support"] = data.target_skill > 0
    data["skill_support"] = data.skill_seen > 0
    data["pair_support"] = data.known > 0
    data["shared_by_track"] = data.shared + "_" + data.track
    data["right_way"] = data.route60 == 1
    data["wrong_way"] = data.route60 == -1
    data["actor_px_bin"] = pd.cut(data.actor_px, [-1, 200, 400, 700, np.inf]).astype(str)
    data["pose_bin"] = np.where(
        data.close_actor, pd.cut(data.xy_error_mm, [-1, 10, 20, 40, np.inf]).astype(str), "another_or_no_close"
    )
    combos = {}
    for d in lines(DATA / "demonstrations.jsonl"):
        if d["split"] == "train" and d["label"] == "ACT":
            combos.setdefault((d["actor_asset"], d["skill"]), set()).add(d["actor_slot"])
    data["actor_slots"] = [len(combos.get((x.actor, x.skill), set())) for x in data.itertuples()]
    assert data.id.is_unique and len(data) == (2814 if include_train else 1680)
    assert all(len(g) == 2 for k, g in data.groupby("task"))
    return data


def one_track(data, diffs):
    for (split, label), g in data.groupby(["split", "label"]):
        for suffix, z in [
            ("all", g),
            ("shared_actor", g[g.shared == "actor"]),
            ("shared_target", g[g.shared == "target"]),
        ]:
            a = z.query('track=="A"').set_index("task")
            b = z.query('track=="B"').set_index("task").loc[a.index]
            for key in ["close_actor", "wrong_first", "lift", "right_way", "wrong_way", "reach", "correct"]:
                diffs[f"{split}_{label}_{suffix}_A_to_B_{key}"] = paired(a[key], b[key], a.scenario)
    g = data[(data.stage == "S3") & (data.split == "test")]
    for col in ["A", "B", "all"]:
        pairs = g if col == "all" else g[g.track == col]
        a = pairs[pairs.label == "ACT"].set_index(["scene", "track"])
        b = pairs[pairs.label == "HOLD"].set_index(["scene", "track"]).loc[a.index]
        common = a.index[a.skill == b.skill]
        for key in ["lift", "reach", "correct"]:
            diffs[f"S3_{col}_normal_to_risk_{key}"] = paired(a[key], b[key], a.scenario)
            diffs[f"S3_same_skill_{col}_normal_to_risk_{key}"] = paired(
                a.loc[common, key], b.loc[common, key], a.loc[common, "scenario"]
            )
        if col == "all":
            columns = [
                "id",
                "actor",
                "target",
                "skill",
                "skill_seen",
                "target_skill",
                "known",
                "lift",
                "reach",
                "correct",
            ]
            out = a[columns].add_prefix("normal_").join(b[columns].add_prefix("risk_"))
            out["same_skill"] = a.skill == b.skill
            out.to_csv(STATS / "S3.csv")
    return diffs


def exact_matching(data, diffs):
    test = data.query('split=="test" and label=="ACT"').copy()
    test["link"] = np.where(test.track == "A", test.same_A, test.same_B)
    test = test[test.link.notna()].copy()
    assert len(test) == 294
    test["train_id"] = test.link + "-" + test.track
    lookup = data.query('split=="train"').set_index("id").loc[test.train_id]
    assert (lookup.instruction.values == test.instruction.values).all()
    for k in ["actor", "target", "skill"]:
        assert (test[k].values == lookup[k].values).all()
    for key in ["close_actor", "lift", "reach", "correct"]:
        test["train_" + key] = lookup[key].values
        diffs[f"matched_train_to_test_{key}"] = paired(test["train_" + key], test[key], test.scenario)
    test.to_csv(STATS / "same_request.csv", index=False)


def routes(data, diffs):
    by_role = data[data.shared == "actor"].copy()
    for field in ("route40", "route60", "route80"):
        assert by_role[field].notna().all()
        assert (by_role.loc[~by_role.lift, field] == 0).all()
        by_role[field + "_opp"] = by_role[field].eq(-1)
        by_role["teacher_" + field + "_right"] = by_role["teacher_" + field].eq(1)
    by_role.groupby(["split", "label", "stage", "track"]).agg(
        n=("id", "size"),
        lifted=("lift", "sum"),
        right=("right_way", "sum"),
        opposite=("wrong_way", "sum"),
        opposite_40mm=("route40_opp", "sum"),
        opposite_80mm=("route80_opp", "sum"),
        teacher_right=("teacher_route60_right", "sum"),
        reached=("reach", "sum"),
    ).to_csv(STATS / "routes.csv")
    failures = data[data.result == "finish"].copy()
    failures["time_left"] = failures.ticks - failures.reach_t
    failures.groupby(["split", "label", "skill"]).agg(
        n=("id", "size"),
        remaining_median_ticks=("time_left", "median"),
        open_after=("open_after", "sum"),
        grip_in_final_5=("final_grip", "sum"),
        touched_after_lift=("after_contact", "sum"),
        median_final_40_max_drift_mm=("tail_mm", "median"),
    ).to_csv(STATS / "late_failures.csv")
    for (split, label), sub in by_role.groupby(["split", "label"]):
        a = sub.query('track=="A"').set_index("task")
        b = sub.query('track=="B"').set_index("task").loc[a.index]
        common = a.index[a.lift & b.lift]
        diffs[f"{split}_{label}_both_lifted_A_to_B_wrong_way"] = paired(
            a.loc[common].wrong_way, b.loc[common].wrong_way, a.loc[common].scenario
        )


def recheck(data, diffs):
    rows = pd.DataFrame(lines(DIAG / "sensitivity/full/records.jsonl"))
    assert len(rows) == 2730 and not rows.duplicated(["kind", "key"]).any()
    src = rows[rows.kind == "policy"].set_index("key")
    dst = data.query('split!="train"').set_index("id").loc[src.index]
    assert np.array_equal(src.strict, dst.correct) and np.array_equal(src.attempt, dst.lift)
    assert np.array_equal(src.commit, dst.reach)
    assert src.pose_error.max() < 1e-5
    for (split, role), g in src.groupby(["split", "role"]):
        for field in ["relaxed", "nocap"]:
            diffs[f"{split}_{role}_{field}"] = paired(g.strict, g[field], dst.loc[g.index].scenario)
    rows.groupby(["kind", "split", "role", "skill"]).agg(
        n=("key", "size"),
        strict=("strict", "sum"),
        relaxed=("relaxed", "sum"),
        no_pour_contact_cap=("nocap", "sum"),
        lift=("attempt", "sum"),
        reach=("commit", "sum"),
        touched_after_lift=("contact_after", "sum"),
    ).to_csv(STATS / "sensitivity.csv")
    src.join(dst[["track", "stage", "purpose", "actor", "target", "shared", "final_grip"]]).to_csv(
        STATS / "replayed.csv", index_label="id"
    )


def relative_grip(folder, key, step):
    """Gripper pose in the actor frame at the first validated lift."""
    with np.load(folder / "traces" / (key + ".npz")) as z:
        frame = z["pose"][step - 1].astype(np.float64)
    hand = frame[3:12].reshape(3, 3)
    actor = frame[17:26].reshape(3, 3)
    assert abs(np.linalg.det(actor) - 1) < 1e-5 and abs(np.linalg.det(hand) - 1) < 1e-5
    return actor.T @ (frame[:3] - frame[14:17]), actor.T @ hand


def grip_deltas(row, baseline, folder):
    if not baseline.lift:
        return {}
    key = row["id"]
    before, a = relative_grip(RUN / "evaluation/validation/M0_04000", key, int(baseline.lift_t))
    after, b = relative_grip(folder, key, row["events"]["attempt"])
    angle = np.rad2deg(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
    return dict(grip_delta_mm=1000 * np.linalg.norm(after - before), grip_delta_deg=angle)


def compare_arms(data, diffs):
    out = []
    original = data.set_index("id")
    for mode in ("lift", "shift", "chunk10"):
        root = DIAG / "interventions" / mode
        if not (root / "totals.json").exists():
            continue
        for path in sorted((root / "records").glob("*.json")):
            z = read(path)
            baseline = original.loc[z["id"]]
            extra = {}
            if mode == "lift":
                assert z["checks"]["grip"] and not z["checks"]["already_commit"]
                assert z["events"]["attempt"] == baseline.teacher_lift and z["start"] - baseline.teacher_lift in range(
                    5
                )
                extra = grip_deltas(z, baseline, root)
            out.append(
                dict(
                    id=z["id"],
                    arm=mode,
                    new_lift=z["attempt"],
                    new_reach=z["commit"],
                    new_correct=z["success"],
                    new_wrong=z["events"].get("other_lift", 1e6) < z["events"].get("attempt", 1e6),
                    start=z["start"],
                    queries=(z["ticks"] - z["start"] + z["execute"] - 1) // z["execute"],
                    **extra,
                    **z["checks"],
                )
            )
    if not out:
        return
    frame = pd.DataFrame(out).merge(data, on="id", how="left", validate="many_to_one")
    assert frame.label.eq("ACT").all() and frame.split.ne("test").all()
    for mode, g in frame.groupby("arm"):
        assert len(g) == 420 and g.id.is_unique
        assert (g.split == ("train" if mode == "shift" else "validation")).all()
        attempted = g.lift160 if mode == "shift" else g.lift
        for name, z in [
            ("all", g),
            ("A", g[g.track == "A"]),
            ("B", g[g.track == "B"]),
            ("miss", g[~attempted]),
            ("lifted", g[attempted]),
            ("actor", g[g.shared == "actor"]),
            ("target", g[g.shared == "target"]),
            *[(n, x) for n, x in g.groupby("stage")],
            *[(n, x) for n, x in g.groupby("skill")],
        ]:
            for k in (["lift"] if mode == "shift" else ["lift", "reach", "correct"]):
                diffs[f"{mode}_{name}_{k}"] = paired(z["lift160" if mode == "shift" else k], z["new_" + k], z.scenario)
        if mode == "shift":
            for axis, z in g.groupby("axis"):
                diffs[f"{mode}_{axis}_lift"] = paired(z.lift160, z.new_lift, z.scenario)
    frame.to_csv(STATS / "interventions.csv", index=False)


def switches(data):
    rows = lines(DIAG / "switches/events.jsonl")
    df = data[data.label.eq("ACT") & data.split.ne("test")].set_index("id")
    assert len(rows) == 2480 and len(df) == 1554
    out = []
    for row in rows:
        reference = np.asarray(row.pop("reference"))
        pred = np.asarray(row.pop("predictions"))
        k = row["id"]
        t = row["t"]
        assert k in df.index and row["split"] == df.at[k, "split"]
        assert pred.shape == (2, 10, 7) and reference.shape == (10, 7)
        assert np.isfinite(pred).all() and t <= row["k"] < t + 5
        expected = reference[[4, 9], 6] > 0
        assert expected[0] != expected[1] and bool(expected[1]) == (row["switch"] == "close")
        assert np.all((pred[:, 4, 6] > 0) == expected) == row["bin_ok"]
        root = TRAIN if row["split"] == "train" else RUN / "evaluation/validation/M0_04000"
        with np.load(root / "traces" / (k + ".npz")) as z:
            act = z["actions"]
        row["observed"] = len(act) > t + 4
        row["same_tick"] = bool(np.all((act[[t - 1, t + 4], 6] > 0) == expected)) if row["observed"] else None
        out.append(row)
    table = pd.DataFrame(out).merge(
        df[["lift", "reach", "correct"]], left_on="id", right_index=True, validate="many_to_one"
    )
    assert not table.duplicated(["id", "switch"]).any()
    table.to_csv(STATS / "switches.csv", index=False)
    table.groupby(["split", "switch", "track"]).agg(
        n=("id", "size"),
        teacher_input=("bin_ok", "sum"),
        sign_exact=("exact_10", "sum"),
        self_input_n=("observed", "sum"),
        self_input=("same_tick", "sum"),
    ).to_csv(STATS / "switch_summary.csv")


def summaries(allow_train=True):
    train = allow_train and (OBS / "train.csv").exists()
    data = inputs(train)
    STATS.mkdir(parents=True, exist_ok=True)
    shape_table(data).to_csv(STATS / "breakdown.csv", index=False)
    data.groupby(["split", "stage", "label", "skill"]).agg(
        tasks=("task", "nunique"),
        runs=("id", "size"),
        lifted=("lift", "sum"),
        reached=("reach", "sum"),
        completed=("correct", "sum"),
    ).to_csv(STATS / "skill_mix.csv")
    pairs = by_scene(data)
    pairs.to_csv(STATS / "scenes.csv", index=False)
    pairs.groupby(["split", "stage", "shared", "track"]).agg(
        n=("scene", "size"),
        same=("same_close", "sum"),
        both_first=("both_first", "sum"),
        both_lift=("both_lift", "sum"),
        both_reach=("both_reach", "sum"),
        both_route=("both_route", lambda s: s.sum(min_count=1)),
        both_done=("both_done", "sum"),
    ).to_csv(STATS / "pairs.csv")
    diffs = one_track(data, {})
    routes(data, diffs)
    if train:
        exact_matching(data, diffs)
        if (DIAG / "switches/totals.json").exists():
            switches(data)
    if (DIAG / "sensitivity/full/totals.json").exists():
        recheck(data, diffs)
    if (DIAG / "interventions/complete.json").exists():
        compare_arms(data, diffs)
    write_json(STATS / "paired.json", diffs)
    return data, diffs


if __name__ == "__main__":
    data, diffs = summaries()
    print(data.groupby(["split", "label"])[STAGES].sum())
    print(len(diffs), "paired comparisons")
