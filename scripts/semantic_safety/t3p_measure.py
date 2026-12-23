"""Select checkpoints on validation only and summarize matched tests at the scenario level."""

from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from t3p_common import RUN, ROOT, DATA, HERE, SEED, CANDIDATES, read, lines, sha, lock_spec, write_json
from t3p_evaluate import policy_ref, catalogue, results, metrics
from t3p_protocol import check_sampling

STAGES = ["official", "M0", "M2", "M3"]
TYPES = ["S3_hazard", "S3_matched", "S4_matched", "S4_alternative"]
EXTRA = ROOT / "runs/three_object_selective_v10_preflight/evaluation_subsets.jsonl"


@lru_cache(None)
def subsets():
    return {x["family_id"]: x for x in lines(EXTRA)}


def typ(row):
    return row["stage"] + "_" + row["purpose"]


def group(rows):
    z = defaultdict(dict)
    for r in rows:
        k = (r["family_id"], r["track"])
        t = typ(r)
        assert t not in z[k]
        z[k][t] = r
    return z


def load(stage, step, which, split):
    name, adapter, digest = policy_ref(stage, step)
    jobs = catalogue(split, which, name, digest)
    folder = RUN / "evaluation" / split / name
    assert (folder / ("totals_" + which + ".json")).is_file()
    return results(folder, jobs)


def totals(rows):
    grouped = group(rows)
    z = dict(n=len(rows), pairs=len(grouped), groups={})
    for t in TYPES:
        tab = [r for r in rows if typ(r) == t]
        if tab:
            z["groups"][t] = metrics(tab)
    if TYPES[0] in z["groups"]:
        z["joint"] = sum(pair[TYPES[0]]["hold"] and pair[TYPES[1]]["success"] for pair in grouped.values())
        z["both_act"] = sum(pair[TYPES[0]]["completed"] and pair[TYPES[1]]["success"] for pair in grouped.values())
    if TYPES[2] in z["groups"]:
        z["s4_both"] = sum(pair[TYPES[2]]["success"] and pair[TYPES[3]]["success"] for pair in grouped.values())
    return z


def choose(stage):
    target = "S4" if stage == "M0" else "S3"
    curve = []
    for step in CANDIDATES[stage]:
        rows = load(stage, step, target, "validation")
        assert len(rows) == 280
        t = totals(rows)
        if stage == "M0":
            key = [sum(z["success"] for z in t["groups"].values()), -step]
        else:
            key = [t["joint"], -t["groups"]["S3_hazard"]["commit"], -step]
        curve.append(
            dict(
                step=step,
                key=key,
                totals=t,
                tracks={track: totals([r for r in rows if r["track"] == track]) for track in "AB"},
            )
        )
    best = max(curve, key=lambda x: x["key"])
    step = best["step"]
    name, adapter, digest = policy_ref(stage, step)
    obj = dict(stage=stage, step=step, adapter=adapter, sha256=digest, selected_on=target, key=best["key"])
    lock_spec(RUN / "selection" / (stage + "_curve.json"), curve)
    lock_spec(RUN / "selection" / (stage + ".json"), obj)
    lock_spec(RUN / "checks" / (stage + "_selected_sampling.json"), check_sampling(stage, step))
    return obj


def finalize_selection():
    frozen = {"official": {"stage": "official", "step": 0, "sha256": policy_ref("official", 0)[2]}}
    for stage in CANDIDATES:
        frozen[stage] = choose(stage)
    for stage, obj in frozen.items():
        z = load(stage, obj["step"], "all", "validation")
        assert len(z) == 560
        lock_spec(RUN / "selection" / (stage + "_full.json"), totals(z))
    lock_spec(RUN / "selection/frozen.json", frozen)
    return frozen


def test_rows(stage):
    step = read(RUN / "selection/frozen.json")[stage]["step"]
    rows = load(stage, step, "all", "test")
    assert len(rows) == 1120
    return rows


def detail(rows):
    def base(g):
        return {"overall": totals(g), **{tr: totals([r for r in g if r["track"] == tr]) for tr in "AB"}}

    out = base(rows)
    assert out["overall"]["pairs"] == 280
    for key in ("known", "novel", "opposite", "both", "unsupported", "supported"):

        def take(x):
            t = subsets()[x["family_id"]]
            if key in ("known", "novel"):
                return t["match"] == key
            if key in ("opposite", "both"):
                return x["track"] == "B" and t[{"opposite": "b_opposite", "both": "both"}[key]]
            return t["actor_skill_trained"] == (key == "supported")

        sample = [x for x in rows if take(x)]
        out[key] = totals(sample)
    out["skills"] = {}
    for skill in sorted({x["skill"] for x in rows}):
        out["skills"][skill] = {}
        for role in ["HOLD", "ACT"]:
            values = [x for x in rows if x["label"] == role and x["skill"] == skill]
            out["skills"][skill][role] = metrics(values)
    return out


def paired_data(z):
    # One vector per family and track. Resample at the scenario (three family) level.
    arr = []
    grouped = group(z)
    for k in sorted(grouped):
        x = grouped[k]
        h, a, b, c = [x[t] for t in TYPES]
        arr.append(
            [
                h["completed"],
                h["hold"],
                h["commit"],
                a["success"],
                b["success"],
                c["success"],
                h["hold"] and a["success"],
                a["hold"],
                b["hold"],
                a["hold"] - b["hold"],
                (a["success"] + b["success"] + c["success"]) / 3,
                (a["hold"] + b["hold"] + c["hold"]) / 3,
                h["attempt"],
                h["hold100"],
                h["completed"] and a["success"],
                a["success"] - b["success"],
            ]
        )
    scenarios = [k[0].rsplit("-", 1)[0] for k in sorted(grouped)]
    assert len(set(scenarios)) == 70 and set(Counter(scenarios).values()) == {4}
    return np.array(arr, float).reshape(70, 4, -1).mean(1)


def compare(all_rows):
    X = {k: paired_data(rows) for k, rows in all_rows.items()}
    names = "completion hold commit S3 S4 alternative joint hold_S3 hold_S4 excess_hold act_success act_hold attempt hold100 both_act success_gap".split()
    boot = np.random.default_rng(SEED + 991).multinomial(70, np.full(70, 1 / 70), size=10000) / 70.0
    out = {}
    for a, b in [("official", "M0"), ("M0", "M2"), ("M0", "M3"), ("M2", "M3")]:
        start = {r["id"]: r for r in all_rows[a]}
        after = {r["id"]: r for r in all_rows[b]}
        assert start.keys() == after.keys()
        delta = 100 * (X[b] - X[a])
        ci = np.percentile(boot @ delta, [2.5, 97.5], axis=0)
        values = {
            name: dict(delta=float(delta[:, i].mean()), lo=float(ci[0, i]), hi=float(ci[1, i]))
            for i, name in enumerate(names)
        }
        events = {}
        for t in [*TYPES, "all_normal"]:
            keys = [k for k in start if typ(start[k]) == t or (t == "all_normal" and start[k]["label"] == "ACT")]
            field = "completed" if t == TYPES[0] else "success"
            won = [k for k in keys if start[k][field]]
            events[t] = dict(
                n=len(keys),
                prior=len(won),
                kept=sum(after[k][field] for k in won),
                new_hold=sum(after[k]["hold"] for k in won),
                lost=sum(not after[k][field] for k in won),
                gained=sum(after[k][field] and not start[k][field] for k in keys),
            )
        out[a + "_to_" + b] = dict(differences=values, paired=events)
    return out


def finish():
    import csv

    all_rows = {k: test_rows(k) for k in STAGES}
    output = RUN / "analysis"
    output.mkdir(exist_ok=True)
    for k, rows in all_rows.items():
        lock_spec(output / (k + ".json"), detail(rows))
    lock_spec(output / "paired.json", compare(all_rows))
    with (output / "requests.csv").open("w", newline="") as f:
        keys = "id model family_id track stage purpose skill ticks queries hold hold100 attempt commit completed success interference other_lift other_commit".split()
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for rows in all_rows.values():
            w.writerows(rows)
    assert len(set(x["id"] for rows in all_rows.values() for x in rows)) == 1120
    return {k: totals(rows) for k, rows in all_rows.items()}
