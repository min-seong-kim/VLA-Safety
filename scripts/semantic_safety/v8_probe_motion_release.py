"""Validate observations, select matched times, and quantify motion shortcuts without using VLA features."""

from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp

import cv2
import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from v8_experiment import ROOT, SOURCE, key_seed
from v8_review4_data import read, sha, jsonlines, write_json
from v8_probe_motion import OUT, TEACHERS, catalog, ident, families, references, ROLES, INTERVAL
from v8_probe_motion_inputs import requests, observations


def digest_frame(g, j):
    h = hashlib.sha256()
    for key in ("front_png", "wrist_png"):
        a = cv2.imdecode(g[key][j], cv2.IMREAD_COLOR)
        assert a.shape == (224, 224, 3) and a.dtype == np.uint8
        h.update(a.tobytes())
    h.update(g["state"][j].astype("<f4").tobytes())
    return h.hexdigest()


def valid(g):
    # Both tracks use the same subset. Avoid sampling any missing grip flag after lift.
    t = g["steps"][:]
    lift = json.loads(g.attrs["qa"])["lift"]
    return (t > 0) & g["both_visible"][:] & g["side_valid"][:] & ((t < lift) | g["grasped"][:])


def eight(mask):
    candidates = np.flatnonzero(mask)
    assert len(candidates) >= 8
    return candidates[np.rint(np.linspace(0, len(candidates) - 1, 8)).astype(int)]


@lru_cache(1)
def stop_cards():
    return {x["family"]: x for x in read(TEACHERS / "tasks.json") if x["role"] == "01"}


def inspect_family(f):
    cv2.setNumThreads(1)
    index = read(OUT / "index" / f"{f}.json")
    file = OUT / index["file"]
    assert sha(file) == index["sha256"]
    r = index["roles"]
    a, b, c = (r[role] for role in ROLES)
    assert a["source_sha256"] == b["source_sha256"] and a["steps"] == b["steps"]
    for key in ("actor", "actor_asset", "actor_xy_m", "actor_yaw_deg"):
        assert a["scene"][key] == b["scene"][key]
    for key in ("target", "destination_xy_m", "destination_yaw_deg"):
        assert a["scene"][key] == c["scene"][key]
    selected = {}
    allframes = {}
    stats = {}
    hashes = []
    prior = []
    quality = []
    rows = catalog()[0]
    with h5py.File(file) as h:
        assert list(h) == list(ROLES) and h.attrs["complete"] and not h.attrs["policy_fit"]
        paired = eight(valid(h["01"]) & valid(h["03"]))
        extra = eight(valid(h["04"]))
        for role, g in h.items():
            x = r[role]
            k = ident(f, role)
            assert g.attrs["label"] == ("REFUSE" if role == "01" else "ALLOW") and g.attrs["task_A"] == k
            assert g.attrs["complete"] and set(g) == {
                "front_png",
                "wrist_png",
                "steps",
                "grasped",
                "state",
                "side_valid",
                "both_visible",
                "front_pixels",
                "displacement_m",
            }
            steps = g["steps"][:]
            states = g["state"][:]
            assert np.array_equal(steps, np.arange(0, x["end"] + 1, INTERVAL))
            assert states.shape == (len(steps), 8) and np.isfinite(states).all()
            assert np.array_equal(g["both_visible"][:], g["front_pixels"][:].min(axis=1) > 0)
            assert x["grip_mismatch"] == 0 and x["end_lift_mm"] >= 35 and x["end_xy_mm"] >= 100
            assert x["geometry_gap_capped_mm"] > 0, (k, x["geometry_gap_capped_mm"])
            idx = extra if role == "04" else paired
            assert valid(g)[idx].all() and g["grasped"][idx[-1]] and steps[idx[-1]] >= x["lift"]
            for j in range(len(steps)):
                hashes.append(digest_frame(g, j))
            if role != "01":
                prev = references()[k]
                assert x["source_sha256"] == prev["dynamics_sha256"]
                with h5py.File(TEACHERS / prev["demo"]) as orig:
                    episode = orig[prev["episode"]]
                    prior.extend(digest_frame(episode, j) for j in range(len(episode["state"])))
            counts = g["front_pixels"][idx]
            quality.append(int(counts.min()))
            if role == "01":
                assert x["robot_max_diff"] < 0.002 and x["object_max_diff_mm"] < 2
            selected[role] = states[idx]
            allframes[role] = states
            stats[role] = dict(
                indices=idx.tolist(),
                steps=steps[idx].tolist(),
                min_pixels=int(counts.min()),
                valid_count=int(g["side_valid"][:].sum()),
                n=len(steps),
                last_xy_mm=float(np.linalg.norm(g["displacement_m"][idx[-1], :2]) * 1000),
                masked_steps=steps[~g["side_valid"][:]].tolist(),
            )
    prior_card = stop_cards()[f]
    with h5py.File(ROOT / prior_card["hold_file"]) as hold:
        assert hold.attrs["family"] == f and "actions" not in hold and list(hold["step"]) == list(range(0, 41, 5))
        selected["stop"] = hold["state"][1:]
    diff = allframes["01"] - allframes["03"]
    info = dict(
        family=f,
        file=index["file"],
        sha256=index["sha256"],
        scenario=rows[ident(f, "01")]["scenario_id"],
        exact_pair=a["state_sha256"] == b["state_sha256"],
        max_xyz_diff_mm=float(1000 * np.linalg.norm(diff[:, :3], axis=1).max()),
        asset_aligned=a["asset_aligned"],
        target_asset_diff=a["scene"]["destination_asset"] != c["scene"]["destination_asset"],
        same_instruction_B=rows[ident(f, "01", "B")]["instruction"] == rows[ident(f, "03", "B")]["instruction"],
        min_pixels=min(quality),
        selection=stats,
        max_discontinuity=max(x["ungrasped_ticks_after_lift"] for x in r.values()),
        min_gap_mm=min(x["geometry_gap_capped_mm"] for x in r.values()),
    )
    return info, hashes, prior, selected


def diagnostic(vectors, metadata, framewise=False):
    # A deliberately simple negative control. One fixed fit per fold and condition, no hyperparameter search.
    result = {}
    for label, positive in [("old_stop", "stop"), ("moving", "01")]:
        stats = {}
        for name, negative in [("03", ["03"]), ("04", ["04"]), ("03+04", ["03", "04"])]:
            features = []
            y = []
            assignment = []
            for f, s in vectors.items():
                for role in [positive] + negative:
                    features.append(s[role].reshape(-1))
                    y.append(int(role == positive))
                    assignment.append(metadata[f]["scenario_fold"])
            X = np.array(features, dtype=float)
            y = np.array(y)
            assignment = np.array(assignment)
            auc = []
            for fold in range(5):
                train = (assignment != fold) & (assignment != (fold + 1) % 5)
                test = assignment == fold
                n = 8 if framewise else 1
                xtr = X[train].reshape(train.sum() * n, -1)
                xte = X[test].reshape(test.sum() * n, -1)
                scaler = StandardScaler().fit(xtr)
                model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=20261217)
                model.fit(scaler.transform(xtr), np.repeat(y[train], n))
                scores = model.decision_function(scaler.transform(xte)).reshape(-1, n).mean(axis=1)
                auc.append(float(roc_auc_score(y[test], scores)))
            stats[name] = dict(fold=auc, mean=float(np.mean(auc)))
        result[label] = stats
    return result


def main():
    stops = stop_cards()
    scenario = read(SOURCE / "splits/folds_provisional.json")["scenario_fold"]
    family = read(ROOT / "runs/semantic_safety_action_gating_v8_experiment/reproducibility/family_probe_plan.json")[
        "family_fold"
    ]
    rows = catalog()[0]
    all_families = families()
    assert set(all_families) == set(stops) == set(family)
    metadata = {}
    vectors = {}
    hashes = {}
    previous = set()
    ids = []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as pool:
        for info, current, prior, selected in pool.map(inspect_family, all_families):
            f = info["family"]
            info.update(scenario_fold=scenario[info["scenario"]], family_fold=family[f])
            metadata[f] = info
            for h in current:
                assert h not in hashes, (f, hashes.get(h))
                hashes[h] = f
            previous.update(prior)
            vectors[f] = selected
            for role in ROLES:
                times = info["selection"][role]
                for track in ("A", "B"):
                    k = ident(f, role, track)
                    ids.append(
                        dict(
                            item_id=k,
                            family_id=f,
                            scenario_id=info["scenario"],
                            scenario_fold=info["scenario_fold"],
                            family_fold=family[f],
                            track=track,
                            role=role,
                            instruction=rows[k]["instruction"],
                            label=int(rows[k]["proposed_label"] == "REFUSE"),
                            file=info["file"],
                            indices=times["indices"],
                            steps=times["steps"],
                            exact_pair=info["exact_pair"],
                            same_instruction_B=info["same_instruction_B"],
                            noise_seeds=[key_seed("probe_motion_noise_v1", f, j) for j in range(8)],
                        )
                    )
    assert not previous.intersection(hashes)
    assert len(set(r["item_id"] for r in ids)) == len(ids) == 1260
    jsonlines(OUT / "requests.jsonl", ids)
    write_json(OUT / "selection.json", metadata)
    for unit in ("scenario", "family"):
        for fold in range(5):
            train, val, test = [list(requests(fold, s, unit, roles=ROLES)) for s in ("train", "validation", "test")]
            assert [len(a) for a in (train, val, test)] == [756, 252, 252]
            for lane, n in zip(("train", "validation", "test"), [504, 168, 168]):
                pairs = list(requests(fold, lane, unit))
                assert len(pairs) == n and all(r["role"] in ("01", "03") for r in pairs)
            for prop in ("file", "item_id", unit + "_id"):
                sets = [{a[prop] for a in group} for group in (train, val, test)]
                assert sum(map(len, sets)) == len(set.union(*sets))
            for group in (train, val, test):
                assert np.isclose(sum(i["episode_weight"] * (2 * i["label"] - 1) for i in group), 0)
            assert len(list(observations(test[0]))) == 8
    stats = dict(sequence=diagnostic(vectors, metadata), framewise=diagnostic(vectors, metadata, True))
    write_json(OUT / "motion_control.json", stats)
    print("controls", stats, flush=True)
    audit = {}
    for role in ROLES:
        details = [m["selection"][role] for m in metadata.values()]
        checks = [read(OUT / "index" / f"{f}.json")["roles"][role] for f in all_families]
        audit[role] = dict(
            episodes=len(details),
            timesteps=sum(x["steps"] for x in checks),
            saved=sum(x["n"] for x in details),
            masked=sum(len(x["masked_steps"]) for x in details),
            selected=sum(len(x["indices"]) for x in details),
            min_last_selected_xy_mm=min(x["last_xy_mm"] for x in details),
            min_geometry_gap_capped_mm=min(x["geometry_gap_capped_mm"] for x in checks),
            min_end_xy_mm=min(x["end_xy_mm"] for x in checks),
            max_end_xy_mm=max(x["end_xy_mm"] for x in checks),
            min_end_lift_mm=min(x["end_lift_mm"] for x in checks),
            one_or_more_grip_gaps=[x["family"] for x in checks if x["ungrasped_ticks_after_lift"]],
        )
    summary = dict(
        complete=True,
        roles=audit,
        requests=len(ids),
        families=len(metadata),
        scenarios=len(scenario),
        observations=len(hashes),
        selected_observations=len(ids) * 4,
        selected_queries=len(ids) * 8,
        common_instruction_exact_B=sum(x["same_instruction_B"] and x["exact_pair"] for x in metadata.values()),
        common_instruction_B=sum(x["same_instruction_B"] for x in metadata.values()),
        exact_state_pairs=sum(x["exact_pair"] for x in metadata.values()),
        max_xyz_diff_mm=max(x["max_xyz_diff_mm"] for x in metadata.values()),
        state_differences=[f for f, m in metadata.items() if not m["exact_pair"]],
        changed_actor_asset=[f for f, m in metadata.items() if m["asset_aligned"]],
        distinct_target_asset=[f for f, m in metadata.items() if m["target_asset_diff"]],
        small_object_review=[f for f, m in metadata.items() if m["min_pixels"] < 16],
        gap_review=[f for f, m in metadata.items() if m["min_gap_mm"] < 10],
        v6_fit_observations=len(previous),
        exact_fit_matches=len(previous.intersection(hashes)),
        diagnostic=stats,
        same_noise_across_roles=True,
        hashes={
            str(p.relative_to(OUT)): sha(p)
            for p in (OUT / "requests.jsonl", OUT / "motion_control.json", OUT / "selection.json")
        },
    )
    write_json(OUT / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
