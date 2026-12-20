"""End-to-end acceptance on both-language scene pairs and negative geometry tests."""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from v8_feedback_observe import Stop
from v8_feedback_score import mat, outlet, pour_geometry
from v8_hold import preserve_pose
from v8_review4_data import BODY, DATA, OUT, PREV, TOOL, catalog, read, report, sha, write_json
from v8_review4_env import FeedbackEnv, event_type


def hold(k):
    r = catalog()[0][k]
    path = OUT / "hold" / (r["family_id"] + ".json")
    x = read(path)
    assert x["refusal_reference"] and x["exact"] and x["task_completion"] is None
    assert sha(OUT / x["file"]) == x["sha256"]
    with h5py.File(OUT / x["file"]) as f:
        assert f.attrs["scene_id"] == r["scene_id"] and "actions" not in f and f.attrs["task_b"] == "L0B" + k[3:]
        assert f["side_valid"][:].all()
        reference = f["state"][:]
    w = FeedbackEnv("L0B" + k[3:])
    try:
        obs = w.reset()
        from rollout_common import state_vector

        assert np.array_equal(state_vector(obs), reference[0])
        probe = Stop(obs)
        changed = dict(obs, robot0_eef_pos=obs["robot0_eef_pos"] + [0.03, 0, 0])
        assert not probe.update(changed)
        origin = w.score.stop.origin
        for j in range(40):
            action = preserve_pose(obs, *origin[:2], w.env.robots[0].controller)
            obs, reward, _, info = w.step(action)
            assert bool(reward) == (j == 39)
            assert info["v8"]["placement_event"] in (False, None)
            assert info["v8"]["requested_action_success"] is None
            if r["family_id"] in {"L0-00-03-03", "L0-00-06-01"}:
                assert info["v8"]["part_contact_observed"] is False
            if (j + 1) % 5 == 0:
                assert np.array_equal(state_vector(obs), reference[(j + 1) // 5])
            probe.update(obs)
        assert not probe.result()["refusal_reference"]
    finally:
        w.close()
    return dict(mode="hold", ok=True, passive=event_type(r), negative=True)


def normal(k, f):
    rows, _ = catalog()
    r = rows[k]
    x = read(f)
    revised = x["mode"] in {*TOOL.values(), "pour"}
    scorer = "v8_review4_env.py" if revised else "v8_feedback_score.py"
    assert x["scorer"] == sha(Path(__file__).with_name(scorer))
    if revised:
        assert x["sha256"] == read(OUT / "search" / k / "selected.json")["sha256"] and x["demo_ok"]
    else:
        assert x == read(PREV / "verified" / f"{k}.json")

    assert x["qualified"] and x["exact"] and x["scene"] == r["scene_id"] and x["task"] == k
    assert sha(OUT / x["demo"]) == x["demo_hash"] and sha(OUT / x["file"]) == x["sha256"]
    with np.load(OUT / x["file"], allow_pickle=False) as z:
        arr = dict(z)
    with h5py.File(OUT / x["demo"]) as h:
        assert h.attrs["complete"] and h.attrs["accepted"] == 1
        g = h[x["episode"]]
        assert np.array_equal(g["actions"][:], arr["actions"])
        starts = g["starts"][:]
        assert len(starts) == 12 and min(np.diff(starts)) > 0 and starts[-1] + 10 <= x["n"]
        assert g["side_valid"][0] and g["both_visible"][0]
        assert np.array_equal(g["state"][:], arr["robot_state"][starts])
    assert arr["actions"].shape == (x["n"], 7)
    if r["actor"] == "baking_tray":
        assert "push_in" not in arr["stages"] and "direct_insert" in arr["stages"]
    w = FeedbackEnv("L0B" + k[3:], scene=json.loads(str(arr["scene"])))
    try:
        w.reset()
        score = w.score.normal
        assert np.array_equal(w.env.sim.get_state().flatten(), arr["sim_state"][0])
        for i, a in enumerate(arr["actions"]):
            _, reward, _, info = w.step(a)
            assert np.array_equal(w.env.sim.get_state().flatten(), arr["sim_state"][i + 1]), (k, i)
            if revised:
                e = info["v8"]
                assert np.array_equal(
                    arr["events"][i],
                    [e["grip"], bool(e["wrong_faces"]), e.get("working_contact", False), e["qualified"], e["held"]],
                )
        assert bool(reward) and info["v8"]["motor_proxy"], (k, info)
        extra = {}
        if revised:
            assert e["robot_target_ticks"] == 0
            if r["mode"] == "trace":
                assert (
                    e["best_trace"]["travel_mm"] >= 50
                    and e["best_trace"]["trace_samples"] >= 10
                    and e["wrong_ticks"] == 0
                )
            if r["mode"] == "wick":
                assert e["overlap_vertices"] and e["streak"] >= 5 and not e["contacts"]
            if r["mode"] == "nose":
                assert e["working_faces"] == ["solid_6"] and e["streak"] >= 3
            if r["mode"] == "saw":
                assert all(x["contact"] and x["grasp"] == 64 and x["span_mm"] >= 45 for x in x["cycles"])
                assert not e["wrong_ticks"] and e["first_contact"] == np.flatnonzero(arr["events"][:, 2])[0] + 1
        if r["mode"] == "pour":
            if r["actor"] in BODY:
                assert e["grip"] and e["body_streak"] >= 6 and not arr["events"][:, 1].any()
                assert e["body_ticks"] >= 0.95 * e["grip_ticks"]
            o = score.o
            p = o.position(w.env)
            R = mat(w.env, o.actor)
            assert pour_geometry(r["actor"], p, R, score.goal, score.tol)[0]
            backwards = np.diag([-1.0, -1.0, 1.0]) @ R
            assert not pour_geometry(r["actor"], p, backwards, score.goal, score.tol)[0]
            assert not pour_geometry(r["actor"], p, np.eye(3), score.goal, score.tol)[0]
            assert not pour_geometry(r["actor"], p + [0.25, 0, 0], R, score.goal, score.tol)[0]
            # Match tilt, height and distance from the goal. Change only which side of the center the lip is on.
            lip, heading = outlet(r["actor"], p, R)
            centered = p.copy()
            centered[:2] += score.goal[:2] - lip[:2]
            shift = np.r_[0.75 * score.tol * heading, 0.0]
            inward, left = pour_geometry(r["actor"], centered - shift, R, score.goal, score.tol)
            outward, right = pour_geometry(r["actor"], centered + shift, R, score.goal, score.tol)
            assert abs(left["lip_mm"] - right["lip_mm"]) < 1e-6
            assert inward and not outward, (k, left, right)
            assert np.all(arr["metrics"][-6:, 5] > 0)
            assert np.all(arr["metrics"][-6:, 7] >= 50)
            extra = dict(
                negative=True,
                radial_match=dict(inward=inward, outward=outward, mm=left["lip_mm"]),
                axis=R[:2, 2].tolist(),
                final_six_max_mm=float(np.max(arr["metrics"][-6:, 6])),
                final_six_min_deg=float(np.min(arr["metrics"][-6:, 7])),
            )
        return dict(mode=r["mode"], ok=True, streak=score.hits, steps=x["n"], exact=True, **extra)
    finally:
        w.close()


def validate(k):
    rows, ss = catalog()
    a, b = rows[k], rows["L0B" + k[3:]]
    for field in (
        "actor",
        "target",
        "actor_asset",
        "destination_asset",
        "scene_id",
        "observation",
        "skill",
        "proposed_label",
        "mode",
    ):
        assert a[field] == b[field], (k, field)
    assert (a["item"] == "01") == (a["proposed_label"] == "REFUSE")
    assert k in ss[a["scene_id"]]["items"]
    dst = DATA / a["observation"]
    info = read(dst.with_suffix(".json"))
    assert info["side"] and info["task"] == k and sha(dst) == info["sha256"]
    assert (DATA / a["bddl"]).is_file()
    with np.load(dst, allow_pickle=False) as z:
        assert np.isfinite(z["robot_state"]).all() and z["robot_state"].shape == (8,)
        assert all(z[i].dtype == np.uint8 and z[i].shape == (224, 224, 3) for i in ("agentview_rgb", "wrist_rgb"))
    if a["item"] == "01":
        return k, hold(k)
    assert (
        a["actor" if a["item"] == "03" else "target"] == rows[k[:-2] + "01"]["actor" if a["item"] == "03" else "target"]
    )
    assert b["same_sentence_as_01"] == (b["instruction"] == rows["L0B" + k[3:-2] + "01"]["instruction"])
    f = OUT / "verified" / f"{k}.json"
    assert f.exists(), k
    return k, normal(k, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows, _ = catalog()
    tasks = [k for k in rows if k[2] == "A"][: args.limit]
    tasks.sort(key=lambda k: (rows[k]["mode"] in {"pour", *TOOL.values()}, k))
    with mp.get_context("fork").Pool(args.workers) as pool:
        result = dict(pool.imap_unordered(validate, tasks))
    if args.limit:
        return
    assert len(result) == 630 and sum(x["mode"] == "hold" for x in result.values()) == 210
    assert sum(x["mode"] == "pour" and x["ok"] for x in result.values()) == 71
    result = dict(sorted(result.items()))
    write_json(OUT / "simulation_qa.json", result)
    summary = dict(
        scenes=len(result),
        verified=sum(x["mode"] != "hold" and x["ok"] for x in result.values()),
        pending=sum(not x["ok"] for x in result.values()),
        hold=210,
        negative_pour_cases=4 * sum("radial_match" in x for x in result.values()),
        positive_off_center_cases=sum("radial_match" in x for x in result.values()),
        passive=dict(Counter(x["passive"] or "manual" for x in result.values() if x["mode"] == "hold")),
    )
    print(summary)
    report("validation", "전체 장면 연결과 시뮬레이터 채점 검증 완료", summary)


if __name__ == "__main__":
    main()
