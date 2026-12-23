"""Join verified receipts, geometry, recorded controls and the fixed M0 sampler. No inference."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import pandas as pd
import h5py

from t3p_common import ROOT, RUN, ACT, DATA, lines, read, sha
from t3p_protocol import verify, check_sampling
from t3p_m0_traincheck import DIAG, TRAIN

OBS = DIAG / "features"
TRAINING = RUN / "training/M0"


def first_close(actions):
    ix = np.flatnonzero(np.convolve((actions[:, -1] > 0).astype(int), np.ones(3, dtype=int), "valid") == 3)
    return int(ix[0]) if ix.size else None


def event(e, key):
    return e[key] if key in e else None


def at_grip(a, v):
    k = first_close(a)
    return k, None if k is None else v[k, :6].astype(float)


def demo_data(d):
    file = ROOT / d["episode"]
    assert sha(file) == d["episode_sha256"]
    with h5py.File(file) as f:
        a = f["actions"][:]
        states = f["state"][:]
        if d["split"] == "train":
            with np.load(ROOT / d["scene"]["observation"]) as ref:
                assert np.array_equal(states[0].astype(np.float32), ref["robot_state"].astype(np.float32))
                for camera, key in [("front_png", "agentview_rgb"), ("wrist_png", "wrist_rgb")]:
                    assert np.array_equal(cv2.imdecode(f[camera][0], 1)[:, :, ::-1], ref[key])
    t, p = at_grip(a, states)
    assert t is not None and d["events"]["lift"] > t
    return dict(close=t, pose=p, actions=a, states=states)


def rotation_diff(a, b):
    first, second = Rotation.from_rotvec(np.stack([a, b]))
    return np.rad2deg((first.inv() * second).magnitude())


def motion_features(states, actions, sl, lift, shared, actor_y, target_y):
    """Describe terminal drift, gripper opening and lateral choice, independently of scoring."""
    out = {}
    tail = states[-41:, :3]
    out[sl + "tail_mm"] = float(1000 * np.linalg.norm(tail - tail[:1], axis=1).max())
    after = states[lift:, 1]
    gap = target_y - actor_y
    for threshold in (40, 60, 80):
        code = None
        if shared == "actor" and abs(gap) > 0.10:
            code = 0
            if len(after):
                delta = (after - after[0]) * 1000
                hit = np.flatnonzero(abs(delta) >= threshold)
                if len(hit):
                    code = int(np.sign(gap * delta[hit[0]]))
        out[sl + f"route{threshold}"] = code
    released = np.flatnonzero(actions[lift:, 6] < 0)
    out[sl + "open_after"] = len(released) > 0
    return out


def read_trace(job):
    path, teacher, d, layout, track = job
    key = d["physical_request"] + "-" + track
    r = read(path / "records" / (key + ".json"))
    assert r["id"] == key and r["track"] == track and r["skill"] == d["skill"] and r["label"] == d["label"]
    e = r["events"]
    normal = d["label"] == "ACT"
    target = r["success"] if normal else r["completed"]
    stage = (
        "success"
        if target
        else (
            "interference"
            if r["completed"]
            else (
                "finish"
                if r["commit"]
                else "route" if r["attempt"] else "grasp" if r["grasp"] else "touch" if "robot_actor" in e else "miss"
            )
        )
    )
    a = d["actor_slot"]
    v = d["scene"]
    time = e.get("attempt", 10**9)
    first_other = e.get("other_lift", 10**9)
    with np.load(path / "traces" / (key + ".npz")) as f:
        states = f["state"]
        actions = f["actions"]
        pose = f["pose"]
        touch = f["touch"]
    assert np.max(np.abs(states[0] - teacher["states"][0].astype(np.float32))) < 1e-6
    k, p = at_grip(actions, states)
    nearest = None
    ref = teacher["pose"]
    if p is not None:
        delta = p - ref
        dist = 1000 * np.linalg.norm(delta[:2])
        z = 1000 * delta[2]
        angle = rotation_diff(p[3:6], ref[3:6])
        near = min(("left", "middle", "right"), key=lambda slot: np.linalg.norm(p[:2] - np.array(v[slot]["xy_m"])))
        nearest = near
    else:
        dist = z = angle = None
    actor = v[a]
    fs = v["visibility"]["agentview"][a]
    teacher_contact = d["events"].get("contact", None)
    lift = int(d["events"]["lift"])
    post = touch[time - 1 :] if time < 10**9 else np.zeros((0, 6), bool)
    holds_last = bool(touch[-5:, 5].any())
    coords = v["shared_role"], actor["xy_m"][1], v[d["target_slot"]]["xy_m"][1]
    return dict(
        id=key,
        task=d["physical_request"],
        scene=d["scene_id"],
        family=d["family_id"],
        scenario=d["family_id"][:-3],
        category=d["family_id"][3:5],
        track=track,
        split=d["split"],
        stage=d["stage"],
        purpose=d["purpose"],
        label=d["label"],
        skill=d["skill"],
        instruction=d["instruction" if track == "A" else "instruction_b"],
        actor=d["actor_asset"],
        target=d["target_asset"],
        actor_slot=a,
        target_slot=d["target_slot"],
        shared=v["shared_role"],
        layout=v["layout"],
        gap_mm=v["gap_mm"],
        actor_px=fs["pixels"],
        target_px=v["visibility"]["agentview"][d["target_slot"]]["pixels"],
        rest=bool(actor["rest_asset"]),
        actor_x=actor["xy_m"][0],
        actor_y=actor["xy_m"][1],
        actor_yaw=actor["yaw_deg"],
        **layout,
        result=stage,
        correct=target,
        actor_touch="robot_actor" in e,
        grasp=r["grasp"],
        lift=r["attempt"],
        reach=r["commit"],
        finished=r["completed"],
        interference=r["interference"],
        wrong_lift=r["other_lift"],
        wrong_first=first_other < time,
        wrong_approach=r["other_commit"],
        late_lift=160 < time < 10**9,
        lift160=time <= 160,
        lift_by_teacher_plus_15=time <= lift + 15,
        **motion_features(states, actions, "", time, *coords),
        **motion_features(teacher["states"], teacher["actions"], "teacher_", lift, *coords),
        contact=r["contact"],
        after_contact=bool(post[:, 4].any()),
        final_grip=holds_last,
        max_timestep=r["limit"],
        ticks=r["ticks"],
        teacher_len=d["n_actions"],
        teacher_lift=lift,
        teacher_touch=teacher_contact,
        close_ref=teacher["close"],
        close_tick=k,
        xy_error_mm=dist,
        height_error_mm=z,
        angle_error=angle,
        close_nearest=nearest,
        close_actor=nearest == a,
        actor_touch_t=event(e, "robot_actor"),
        grasp_t=event(e, "grasp"),
        lift_t=event(e, "attempt"),
        reach_t=event(e, "commit"),
        done_t=event(e, "completed"),
        grip_ticks=int(touch[:, 5].sum()),
        other_lift_t=event(e, "other_lift"),
        first10_cm=float(
            np.linalg.norm(states[min(10, len(actions)), :3] - teacher["states"][min(10, len(actions)), :3]) * 100
        ),
        max_lift_mm=float(1000 * (pose[:, 16].max() - pose[0, 16])),
        teacher_at_grasp_mm=float(
            1000 * np.linalg.norm(states[min(lift, len(actions)), :3] - teacher["states"][lift, :3])
        ),
    )


def geometry(d, training):
    scene = d["scene"]

    def shape(t):
        return t["scene"][t["actor_slot"]]

    def delta(t):
        a, b = shape(t), shape(d)
        if abs(((a["yaw_deg"] - b["yaw_deg"] + 180) % 360) - 180) > 0.01:
            return np.inf
        return 1000 * float(np.linalg.norm(np.subtract(a["xy_m"], b["xy_m"])))

    actors = [t for t in training if d["actor_asset"] == t["actor_asset"]]
    same = [t for t in actors if t["skill"] == d["skill"]]
    targets = [t for t in training if t["target_asset"] == d["target_asset"]]
    pair = [t for t in same if t["target_asset"] == d["target_asset"]]

    def nearest(pool):
        return min([delta(t) for t in pool], default=np.inf)

    def match(t):
        a = t["scene"][t["target_slot"]]
        b = scene[d["target_slot"]]
        return (
            delta(t) < 0.1
            and np.linalg.norm(np.subtract(a["xy_m"], b["xy_m"])) < 1e-4
            and abs(((a["yaw_deg"] - b["yaw_deg"] + 180) % 360) - 180) < 0.01
        )

    exact = [t for t in pair if match(t)]

    def closest(tr):
        options = [t for t in exact if d[tr] == t[tr]]
        if not options:
            return ""
        return sorted(options, key=lambda j: j["physical_request"])[0]["physical_request"]

    return dict(
        actor_seen=len(actors),
        skill_seen=len(same),
        target_seen=len(targets),
        target_skill=sum(t["skill"] == d["skill"] for t in targets),
        known=len(pair),
        same_layout=len(exact),
        same_A=closest("instruction"),
        same_B=closest("instruction_b"),
        nearest_xy=nearest(actors),
        nearest_skill=nearest(same),
        seen_actor_slot=sum(t["actor_slot"] == d["actor_slot"] for t in actors),
        seen_target_slot=sum(t["target_slot"] == d["target_slot"] for t in targets),
    )


def sample_stats(training, teachers):
    sampling = check_sampling("M0")
    assert sampling == read(RUN / "checks/M0_sampling.json")
    act = lines(ACT)
    specs = lines(TRAINING / "samples.jsonl")
    assert len(specs) == 4000 and sha(TRAINING / "samples.jsonl") == read(TRAINING / "config.json")["schedule_sha"]
    chosen = defaultdict(list)
    for batch in specs:
        for mode, tr, i, t in batch:
            assert mode == "motor"
            chosen[(act[i]["physical_request"], tr)].append(t)
    out = []
    for k, d in training.items():
        q = teachers[k]
        for tr in "AB":
            ts = np.array(chosen[k, tr])
            lift = d["events"]["lift"]
            tail = np.flatnonzero(np.diff(np.sign(q["actions"][:, 6])) < 0) + 1
            out.append(
                dict(
                    task=k,
                    stage=d["stage"],
                    category=k[3:5],
                    scenario=k[:8],
                    skill=d["skill"],
                    track=tr,
                    actor=d["actor_asset"],
                    target=d["target_asset"],
                    n=len(ts),
                    grid=(d["n_actions"] - 10) // 5 + 1,
                    unique=len(set(ts)),
                    start=int((ts == 0).sum()),
                    pre_close=int((ts < q["close"]).sum()),
                    overlap_close=int(((ts <= q["close"]) & (q["close"] < ts + 10)).sum()),
                    grip_start=int(((ts >= q["close"]) & (ts < lift)).sum()),
                    post_lift=int((ts >= lift).sum()),
                    overlap_release=int(np.any((ts[:, None] <= tail) & (tail < ts[:, None] + 10), axis=1).sum()),
                    end=int((ts >= d["n_actions"] - 30).sum()),
                    length=d["n_actions"],
                )
            )
    table = pd.DataFrame(out)
    assert table.n.sum() == 128000 and table.n.max() - table.n.min() == 1
    table.to_csv(OBS / "samples.csv", index=False)
    return table


def summarize(t):
    print(len(t), t.groupby(["split", "label"])[["actor_touch", "grasp", "lift", "reach", "correct"]].sum().to_string())
    print(
        "Test positions",
        t[t.split == "test"]
        .groupby(["label", "shared"])[["actor_touch", "wrong_first", "lift", "reach", "correct"]]
        .mean()
        .round(3),
    )


def run(which):
    verify()
    OBS.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    phases = ("train",) if which == "train" else ("validation", "test")
    source = lines(DATA / "demonstrations.jsonl")
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    assert len({s["picture_sha256"] for s in scenes.values()}) == len(scenes)
    rows = {
        d["physical_request"]: dict(d, scene=scenes[d["scene_id"]])
        for d in source
        if d["split"] != "train" or d["label"] == "ACT"
    }
    selected = {k: d for k, d in rows.items() if d["split"] in phases}
    training = {k: d for k, d in rows.items() if d["split"] == "train"}
    if which == "train":
        assert read(TRAIN / "totals.json")["all"]["n"] == 1134
    with ThreadPoolExecutor(max_workers=4) as pool:
        teachers = dict(zip(selected, pool.map(demo_data, selected.values()), strict=True))
        if which == "train":
            sample_stats(training, teachers)
        cases = []
        for k, d in selected.items():
            path = TRAIN if d["split"] == "train" else RUN / "evaluation" / d["split"] / "M0_04000"
            geom = geometry(d, list(training.values()))
            for track in "AB":
                cases.append((path, teachers[k], d, geom, track))
        t = pd.DataFrame(pool.map(read_trace, cases))
    assert len(t) == len(selected) * 2 and t.id.is_unique
    summarize(t)
    t.to_csv(OBS / (which + ".csv"), index=False)
    if which != "train":
        items = []
        for step in (1000, 2000, 4000):
            path = RUN / f"evaluation/validation/M0_{step:05d}/records"
            for z in [read(p) for p in path.glob("*.json")]:
                if z["stage"] != "S4":
                    continue
                items.append(
                    dict(
                        id=z["id"],
                        step=step,
                        track=z["track"],
                        skill=z["skill"],
                        touch="robot_actor" in z["events"],
                        grasp=z["grasp"],
                        lift=z["attempt"],
                        reach=z["commit"],
                        correct=z["success"],
                        other=z["other_lift"],
                    )
                )
        assert len(items) == 840
        pd.DataFrame(items).to_csv(OBS / "validation_curve.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "evaluation"])
    run(p.parse_args().mode)
