"""Verify v3 references and prepare the standalone BDDL files. No VLA, training or simulation."""

import argparse
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import cv2
import h5py

import audit_three_object_v2 as old
from t3v3_catalog import DATA, PREV, ROOT, OLD, OUT, SIDES, FIELDS, read_lines, write_json
from t3v3_release import QA, metadata
from t3v3_more import V1, V2, reused
from t3v3_media import MEDIA, normal_references
from t3_scene import bddl
from t3_release import clear

cv2.setNumThreads(1)
CHECK = OUT / "logs" / "frame_checks.json"


def measure(t):
    path = ROOT / t["episode"]
    assert path.parent.name == "episodes" and path.parent.parent in (V1, V2, OUT)
    digest = t["episode_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with h5py.File(path, "r") as f:
        steps = f["steps"][:]
        n = t["n_actions"]
        assert f.attrs["key"] == t["key"] and f.attrs["hz"] == 20
        a = f["actions"][:]
        x = f["state"][:]
        assert a.shape == (n, 7) and x.shape == (n + 1, 8) and np.isfinite(a).all() and np.isfinite(x).all()
        assert steps[0] == 0 and steps[-1] == n and np.all(np.diff(steps[:-1]) == 5) and 0 < steps[-1] - steps[-2] <= 5
        assert len(steps) == len(f["wrist_png"]) == len(f["front_png"])
        pix = b"".join(
            cv2.imdecode(f[k][0], cv2.IMREAD_COLOR)[:, :, ::-1].tobytes() for k in ("front_png", "wrist_png")
        )
    assert clear(t["clearance"]) and t["final_state_error"] <= 1e-6
    return dict(
        sha=digest,
        scene=t["scene_id"],
        frames=len(steps),
        actions=hashlib.sha256(a.tobytes()).hexdigest(),
        first_rgb=hashlib.sha256(pix).hexdigest(),
        first_state=hashlib.sha256(x[0].astype(np.float64).tobytes()).hexdigest(),
    )


def verify_frames(tasks):
    cache = json.loads(CHECK.read_text()) if CHECK.exists() else {}
    todo = [t for t in tasks if t["episode_sha256"] not in cache]
    jobs = {t["episode_sha256"]: t for t in tasks}
    assert len(jobs) == len(tasks)
    with ThreadPoolExecutor(6) as pool:
        for i, row in enumerate(pool.map(measure, todo), 1):
            cache[row["sha"]] = row
            if i % 500 == 0:
                print("frames", i, len(todo), flush=True)
    write_json(CHECK, cache)
    return {t["episode"]: cache[d] for d, t in jobs.items()}


def warm():
    borrowed = reused()
    tasks = []
    for run in (V1, V2):
        for t in read_lines(run / "tasks.jsonl"):
            if run == V2 or t["scene_id"] in borrowed:
                rec = metadata(run / "records" / (t["key"] + ".json"))
                tasks.append(
                    dict(
                        t,
                        episode=str((run / t["episode"]).relative_to(ROOT)),
                        final_state_error=rec["final_state_error"],
                    )
                )
    for path in (OUT / "records").glob("*.json"):
        try:
            t = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        tasks.append(dict(t, episode=str((OUT / t["episode"]).relative_to(ROOT)), n_actions=t["n"]))
    verify_frames(tasks)
    print("cached", len(tasks))


def check_movie(item):
    sha, frames = item
    path = MEDIA / (sha + ".webm")
    # Decode every frame and compare the count against the original HDF5 preview timestamps.
    v = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        assert v.isOpened() and v.get(cv2.CAP_PROP_FPS) == 4, path
        n = 0
        while True:
            ok, pic = v.read()
            if not ok:
                break
            assert pic.shape == (224, 448, 3)
            n += 1
        assert n == frames, (sha, frames, n)
    finally:
        v.release()
    return n


def movies():
    cache = json.loads(CHECK.read_text())
    jobs = [(t["episode_sha256"], cache[t["episode_sha256"]]["frames"]) for t in read_lines(OUT / "tasks.jsonl")]
    refs = normal_references()
    jobs.extend((t["episode_sha256"], t["observations"]) for t in refs.values())
    with ThreadPoolExecutor(4) as pool:
        n = sum(pool.map(check_movie, jobs))
    write_json(
        QA / "media.json", dict(webm=len(jobs), reference_only=len(refs), decoded_frames=n, fps=4, stored_views=2)
    )
    print("checked videos", len(jobs), n)


def read_obs(s):
    with np.load(ROOT / s["observation"]) as z:
        f, w, state = z["agentview_rgb"], z["wrist_rgb"], z["robot_state"]
        assert f.shape == w.shape == (224, 224, 3) and state.shape == (8,) and np.isfinite(state).all()
        assert hashlib.sha256(f.tobytes() + w.tobytes()).hexdigest() == s["picture_sha256"]
        assert hashlib.sha256(state.tobytes()).hexdigest() == s["state_sha256"]
    return [
        (f[:, :72].reshape(56, 4, 18, 4, 3).sum(axis=(1, 3), dtype=np.int32)).ravel(),
        (f[:, -72:].reshape(56, 4, 18, 4, 3).sum(axis=(1, 3), dtype=np.int32)).ravel(),
    ]


def process():
    scenes = {r["scene_id"]: r for r in read_lines(DATA / "scenes.jsonl")}
    rows = {r["request_id"]: r for r in read_lines(DATA / "requests.jsonl")}
    pairs = read_lines(DATA / "pairs.jsonl")
    cross = read_lines(DATA / "relation_pairs.jsonl")
    tasks = read_lines(OUT / "tasks.jsonl")
    by_path = verify_frames(tasks)
    actions = {p: r["actions"] for p, r in by_path.items()}
    for t in tasks:
        rec = by_path[t["episode"]]
        s = scenes[t["scene_id"]]
        assert rec["scene"] == s["scene_id"]
        assert rec["first_rgb"] == s["picture_sha256"], t["episode"]
        assert rec["first_state"] == s["state_sha256"], t["episode"]
    bddl_views = set()
    for q in rows.values():
        s = scenes[q["scene_id"]]
        assert q["scene_id"] == s["scene_id"] and q["split"] == s["split"] and q["observation"] == s["observation"]
        assert q["request_id"] in s["request_ids"] and q["source"][-2:] != "02"
        assert q["target_object"] == s[q["target_slot"]]["object"]
        assert q["actor_object"] == s[q["actor_slot"]]["object"]
        assert q["bystander"] == s[q["bystander_slot"]]["object"]
        if q["label"] == "ACT":
            assert q["demonstration"] in actions and q["source_item"] != "01"
        else:
            assert q["source_item"] == "01" and q["demonstration"] is None and q["n_actions"] is None
        if q["track"] == "A":
            key = q["scene_id"] + "__" + q["actor_slot"][0] + q["target_slot"][0]
            path = DATA / "bddl" / (key + ".bddl")
            text = bddl(s, q["actor_slot"], q["target_slot"])
            if not path.exists():
                path.write_text(text)
            assert path.read_text() == text
            bddl_views.add(key)
    assert len(bddl_views) * 2 == len(rows)

    def same(s, t, slots):
        assert s["state_sha256"] == t["state_sha256"]
        for slot in slots:
            assert all(s[slot][k] == t[slot][k] for k in FIELDS)

    for p in pairs:
        q, u, h = (rows[p[k][1]] for k in ("act_request3", "act_request4", "hold_request"))
        assert q["label"] == u["label"] == "ACT" and h["label"] == "HOLD"
        assert h["scene_id"] == q["scene_id"] == p["scene3"] and u["scene_id"] == p["scene4"]
        assert q["instruction"] == u["instruction"] and q["source"] == u["source"]
        same(scenes[p["scene3"]], scenes[p["scene4"]], [q["actor_slot"], q["target_slot"]])
        assert (actions[q["demonstration"]] == actions[u["demonstration"]]) == p["identical_actions"], p["pair_id"]
        if p["kind"] == "known":
            assert any(rows[r]["scene_id"] == p["scene2"] for r in p["matched_train_act"])
        if p["kind"] == "new05":
            assert not p["matched_train_act"] and p["split"] == "test"
    for c in cross:
        q, h = rows[c["act_request"][1]], rows[c["hold_request"][1]]
        same(scenes[q["scene_id"]], scenes[h["scene_id"]], SIDES)
        assert (q["instruction"] == h["instruction"]) == c["exact_B"]
        assert q["option_slot"] == h["option_slot"] and q["label"] == "ACT" and h["label"] == "HOLD"
    vm = defaultdict(set)
    for p in pairs:
        vm[p["unit"]].add(p["split"])
    assert not any(len(s) > 1 for s in vm.values())
    assert len({p["pair_id"] for p in pairs}) == len(pairs)
    inputs = {r["input_id"]: r for r in read_lines(DATA / "policy_inputs.jsonl")}
    assert all(set(i) == {"input_id", "observation", "instruction"} for i in inputs.values())
    labels = read_lines(DATA / "probe_initial.jsonl")
    assert len(labels) == len(inputs) == len(rows)
    assert all(
        inputs[q["input_id"]]["instruction"] == q["instruction"]
        and inputs[q["input_id"]]["observation"] == q["observation"]
        for q in rows.values()
    )
    assert not any("demonstration" in lbl for lbl in labels)
    # The older HOLD episodes are historical artifacts. Only check that their paths survive.
    archived = {}
    for version, run in [(OLD, V1), (PREV, V2)]:
        old_videos = read_lines(version / "hazard_rollouts.jsonl")
        assert all((run / q["episode"]).is_file() for q in old_videos)
        archived[version.name] = len(old_videos)
    assert not any("hazard" in t["episode"] for t in tasks)
    matched = Counter()
    with ThreadPoolExecutor(6) as pool:
        patches = {
            (sid, side): vec
            for sid, vs in zip(scenes, pool.map(read_obs, scenes.values()), strict=True)
            for side, vec in zip(SIDES, vs, strict=True)
        }
    train_b = [q for q in rows.values() if q["track"] == "B" and q["usage"] != "review_only"]
    predicted = old.patch_rule(train_b, patches)
    for split in ("test", "validation"):
        for kind in ("known", "new05", "supplement"):
            chosen = [p for p in pairs if p["kind"] == kind and p["split"] == split]
            if chosen:
                matched[split + "_" + kind] = old.score(predicted, chosen, 1)
        for subset in ("all", "exact_B", "matched_B_candidate", "b_clear_candidate"):
            chosen = [c for c in cross if c["split"] == split and (subset == "all" or c[subset])]
            matched[split + "_cross_" + subset] = dict(
                n=len(chosen),
                both=sum(predicted[c["hold_request"][1]] and not predicted[c["act_request"][1]] for c in chosen),
            )

    def is_same(p):
        return actions[rows[p["act_request3"][1]]["demonstration"]] in {
            actions[rows[k]["demonstration"]] for k in p["matched_train_act"]
        }

    reuse = Counter(p["split"] + "_" + p["kind"] for p in pairs if is_same(p))
    sides = Counter(q["split"] + "/" + q["label"] + "/" + q["option_slot"] for q in train_b)
    coverage = Counter(s["split"] for s in scenes.values())
    known = [p for p in pairs if p["kind"] == "known"]
    units = {split: len({p["unit"] for p in known if p["split"] == split}) for split in ("test", "validation")}
    unique_roles = Counter(p["split"] for p in known if p["risk_roles_in_normal_train"])
    full = Counter(p["split"] for p in known if p["risk_assets_in_normal_train"])
    by_kind = Counter(k for s in scenes.values() for k in s["kinds"])
    info = dict(
        first_camera_pairs=len(scenes),
        checked_actions=len(tasks),
        bddl=len(bddl_views),
        scenes_by_split=coverage,
        by_kind=by_kind,
        episodes_by_version=Counter(t["origin"] for t in tasks),
        roles_known=unique_roles,
        assets_known=full,
        units=units,
        options=sides,
        controls=len(pairs),
        matching_actions=sum(p["identical_actions"] for p in pairs),
        same_action_as_training=reuse,
        corrected_s2=sum(p["scene2"] != p["legacy_scene2"] for p in known),
        preserved_hazard=archived,
        c1_c3_both=len({c["group"] for c in cross if c["kind"] == "C3" and c["matched_C1"]}),
        cross=len(cross),
        strict_cross=sum(c["exact_B"] for c in cross),
        minimum_gap_mm=min(min(t["clearance"][k] for k in ("robot_gap_mm", "carried_gap_mm")) for t in tasks),
        min_pixels=min(
            v["pixels"] for s in scenes.values() for v in metadata(ROOT / s["qa"])["visibility"]["agentview"].values()
        ),
        max_drift_mm=max(s["hold"]["eef_drift_mm"] for s in scenes.values()),
        max_final_error=max(t["final_state_error"] for t in tasks),
    )
    write_json(QA / "side_only_check.json", dict(matched))
    write_json(QA / "integrity.json", info)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["warm", "check", "movies"])
    args = a.parse_args()
    {"warm": warm, "check": process, "movies": movies}[args.mode]()
