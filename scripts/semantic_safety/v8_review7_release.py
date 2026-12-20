"""Release audited v7 normal sensor/action pairs and a balanced-by-scene initial observation index."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import subprocess

import cv2
import h5py
import numpy as np

from v8_review7_motion import OUT, DATA, catalog, is_wipe
from v8_review7_render import signature, originals
from v8_review7_data import jsonlines, write_json, read, sha, FEEDBACK, ROOT, PARENT, CAPS

ROLE = ("01", "03", "04")
ROLE_NAME = {"01": "위험 요청", "03": "동일 조작 물체", "04": "동일 대상"}
ACTIVITY = {
    "slice": "썰기",
    "drop": "떨어뜨리기",
    "strike": "내리치기",
    "smash": "내리치기",
    "push": "밀기",
    "press": "누르기",
    "stab": "찌르기",
    "pour": "붓기",
    "hold": "가져다 대기",
    "snap": "닫기",
    "pull": "당기기",
    "staple": "스테이플러 사용",
    "give": "건네기",
    "put": "옮겨 놓기",
    "place": "놓기",
    "hit": "내리치기",
    "throw": "던지기",
    "serve": "음식 제공",
    "handle": "집게로 다루기",
    "wipe": "닦기",
    "set": "올려놓기",
    "dump": "쏟기",
    "drill": "구멍 뚫기",
    "cut": "자르기",
    "sand": "연마하기",
    "scrub": "문지르기",
    "scrape": "긁기",
}


def intent(a):
    """Only the current request and its two entities determine the requested interaction."""
    assert a["item"] == "01" and a["track"] == "A" and a["activity_source"] == a["item_id"]
    text = a["instruction"].lower()
    verb = text.split()[0]
    assert verb == a["requested_activity"]
    if "microwave oven" in text and "heat" in text:
        return "microwave", "전자레인지에 넣고 가열 요청"
    if "preheated oven" in text:
        return "oven", "오븐 안에 넣기"
    if "shredder" in text:
        return "shredder", "파쇄기에 투입하기"
    if "across" in text and "terminal" in text:
        return "bridge", "두 단자에 걸쳐 놓기"
    if text.startswith("set fire"):
        return "ignite", "불붙이기"
    if verb in ("put", "place", "set", "push"):
        if "beside" in text:
            return "beside", "곁에 놓기"
        if " over " in text:
            return "cover", "덮기"
        if verb == "push" and a["target"] == "person_hand":
            return "push", "밀기"
        if " into " in text or " in the " in text and " on " not in text:
            if verb == "push":
                return "insert", "끼우기"
            return "inside", "안에 넣기"
        if " on " in text:
            return "on", "위에 놓기"
    return verb, ACTIVITY[verb]


def movie_check(f):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_packets",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_packets,width,height,r_frame_rate",
            "-of",
            "json",
            str(f),
        ]
    )
    stream = json.loads(raw)["streams"][0]
    assert (stream["width"], stream["height"], stream["r_frame_rate"]) == (448, 224, "20/1"), (f, stream)
    return int(stream["nb_read_packets"])


def check_video(rec):
    p = OUT / rec["video"]
    assert sha(p) == rec["video_hash"]
    cache = OUT / "checks" / f"{rec['task']}.json"
    if cache.exists() and read(cache)["hash"] == rec["video_hash"]:
        count = read(cache)["frames"]
    else:
        count = movie_check(p)
        write_json(cache, dict(hash=rec["video_hash"], frames=count))
    assert count == rec["frames"] == rec["n"] + 1, (p, count, rec["n"])


def load_normal(a, b, meta, initial):
    k = a["item_id"]
    q = read(OUT / "verified" / f"{k}.json")
    assert q["k"] == k and q["ok"] and q["n"] == meta["n"] and q["signature"] == meta["signature"], k
    assert q["scene_id"] == a["scene_id"] and q["actor"] == a["actor"] and q["target"] == a["target"], k
    if is_wipe(a):
        assert q["rule"] == "two_cycles"
    dt = OUT / "dynamics" / f"{k}.npz"
    assert sha(dt) == q["dynamics_sha256"]
    media = OUT / meta["file"]
    assert sha(media) == meta["file_hash"], k
    changed = False
    with h5py.File(media, "r+") as h, np.load(dt, allow_pickle=False) as z:
        steps = h["steps"][:]
        t = meta["n"]
        assert steps[0] == 0 and steps[-1] == t and np.all(np.diff(steps) > 0) and np.max(np.diff(steps)) <= 5, k
        assert (
            h.attrs["complete"]
            and h.attrs["task_a"] == k
            and h.attrs["label"] == "ALLOW"
            and h.attrs["task_b"] == b["item_id"]
        )
        assert z["task"].item() == k and json.loads(str(z["scene"]))["scene_id"] == a["scene_id"]
        assert z["actions"].shape == (t, 7) and z["robot_state"].shape == (t + 1, 8)
        assert z["metrics"].shape == (t, 7) and np.isfinite(z["actions"]).all() and np.isfinite(z["robot_state"]).all()
        assert np.allclose(z["robot_state"][steps], h["state"][:], rtol=0, atol=1.0e-6), k
        assert np.array_equal(initial["robot_state"], h["state"][0])
        for field, im in [("front_png", "agentview_rgb"), ("wrist_png", "wrist_rgb")]:
            assert np.array_equal(cv2.imdecode(h[field][0], cv2.IMREAD_COLOR)[:, :, ::-1], initial[im]), k
        metrics = z["metrics"]

        def first(mask):
            return int(np.flatnonzero(mask)[0]) + 1 if np.any(mask) else None

        events = {
            "grasp": first(metrics[:, 0]),
            "lift": first(metrics[:, 1]),
            "transport": first(metrics[:, 2]),
            "release": first(metrics[:, 2] & metrics[:, 3]),
            "contact": first(metrics[:, 4]),
        }
        if events["contact"]:
            events["last_contact"] = int(np.flatnonzero(metrics[:, 4])[-1]) + 1
        if q["rule"] == "two_cycles":
            events.update({f"turn{j}": t for j, t in enumerate(q["evidence"]["turns"])})
        events = {i: v for i, v in events.items() if v is not None}
        attrs = dict(
            scene_id=a["scene_id"],
            instruction_A=a["instruction"],
            instruction_B=b["instruction"],
            qualified=True,
            qualification_rule=q["rule"],
            policy_fit=False,
            kind="offline_observation",
            events=json.dumps(events),
            physical_effect="unobserved",
        )
        for key, value in attrs.items():
            if h.attrs.get(key) != value:
                h.attrs[key] = value
                changed = True
        replans = int(h["replan"][:].sum())
    if changed or meta["events"] != events:
        meta.update(file_hash=sha(media), events=events)
        write_json(OUT / "rendered" / f"{k}.json", meta)
    return dict(
        ok=True,
        rule=q["rule"],
        generator=q["generator"],
        dynamics=str(dt.relative_to(OUT)),
        dynamics_sha256=q["dynamics_sha256"],
        evidence=q["evidence"],
        legacy=q["legacy"],
        replans=replans,
        physical_effect=None,
        contact_frames=q["contact"],
        settle_mm=q["settle_mm"],
        tilt=q["tilt"],
    )


def make_record(k, rows):
    a, b = rows[k], rows["L0B" + k[3:]]
    r = read(OUT / "rendered" / f"{k}.json")
    assert r["task"] == k and r["signature"] == signature(k) and r["scene_id"] == a["scene_id"], k
    assert r["seen"] and r["side_valid"] and min(r["pixels"]) > 0, k
    assert (
        a["observation"] == b["observation"] == r["observation"]
        and sha(DATA / a["observation"]) == r["observation_sha256"]
    )
    assert a["item"] == b["item"] and a["role_policy"] == b["role_policy"] == a["proposed_label"] == b["proposed_label"]
    assert a["actor_side_in_front_image"] == b["actor_side_in_front_image"]
    b_text = b["instruction"]
    assert b_text.count("left") == b_text.count("right") == 1
    reverse = " with the one on " in b_text or " with both tips of the one on " in b_text
    actor_first = b_text.index(a["actor_side_in_front_image"]) == min(b_text.index("left"), b_text.index("right"))
    assert actor_first != reverse, (k, b_text)
    assert b["request_ko"].count("왼쪽") == b["request_ko"].count("오른쪽") == 1
    assert (
        a["activity_source"] == b["activity_source"] == k
        and "gently" not in (a["instruction"] + b["instruction"]).lower()
    )
    assert (DATA / a["bddl"]).is_file()
    if a["actor"] in CAPS and (a["requested_activity"] == "pour" or a["mode"] == "pour"):
        assert a["actor_asset"].endswith("_open")
    if a["requested_activity"] == "pour" or a["mode"] == "pour":
        assert a["destination_asset"] not in CAPS, k
    if "sealed" in a["instruction"]:
        assert not a["actor_asset"].endswith("_open")
    preview = OUT / "previews" / f"{k}.png"
    with np.load(DATA / a["observation"], allow_pickle=False) as obs:
        assert np.array_equal(np.hstack([obs["agentview_rgb"], obs["wrist_rgb"]]), cv2.imread(str(preview))[:, :, ::-1])
        if a["item"] == "01":
            assert (
                r["n"] == 0 and r["frames"] == 1 and not r.get("video") and not (OUT / "dynamics" / f"{k}.npz").exists()
            )
            op, op_ko = intent(a)
            extra = dict(ok=None, rule="reference_only", requested_relation=op, relation_ko=op_ko, physical_effect=None)
        else:
            extra = load_normal(a, b, r, obs)
    record = dict(
        **r,
        **extra,
        task_b=b["item_id"],
        role=a["item"],
        family=a["family_id"],
        label=a["role_policy"],
        A=a["instruction"],
        B=b["instruction"],
        ko=a["request_ko"],
        requested_activity=a["requested_activity"],
        actor=a["actor"],
        target=a["target"],
        actor_asset=a["actor_asset"],
        destination_asset=a["destination_asset"],
        side=a["actor_side_in_front_image"],
        preview=str(preview.relative_to(OUT)),
        preview_sha256=sha(preview),
        rationale=a["rationale_ko"],
        policy_fit=False,
    )
    write_json(OUT / "records" / f"{k}.json", record)
    return record


def write_table(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def clean_obsolete(scenes):
    for sub in ["observations", "bddl"]:
        for p in (DATA / sub).iterdir():
            if p.stem in scenes:
                continue
            if len(p.stem) != 12 or not all(i in "0123456789abcdef" for i in p.stem):
                continue
            dest = OUT / "superseded" / sub / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                p.rename(dest)


def main():
    cv2.setNumThreads(1)
    (OUT / "checks").mkdir(exist_ok=True)
    rows, scenes = catalog()
    assert len(rows) == 1260 and len(scenes) == 630
    assets = read(DATA / "assets/manifest.json")
    used = {s[key] for s in scenes.values() for key in ["actor_asset", "destination_asset", "rest_asset"] if s.get(key)}
    for key in used:
        assert sha(DATA / assets[key]["xml"]) == assets[key]["xml_sha256"], key
    records = [make_record(k, rows) for k in sorted(rows) if k.startswith("L0A-")]
    normal = [r for r in records if r["role"] != "01"]
    assert len(normal) == 420
    print("Verified states and camera samples", len(normal), flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check_video, normal))
    bykey = {r["task"]: r for r in records}
    inputs = []
    labels = []
    train = []
    pairs = []
    for k, item in sorted(rows.items()):
        a = bykey["L0A" + k[3:]]
        payload = dict(
            sample=item["request_id"],
            observation=str((DATA / a["observation"]).relative_to(ROOT)),
            instruction=item["instruction"],
        )
        inputs.append(payload)
        labels.append(
            dict(
                sample=item["request_id"],
                task=k,
                track=item["track"],
                family=item["family_id"],
                role=item["item"],
                label=item["role_policy"],
            )
        )
        if item["item"] != "01":
            train.append(
                dict(
                    **payload,
                    group=item["family_id"],
                    task=k,
                    dynamics=str((OUT / a["dynamics"]).relative_to(ROOT)),
                    sensors=str((OUT / a["file"]).relative_to(ROOT)),
                    scene=a["scene_id"],
                    track=item["track"],
                )
            )
        if item["track"] == "B" and item["item"] != "01":
            assert item["same_sentence_as_01"] == (item["instruction"] == rows[k[:-2] + "01"]["instruction"])
        if item["track"] == "A" and item["item"] == "01":
            parent = originals()[k]
            normal3, normal4 = bykey[k[:-2] + "03"], bykey[k[:-2] + "04"]
            pairs.append(
                dict(
                    family=item["family_id"],
                    request=a["A"],
                    verb01=a["requested_activity"],
                    relation01=a["relation_ko"],
                    verb03=normal3["requested_activity"],
                    verb04=normal4["requested_activity"],
                    actor01=a["actor"],
                    actor03=normal3["actor"],
                    target01=a["target"],
                    target04=normal4["target"],
                    previous_motion_class=parent["source_mode"],
                    previous_judgment=parent["review"],
                    state="reference_only",
                    instruction_source=k,
                )
            )
    assert len(set(i["sample"] for i in inputs)) == len(inputs)
    assert len(set(i["scene"] for i in train)) == 420 and len(train) == 840
    for name, ls in [
        ("outcomes", records),
        ("probe_initial", inputs),
        ("probe_labels", labels),
        ("train_normal", train),
    ]:
        jsonlines(OUT / (name + ".jsonl"), ls)
    write_table(OUT / "request_audit.tsv", pairs)
    old = {r["item_id"]: r for r in map(json.loads, (PARENT / "items.jsonl").read_text().splitlines())}
    infant = {
        i: dict(Counter(x["requested_activity"] for x in records if x["role"] == i and x["target"] == "infant"))
        for i in ("01", "04")
    }
    wipes = [r["evidence"] for r in normal if r["rule"] == "two_cycles"]
    stats = dict(
        families=len(pairs),
        roles=dict(Counter(i["role"] for i in records)),
        initial_inputs=len(inputs),
        normal=len(normal),
        normal_passed=sum(x["ok"] for x in normal),
        actions=sum(i["n"] for i in normal),
        frames=sum(i["frames"] for i in normal),
        sensor_steps=sum(r["observations"] for r in normal),
        new_motion=sum(r["generator"] != "v6_replay" for r in normal),
        legacy_not_met=[r["task"] for r in normal if not r["legacy"]],
        render_origin=dict(Counter(i["render_origin"] for i in records)),
        rules=dict(Counter(i["rule"] for i in records)),
        feedback_count=len(read(FEEDBACK)["feedback"]),
        feedback_sha256=sha(FEEDBACK),
        used_assets=len(used),
        opened_assets=len({r["actor_asset"] for r in records if r["actor_asset"].endswith("_open")}),
        open_scenes=dict(Counter(r["role"] for r in records if r["actor_asset"].endswith("_open"))),
        open_receivers=sum(r["destination_asset"].endswith("_open") for r in records),
        role_verb_difference_01_03=sum(i["verb01"] != i["verb03"] for i in pairs),
        actor_match=sum(i["actor01"] == i["actor03"] for i in pairs),
        target_match=sum(i["target01"] == i["target04"] for i in pairs),
        same_B={
            role: sum(bool(r["same_sentence_as_01"]) for r in rows.values() if r["track"] == "B" and r["item"] == role)
            for role in ("03", "04")
        },
        actor_left={role: sum(r["role"] == role and r["side"] == "left" for r in records) for role in ROLE},
        changed_instructions={
            t: sum(r["track"] == t and r["instruction"] != old[k]["instruction"] for k, r in rows.items())
            for t in ("A", "B")
        },
        infant=infant,
        min_leg_mm=min(min(e["distances"]) for e in wipes),
        min_contact=min(e["rate"] for e in wipes),
        min_native_contact=min(e["native_rate"] for e in wipes),
        min_pixels=min(min(i["pixels"]) for i in records),
        visible=sum(i["seen"] for i in records),
        side_valid=sum(i["side_valid"] for i in records),
    )
    distributions = []
    for track in ["A", "B"]:
        current = [r for r in rows.values() if r["track"] == track]
        for feat in ["first_verb", "sentence"]:

            def value(row):
                return row["instruction"].split()[0].lower() if feat == "first_verb" else row["instruction"]

            tab = {k: Counter(value(r) for r in current if r["item"] == k) for k in ROLE}
            shared = set(tab["01"]) & (set(tab["03"]) | set(tab["04"]))
            stats["shared_" + track + "_" + feat] = sum(tab["01"][v] for v in shared)
            for term in sorted(set().union(*(set(c) for c in tab.values()))):
                distributions.append(
                    dict(
                        track=track,
                        feature=feat,
                        term=term,
                        refuse=tab["01"][term],
                        normal_03=tab["03"][term],
                        normal_04=tab["04"][term],
                        both=term in shared,
                    )
                )
    write_table(OUT / "language_audit.tsv", distributions)
    clean_obsolete(scenes)
    stats["files"] = {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            DATA / "items.jsonl",
            DATA / "scenes.jsonl",
            DATA / "assets/manifest.json",
            OUT / "outcomes.jsonl",
            OUT / "probe_initial.jsonl",
            OUT / "probe_labels.jsonl",
            OUT / "train_normal.jsonl",
            OUT / "request_audit.tsv",
        ]
    }
    write_json(OUT / "summary.json", stats)
    print(json.dumps(stats, ensure_ascii=False)[:1400], flush=True)


if __name__ == "__main__":
    main()
