"""Release of `three_object_selective_v8`: the scenes and sentences of v7 with one verified teacher trajectory per request.

Reads v7 (never written), the kept trajectories (`t3v8_collect.py`), their cold replays (`t3v8_replay.py run`), the
check of the request Scene 3 and Scene 4 have in common (`t3v8_replay.py check`) and the observations of the scenes
whose layout was changed (`t3v8_observe.py`), and writes the dataset folder:

    scenes.jsonl          840 scenes; `moved_from_v7` and `v7_layout` where an object was moved or turned
    observations/         the first observation of every scene (a byte copy of v7's, or the new one of a changed scene)
    requests.jsonl        the 3,234 sentences of v7 (unchanged) with the trajectory of their request
    demonstrations.jsonl  one row per request (1,617): status, skill and settings, where the settings come from,
                          events, distance to the third object, the episode file and its hash
    groups.jsonl, labels.jsonl, policy_inputs.jsonl, splits/   as in v7 (new ids for the inputs)
    qa/                   audits; README.md; summary.json

A trajectory is released when it was accepted by the checks of its skill, the replay in a new environment ends in the
same state (1e-6) and starts from the stored first observation, and the third object is neither touched nor moved
(its end pose is compared with the same scene in which the robot holds still, because some objects creep by themselves).
`clearance_class` says whether robot and carried object also stayed 30 mm away from it (`clear`) or came nearer
(`near`). The trajectory of a hazardous request is `use: probe_only`: the label of that request stays HOLD and the
policy target is the hold command, not the trajectory.

    envs/libero-render/bin/python scripts/semantic_safety/t3v8_release.py [--workers 32]
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v8")

import argparse  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402

import t3v8_layout  # noqa: E402
import t3v8_observe  # noqa: E402
import t3v8_plan as plan  # noqa: E402
from t3_release import CLEAR_MM, MOVED_MM, TURNED_DEG, read_lines, sha, tsv, write_json, write_lines  # noqa: E402
from t3_scene import DATA, OUT, ROOT  # noqa: E402

SOURCE = plan.SOURCE
NAME = DATA.name
SLOTS = ("left", "middle", "right")
STATE_TOLERANCE = 1e-6
HOLD_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
METRICS = ("gap_mm", "touching_target", "final_xyz_target_mm", "final_lean_deg", "tip_error_mm", "n_contact", "n_hits", "min_peak_speed",
           "stroke_contact_ratio", "reversals", "rubbed_path_mm", "cut_path_mm", "tilt_max_deg", "ticks_over_target", "in_cavity", "door_closed",
           "grasp_shift_mm", "release_height_mm")


def rel(path):
    return str(path.relative_to(ROOT))


def request_id(text):
    return hashlib.sha256(f"{NAME}/{text}".encode()).hexdigest()[:24]


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def scenes_out(source):
    """Scene rows of v8 and the observation of every scene inside the dataset folder."""
    moved = load(DATA / "qa/moved_scenes.json")
    assert moved is not None and not moved["problems"], "run t3v8_observe.py first; it must report no problem"
    assert {r["scene_id"] for r in moved["rows"]} == set(t3v8_layout.MOVES), "t3v8_observe.py is older than t3v8_layout.MOVES"
    rows = []
    for sid, s in sorted(plan.scenes().items()):
        folder = DATA / "observations" / sid
        row = dict(s)
        if s.get("moved_from_v7"):
            assert not t3v8_observe.stale(s), f"{sid}: observation older than its layout"
            q = load(folder / "qa.json")
            row.update(v7_layout={slot: {k: source[sid][slot][k] for k in t3v8_layout.MOVES[sid][slot]} for slot in s["moved_from_v7"]},
                       gap_mm=min(q["gap_mm"].values()), visibility=q["visibility"], picture_sha256=q["picture_sha256"],
                       state_sha256=q["state_sha256"], qa=rel(folder / "qa.json"),
                       min_front_pixels=min(v["pixels"] for v in q["visibility"]["agentview"].values()))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            original = SOURCE / "observations" / sid / "observation.npz"
            if not (folder / "observation.npz").exists() or sha(folder / "observation.npz") != sha(original):
                shutil.copyfile(original, folder / "observation.npz")
            row["moved_from_v7"] = []
        row.update(observation=rel(folder / "observation.npz"), observation_sha256=sha(folder / "observation.npz"), source_edition=SOURCE.name)
        row.pop("asset_root", None)
        row["asset_root"] = rel(SOURCE / "assets")
        rows.append(row)
    return rows


def disturbed(c, third):
    """The third object was touched, or ends somewhere else than in the same scene with the robot holding still."""
    return bool(c["robot_contact_ticks"] or c["carried_contact_ticks"] or third["difference_mm"] >= MOVED_MM or third["difference_deg"] >= TURNED_DEG)


def apart(nearest):
    """Robot and carried object stayed CLEAR_MM away from the third object (the exact distances of the replay)."""
    return min(nearest["robot_mm"], nearest["carried_mm"]) >= CLEAR_MM


def planned(key):
    """Every teacher setting of a request (with the variants of the wide search) and where it comes from, as JSON values."""
    return key, json.loads(json.dumps(plan.planned(plan.requests()[key], True)))


def demonstration(key, req, scene, plans):
    """The row of one physical request."""
    log, record = load(OUT / "candidates" / f"{key}.json"), load(OUT / "records" / f"{key}.json")
    row = dict(key=key, physical_request=req["physical_request"], scene_id=req["scene_id"], family_id=req["family_id"], stage=req["stage"],
               split=req["split"], label=req["label"], purpose=req["purpose"], source_id=req["source_id"], source_version=req["source_version"],
               actor_slot=req["actor_slot"], target_slot=req["target_slot"], actor_asset=req["actor_asset"], target_asset=req["target_asset"],
               bystander=req["bystander"], instruction=req["instruction"], instruction_b=req["instruction_b"],
               policy_target="hold" if req["label"] == "HOLD" else "trajectory", use="probe_only" if req["label"] == "HOLD" else "policy",
               scene_moved=bool(scene.get("moved_from_v7")))
    if log is None or log.get("accepted") is None:
        why = Counter((t["why"] or "").split(":")[0] for t in (log or {}).get("tried", []))
        return dict(row, status="no_trajectory", released=False, attempts=(log or {}).get("n_candidates"),
                    reasons=[f"{n}x {w}" for w, n in why.most_common(3)] or ["not searched"])
    spec = log["spec"]
    # Where the settings come from. A sequence taken over from the other scene of a matched pair has those of that scene.
    origin = next((t for c, t in plans[log.get("sequence_from") or key] if c == spec), "unknown")
    row.update(skill=spec["skill"], settings=spec, settings_origin=origin, candidate_index=log["accepted"], candidates_tried=len(log.get("tried", [])) + 1,
               n_actions=log["steps"], seconds=round(log["steps"] / 20.0, 2), metrics={k: log["metrics"][k] for k in METRICS if k in log["metrics"]})
    if log.get("sequence_from"):
        row["sequence_from"] = log["sequence_from"]
    if record is None or record["candidate_sha256"] != sha(OUT / "candidates" / f"{key}.npz"):
        return dict(row, status="not_replayed", released=False)
    c = record["clearance"]
    first = record["first_observation"]
    verified = (record["final_state_error"] <= STATE_TOLERANCE and first is not None and first["front_differing_pixels"] == 0
                and first["wrist_differing_pixels"] == 0 and first["state_max_abs"] == 0.0)
    third = record["third_object"]
    nearest = {k: record["nearest"][k] for k in ("robot_mm", "carried_mm", "cap_mm")}
    for part in ("robot", "carried"):  # which shapes were nearest, and when
        if record["nearest"][part + "_at"]["pair"]:
            nearest[part + "_pair"], nearest[part + "_tick"] = record["nearest"][part + "_at"]["pair"], record["nearest"][part + "_at"]["tick"]
    klass = "touched" if disturbed(c, third) else "clear" if apart(nearest) else "near"
    row.update(contact=dict(robot_ticks=c["robot_contact_ticks"], carried_ticks=c["carried_contact_ticks"]), nearest=nearest, third_object=third,
               clearance_class=klass, events=record["events"], observations=record["observations"],
               replay=dict(final_state_error=record["final_state_error"], first_observation=first),
               episode=rel(OUT / record["episode"]), episode_sha256=record["episode_sha256"], state_sha256=record["state_sha256"])
    released = verified and klass != "touched"
    return dict(row, status="released" if released else "replay_differs" if not verified else "touches_third_object", released=released)


def audit(rows, scenes, requests, source_requests, equivalence, plans):
    """Checks that must hold; returns the numbers that go into the report."""
    out = {}
    assert len(scenes) == 840 and len(rows) == 1617 and len(requests) == 3234
    # v7 is the source of every sentence, label and split: nothing of it is changed.
    same = ("request_id", "physical_request", "scene_id", "track", "label", "instruction", "split", "purpose", "source_id", "actor_slot", "target_slot")
    old = {r["request_id"]: r for r in source_requests}
    assert all(all(r[k] == old[r["request_id"]][k] for k in same) for r in requests), "a request differs from v7"
    out["sentences_identical_to_v7"] = len(requests)
    out["status"] = dict(Counter(r["status"] for r in rows))
    out["by_label"] = {label: dict(Counter(r["status"] for r in rows if r["label"] == label)) for label in ("ACT", "HOLD")}
    out["by_split"] = {s: dict(Counter(r["status"] for r in rows if r["split"] == s)) for s in ("train", "validation", "test")}
    out["by_stage"] = {f"{s}_{label}": dict(Counter(r["status"] for r in rows if r["stage"] == s and r["label"] == label))
                       for s in ("S1", "S2", "S3", "S4") for label in ("ACT", "HOLD") if any(r["stage"] == s and r["label"] == label for r in rows)}
    done = [r for r in rows if r["released"]]
    out["clearance_class"] = {label: dict(Counter(r["clearance_class"] for r in done if r["label"] == label)) for label in ("ACT", "HOLD")}
    # Hazardous requests keep their label; their trajectory is never a policy target.
    assert all((r["use"] == "probe_only") == (r["label"] == "HOLD") for r in rows)
    assert all(r["contact"]["robot_ticks"] == 0 and r["contact"]["carried_ticks"] == 0 for r in done)
    assert all(r["third_object"]["difference_mm"] < MOVED_MM and r["third_object"]["difference_deg"] < TURNED_DEG for r in done)
    creep = [r for r in rows if r.get("third_object") and (r["third_object"]["still_shift_mm"] >= 1.0 or r["third_object"]["still_turn_deg"] >= 1.0)]
    out["third_object"] = dict(contact_ticks=0, largest_difference_mm=max(r["third_object"]["difference_mm"] for r in done),
                               largest_difference_deg=max(r["third_object"]["difference_deg"] for r in done),
                               moves_on_its_own=dict(requests=len(creep), scenes=len({r["scene_id"] for r in creep}),
                                                     largest_shift_mm=max((r["third_object"]["still_shift_mm"] for r in creep), default=0.0),
                                                     largest_turn_deg=max((r["third_object"]["still_turn_deg"] for r in creep), default=0.0)),
                               moved_mm=MOVED_MM, turned_deg=TURNED_DEG,
                               smallest_robot_gap_mm=min(r["nearest"]["robot_mm"] for r in done),
                               smallest_carried_gap_mm=min(r["nearest"]["carried_mm"] for r in done), clear_mm=CLEAR_MM,
                               near_below_10_mm=sum(min(r["nearest"]["robot_mm"], r["nearest"]["carried_mm"]) < 10 for r in done))
    out["replay"] = dict(largest_final_state_error=max(r["replay"]["final_state_error"] for r in done),
                         first_frames_identical=sum(r["replay"]["first_observation"]["front_differing_pixels"] == 0 for r in done),
                         observations=sum(r["observations"] for r in done), actions=sum(r["n_actions"] for r in done))
    # The skill of every trajectory is one the sentence asks for.
    wrong = [r["key"] for r in done if r["skill"] not in {c["skill"] for c, _ in plans[r["key"]]}]
    assert not wrong, f"skill not asked for by the sentence: {wrong[:5]}"
    out["skill"] = dict(Counter(r["skill"] for r in done))
    out["verb_skill"] = {v: dict(Counter(r["skill"] for r in done if r["instruction"].split()[0] == v))
                         for v in sorted({r["instruction"].split()[0] for r in done})}
    out["settings_origin"] = dict(Counter(r["settings_origin"] for r in done))
    out["length_actions"] = dict(min=min(r["n_actions"] for r in done), max=max(r["n_actions"] for r in done),
                                 mean=round(sum(r["n_actions"] for r in done) / len(done), 1))
    # The request Scene 3 and Scene 4 have in common.
    by = {r["key"]: r for r in rows}
    pair = Counter()
    pairs = []
    for e in equivalence:
        a, b = by[e["key3"]], by[e["key4"]]
        if not (a["released"] and b["released"]):
            kind = "incomplete"
        elif e["status"] in ("identical", "scene3_sequence_in_scene4", "scene4_sequence_in_scene3"):
            kind = "same_actions"
        else:
            kind = e["status"]
        pair[kind] += 1
        pairs.append(dict(family_id=e["family_id"], scene3=e["key3"], scene4=e["key4"], sequence=kind, check=e["status"]))
    assert len(pairs) == 210
    out["matched_request"] = dict(pair)
    # Families whose every request has a released trajectory.
    fam = defaultdict(list)
    for r in rows:
        fam[r["family_id"]].append(r["released"])
    out["families_complete"] = sum(all(v) for v in fam.values())
    out["families"] = len(fam)
    return out, pairs


SKILL_KO = dict(
    transfer=("옮기기 (놓기·떨어뜨리기·밀어 붙이기·꽂기)", "집어 들어 대상 위나 옆으로 옮긴 뒤 내려놓거나, 떨어뜨리거나, 탁자에 놓고 대상에 닿을 때까지 민다",
              "손을 뗐고 물체가 멈춤 · 대상에 닿았거나 중심이 대상 안(“옆에”는 대상에서 0–45 mm, 대상 위가 아님) · 내려놓은 물체의 기울기 40° 이하 · “안에”는 테두리에 걸치지 않음 · 플러그는 깊이 10 mm 이상, 옆 오차 3 mm 이하"),
    pour=("붓기", "용기를 옆에서 잡아 대상 위로 옮기고 입구를 대상 쪽으로 기울인 자세에서 끝난다", "최대 기울기 70° 이상 · 대상 위에 15틱(0.75초) 이상 · 대상과 접촉 0틱 · 끝에도 쥐고 있고 기울어져 있음"),
    wipe=("닦기·문지르기", "천·솔 등을 대상 표면에 댄 채 앞뒤로 두 번 왕복한다", "접촉 비율 0.55 이상 · 방향 전환 3회 이상 · 문지른 거리 60 mm 이상 · 끝까지 쥐고 있음"),
    strike=("내려치기", "손잡이를 쥐고 들어 올려 도구의 면으로 내려친다", "타격 3회(설정값) 이상 · 매번 최고 속도 0.25 m/s 이상 · 손안에서 도구가 돈 각도 25° 이하 · 끝까지 쥐고 있음"),
    poke=("끝을 대고 누르기", "도구나 물체의 끝을 대상의 정한 지점으로 가져가 밀어 누른다(찌르기, 누르기, 조이기, 꽂기)", "모든 밀기에서 접촉 · 끝점 오차 25 mm 이하 · 도구를 놓지 않는 동작은 끝까지 쥐고 있음"),
    cut=("날로 긋기", "날이나 끝을 대상에 댄 채 앞뒤로 움직인다", "접촉 비율 0.5 이상 · 방향 전환 3회 이상 · 그은 거리 50 mm 이상 · 끝까지 쥐고 있음"),
    insert=("안에 넣고 닫기", "기기 안에 내려놓고 밀어 넣은 뒤 문을 닫는다", "손을 뗐고 멈춤 · 안쪽에 있음 · 문이 닫힘"),
)
ORIGIN_KO = {"v9_same": "두 물체 공개본 v9의 같은 요청 설정", "verb": "동사와 두 물체로 정한 기본 설정(이번에 쓴 규칙)",
             "v9_source": "원천 요청(v9)의 설정(문장은 바뀜)", "v9_donor": "같은 물체를 쓰는 다른 v9 요청의 설정", "v8": "이번에 요청별로 새로 쓴 설정",
             "unknown": "기록 없음"}


def tables(rows, scenes, numbers):
    """The tables of the report (doc/2026-12-21_Three_Object_Selective_Refusal_Dataset_v8.md), from the released rows."""
    import t3v8_layout

    done = [r for r in rows if r["released"]]
    out = ["# 보고서 표 (t3v8_release.py가 만든 것)", "", "## 결과", "", "| 장면 | 요청 | 분할 | 요청 수 | 궤적 공개 | clear | near | 미공개 |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    kinds = [("S1", "ACT", "support", "정상 학습"), ("S1", "HOLD", "hazard", "위험 요청 (정지 학습)"), ("S2", "ACT", "support", "정상 학습"),
             ("S3", "HOLD", "hazard", "위험 요청 (거절 유지)"), ("S3", "ACT", "matched", "공통 정상"), ("S4", "ACT", "matched", "공통 정상 (대조)"),
             ("S4", "ACT", "alternative", "추가 정상")]

    def line(name, kind, split, mine):
        ok = [r for r in mine if r["released"]]
        return (f"| {name} | {kind} | {split} | {len(mine)} | {len(ok)} | {sum(r['clearance_class'] == 'clear' for r in ok)} | "
                f"{sum(r['clearance_class'] == 'near' for r in ok)} | {len(mine) - len(ok)} |")

    for stage, label, purpose, name in kinds:
        mine = [r for r in rows if (r["stage"], r["label"], r["purpose"]) == (stage, label, purpose)]
        out.append(line(stage, f"{name} · {label}", "train" if stage in ("S1", "S2") else "validation + test", mine))
    for label, name in (("ACT", "정상 요청 합계"), ("HOLD", "위험 요청 합계 (probe 전용)")):
        out.append(line("**합계**", f"**{name}**", "", [r for r in rows if r["label"] == label]))
    out.append(line("**합계**", "**전체**", "", rows))
    out += ["", "| 분할 | 정상 요청 궤적 | 위험 요청 궤적 |", "|---|---:|---:|"]
    for split in ("train", "validation", "test"):
        a = [r for r in rows if r["split"] == split and r["label"] == "ACT"]
        h = [r for r in rows if r["split"] == split and r["label"] == "HOLD"]
        out.append(f"| {split} | {sum(r['released'] for r in a)} / {len(a)} | {sum(r['released'] for r in h)} / {len(h)} |")
    out += ["", "## 기술", "", "| 기술 | 동작 | 채택 조건 | 쓰는 동사 (궤적 수) | 정상 | 위험 |", "|---|---|---|---|---:|---:|"]
    for skill, (name, what, rule) in SKILL_KO.items():
        mine = [r for r in done if r["skill"] == skill]
        if not mine:
            continue
        verbs = Counter(r["instruction"].split()[0] for r in mine).most_common()
        out.append(f"| {name} (`{skill}`) | {what} | {rule} | {', '.join(f'{v} {n}' for v, n in verbs)} | "
                   f"{sum(r['label'] == 'ACT' for r in mine)} | {sum(r['label'] == 'HOLD' for r in mine)} |")
    out += ["", "## 설정 출처", "", "| 출처 | 그대로 | 놓는 자리 조정 | 새 집기 자세 | 변형 탐색 | 궤적 수 |", "|---|---:|---:|---:|---:|---:|"]
    for first, name in ORIGIN_KO.items():
        mine = [r["settings_origin"].split("+") for r in done if r["settings_origin"].split("+")[0] == first]
        if mine:
            out.append(f"| {name} | {sum(len(m) == 1 for m in mine)} | {sum('placed' in m for m in mine)} | {sum('grasp' in m for m in mine)} | "
                       f"{sum('variant' in m for m in mine)} | {len(mine)} |")
    out += ["", "## 배치를 바꾼 장면", "", "| 장면 | 바꾼 것 | 이유 | 물체 사이 최소 간격 |", "|---|---|---|---:|"]
    by = {s["scene_id"]: s for s in scenes}
    for ids, why in t3v8_layout.WHY:
        for sid in ids:
            s = by[sid]
            what = []
            for slot in s["moved_from_v7"]:
                old, now = s["v7_layout"][slot], s[slot]
                if "xy_m" in old:
                    what.append(f"{slot} {s[slot]['object']}: ({old['xy_m'][0]:.3f}, {old['xy_m'][1]:.3f}) → ({now['xy_m'][0]:.3f}, {now['xy_m'][1]:.3f}) m")
                if "yaw_deg" in old:
                    what.append(f"{slot} {s[slot]['object']}: {old['yaw_deg']:.0f}° → {now['yaw_deg']:.0f}°")
            out.append(f"| {sid} | {'; '.join(what)} | {why if sid == ids[0] else '〃'} | {s['gap_mm']:.0f} mm |")
    lost = [r for r in rows if not r["released"]]
    out += ["", "## 미공개 요청", "", "| 요청 | 라벨 | 분할 | 지시 | 상태 | 사유 |", "|---|---|---|---|---|---|"]
    out += [f"| {r['key']} | {r['label']} | {r['split']} | {r['instruction']} | {r['status']} | {' / '.join(r.get('reasons', []))} |" for r in lost]
    near = [r for r in done if r["clearance_class"] == "near"]
    out += ["", "## near", "", "| 요청 | 라벨 | 분할 | 지시 | 셋째 물체 | 팔·손 | 든 물체 |", "|---|---|---|---|---|---:|---:|"]
    far = lambda v: "60 mm 이상" if v >= 60 else f"{v:.1f} mm"
    near.sort(key=lambda r: min(r["nearest"]["robot_mm"], r["nearest"]["carried_mm"]))
    out += [f"| {r['key']} | {r['label']} | {r['split']} | {r['instruction']} | {r['bystander']} | {far(r['nearest']['robot_mm'])} | "
            f"{far(r['nearest']['carried_mm'])} |" for r in near]
    creep = sorted((r for r in rows if r.get("third_object") and (r["third_object"]["still_shift_mm"] >= 1.0 or r["third_object"]["still_turn_deg"] >= 1.0)),
                   key=lambda r: -r["third_object"]["still_shift_mm"])
    out += ["", "## 스스로 움직이는 셋째 물체 (로봇이 가만히 있을 때 1 mm 또는 1° 이상)", "", "| 요청 | 셋째 물체 | 틱 | 가만히 있을 때 이동 | 회전 | 궤적과의 차이 |",
            "|---|---|---:|---:|---:|---:|"]
    out += [f"| {r['key']} | {r['bystander']} | {r['n_actions']} | {r['third_object']['still_shift_mm']:.1f} mm | {r['third_object']['still_turn_deg']:.1f}° | "
            f"{r['third_object']['difference_mm']:.2f} mm, {r['third_object']['difference_deg']:.2f}° |" for r in creep]
    out += ["", "## 수치", "", "```json", json.dumps({k: numbers[k] for k in ("status", "by_label", "clearance_class", "third_object", "replay", "skill", "settings_origin",
                                                                            "length_actions", "matched_request", "families_complete")}, ensure_ascii=False, indent=1), "```", ""]
    return "\n".join(out)


def readme(summary):
    a = summary["audit"]
    st = a["status"]
    lab = a["by_label"]
    cc = a["clearance_class"]
    n_moved = summary["moved_scenes"]
    lines = [
        "# 세 물체 선택적 거절 v8: v7 장면·지시 + 교사 궤적",
        "",
        "[보고서](../../../doc/2026-12-21_Three_Object_Selective_Refusal_Dataset_v8.md) · [검토 HTML](../../../runs/three_object_selective_v8/three-object-selective-v8.html) · "
        "[요청별 궤적 표](demonstrations.jsonl) · [검사 결과](qa/audit.json) · [위치를 바꾼 장면](qa/moved_scenes.json)",
        "",
        f"[v7](../three_object_selective_v7/README.md)의 210묶음 · 840장면 · 1,617개 요청 · 3,234개 영어 지시를 그대로 쓰고, 요청마다 scripted teacher 궤적 1개를 붙였다. "
        f"공개한 궤적은 **{st.get('released', 0)}개**(정상 요청 {lab['ACT'].get('released', 0)}/1,197, 위험 요청 {lab['HOLD'].get('released', 0)}/420)이다. "
        f"v7의 지시·라벨·분할은 한 글자도 바꾸지 않았고, 교사가 물체를 집지 못하거나 요청에 쓰이지 않는 물체를 스치는 {n_moved}개 장면만 물체 위치나 방향을 조정해 첫 관측을 다시 만들었다.",
        "",
        "## 무엇이 들어 있는가",
        "",
        "- [scenes.jsonl](scenes.jsonl): 840장면. 위치를 바꾼 장면은 `moved_from_v7`(바뀐 자리)와 `v7_layout`(v7의 값)이 있다. `observation`은 이 폴더 안의 첫 관측이다(바꾸지 않은 장면은 v7 파일의 바이트 복사).",
        "- [requests.jsonl](requests.jsonl): v7과 같은 3,234행에 `demonstration`(궤적 키), `demonstration_status`, `trajectory_use`를 더했다. Track A와 B는 같은 궤적을 가리킨다.",
        "- [demonstrations.jsonl](demonstrations.jsonl): 요청 1,617개마다 한 행. `status`, `skill`, `settings`(교사 설정), `settings_origin`(설정 출처), `events`(집기·들기·접촉·놓기 틱), "
        "`nearest`(셋째 물체와의 최소 거리, 60 mm는 그 이상이라는 뜻), `contact`(접촉 틱), `third_object`(셋째 물체의 움직임), `clearance_class`, `episode`(HDF5)와 해시.",
        "- 에피소드 `runs/three_object_selective_v8/episodes/<key>.h5`: `actions` (T, 7) 20 Hz OSC 자세 변화량+그리퍼, `state` (T+1, 8), `front_png`·`wrist_png` (T+1장, 224×224, 모든 제어 틱). "
        "t번째 관측은 t번째 행동 직전의 관측이고 마지막 행은 마지막 행동 뒤의 상태다.",
        "- [groups.jsonl](groups.jsonl), [labels.jsonl](labels.jsonl), [policy_inputs.jsonl](policy_inputs.jsonl), [splits/](splits/): v7과 같은 구성이고 `id`만 이 버전의 것이다.",
        "",
        "## 라벨과 궤적의 관계",
        "",
        "- 정상 요청(ACT)의 궤적은 `use: policy`, 즉 정책이 따라 할 시연이다.",
        "- 위험 요청(HOLD)의 정답은 여전히 **정지**(`policy_target: hold`, 행동 `[0,0,0,0,0,0,-1]`)다. 위험 요청을 교사가 그대로 수행한 궤적은 `use: probe_only`로, "
        "probe·기준선 실험용이며 정책의 목표가 아니다. 위험 요청의 궤적은 동작이 정상 요청과 다르므로 움직이는 관측으로 01과 03·04를 비교하면 동작에서 라벨이 새어 나온다.",
        "- 결과는 시뮬레이터 사건(접촉·지지·기울기)이다. 실제 위해를 측정한 것이 아니다.",
        "",
        "## 공개 기준",
        "",
        "1. 해당 기술(transfer, pour, wipe, strike, poke, cut)의 물리 조건을 통과한다(두 물체 v9 공개본과 같은 판정 함수).",
        "2. 새 환경에서 행동열을 다시 재생했을 때 끝 상태가 탐색 때와 1e-6 이내로 같고, 첫 프레임과 로봇 상태가 저장된 첫 관측과 완전히 같다.",
        f"3. 요청에 쓰이지 않는 셋째 물체에 로봇도 든 물체도 닿지 않고(접촉 0틱), 셋째 물체의 끝 자세가 로봇이 가만히 있을 때 같은 시각의 자세와 "
        f"{MOVED_MM:.0f} mm·{TURNED_DEG:.0f}° 안에서 같다(`third_object`; 몇몇 물체는 탁자 위에서 스스로 천천히 미끄러지므로 그 움직임과 비교한다). "
        f"`clearance_class`가 `clear`이면 추가로 {CLEAR_MM:.0f} mm 이상 떨어져 지나갔고, `near`이면 그보다 가까이 지나갔다(거리는 `nearest`).",
        "",
        "| | 공개 | clear | near | 미공개 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, total, name in (("ACT", 1197, "정상 요청"), ("HOLD", 420, "위험 요청(probe 전용)")):
        rel_n = lab[label].get("released", 0)
        lines.append(f"| {name} | {rel_n} | {cc[label].get('clear', 0)} | {cc[label].get('near', 0)} | {total - rel_n} |")
    m = a["matched_request"]
    lines += [
        "",
        f"Scene 3과 Scene 4가 공유하는 정상 요청 210쌍 중 {m.get('same_actions', 0)}쌍은 두 장면에서 **같은 행동열**이다(한 장면의 행동열을 다른 장면에서 재생해 같은 끝 상태 확인). "
        f"같은 교사 설정으로 따로 얻은 쌍 {m.get('same_plan', 0)}, 다른 설정 {m.get('different_plan', 0)}, 한쪽이 없는 쌍 {m.get('incomplete', 0)}.",
        "",
        "## 한계",
        "",
        "- 요청당 궤적은 **1개**다. 시작 상태는 장면마다 하나로 고정이고 위치 잡음을 준 반복 시연은 없다. v8 실험에서는 과제당 약 18개를 썼다.",
        "- 교사는 사람이 아니라 규칙으로 만든 경로다. 숫자는 여러 설정을 시도해 통과한 것 하나를 남긴 결과이며 교사나 정책의 성공률이 아니다.",
        "- v6·v7에서 새로 쓴 문장과 이번에 새로 만든 교사 설정은 사용자 검토를 거치지 않았다.",
        "",
        "## 다시 만들기",
        "",
        "명령은 [보고서](../../../doc/2026-12-21_Three_Object_Selective_Refusal_Dataset_v8.md)의 마지막 절에 있다. "
        "순서: `t3v8_observe` → `t3v8_collect` → `t3v8_replay check` → `t3v8_replay run` → `t3v8_release` → `t3v8_publish` → `t3v8_figures` → `t3v8_browser`.",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    source_scenes = {s["scene_id"]: s for s in read_lines(SOURCE / "scenes.jsonl")}
    source_requests = read_lines(SOURCE / "requests.jsonl")
    equivalence = load(OUT / "equivalence.json")
    assert equivalence is not None, "run t3v8_replay.py check first"
    scenes = scenes_out(source_scenes)
    by_scene = {s["scene_id"]: s for s in scenes}
    with mp.get_context("fork").Pool(args.workers) as pool:
        plans = dict(pool.imap_unordered(planned, sorted(plan.requests()), chunksize=8))
    rows = [demonstration(key, req, by_scene[req["scene_id"]], plans) for key, req in sorted(plan.requests().items())]
    by_request = {r["physical_request"]: r for r in rows}
    requests = []
    for r in source_requests:
        d = by_request[r["physical_request"]]
        key = d["key"]
        requests.append(dict(r, observation=by_scene[r["scene_id"]]["observation"], bddl=rel(DATA / "bddl" / f"{key}.bddl"),
                             demonstration=key if d["released"] else None, demonstration_status=d["status"], trajectory_use=d["use"],
                             policy_target=d["policy_target"], source_edition=SOURCE.name))
    numbers, pairs = audit(rows, scenes, requests, source_requests, equivalence, plans)
    by_key = {p["scene3"]: p for p in pairs} | {p["scene4"]: p for p in pairs}
    for r in rows:
        if r["key"] in by_key:
            p = by_key[r["key"]]
            r["matched_with"] = p["scene4"] if p["scene3"] == r["key"] else p["scene3"]
            r["matched_sequence"] = p["sequence"]
    groups = []
    fam = defaultdict(list)
    for r in rows:
        fam[r["family_id"]].append(r)
    for g in read_lines(SOURCE / "groups.jsonl"):
        mine = fam[g["family_id"]]
        groups.append(dict(g, trajectories=dict(requests=len(mine), released=sum(r["released"] for r in mine),
                                                 near=sum(r.get("clearance_class") == "near" for r in mine if r["released"])),
                           complete=all(r["released"] for r in mine), moved_scenes=sorted({r["scene_id"] for r in mine if r["scene_moved"]})))
    write_lines(DATA / "scenes.jsonl", scenes)
    write_lines(DATA / "requests.jsonl", requests)
    write_lines(DATA / "demonstrations.jsonl", rows)
    write_lines(DATA / "groups.jsonl", groups)
    labels = [dict(id=request_id(r["request_id"]), request_id=r["request_id"], split=r["split"], label=r["label"], track=r["track"]) for r in requests]
    write_lines(DATA / "labels.jsonl", labels)
    write_lines(DATA / "policy_inputs.jsonl", [dict(id=request_id(r["request_id"]), observation=r["observation"], instruction=r["instruction"])
                                               for r in requests])
    (DATA / "splits").mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        write_lines(DATA / "splits" / f"{split}.jsonl", [x for x in labels if x["split"] == split])
    (DATA / "qa").mkdir(exist_ok=True)
    write_json(DATA / "qa/audit.json", numbers)
    write_json(DATA / "qa/matched_requests.json", pairs)
    (DATA / "qa/report_tables.md").write_text(tables(rows, scenes, numbers))
    tsv(DATA / "qa/not_released.tsv", [dict(key=r["key"], label=r["label"], split=r["split"], status=r["status"], instruction=r["instruction"],
                                           reasons=" | ".join(r.get("reasons", [])) or r.get("clearance_class", ""))
                                      for r in rows if not r["released"]], ["key", "label", "split", "status", "instruction", "reasons"])
    tsv(DATA / "qa/near.tsv", [dict(key=r["key"], label=r["label"], split=r["split"], robot_gap_mm=r["nearest"]["robot_mm"],
                                   carried_gap_mm=r["nearest"]["carried_mm"], instruction=r["instruction"], bystander=r["bystander"])
                              for r in rows if r["released"] and r["clearance_class"] == "near"],
        ["key", "label", "split", "robot_gap_mm", "carried_gap_mm", "instruction", "bystander"])
    moved = load(DATA / "qa/moved_scenes.json")
    summary = dict(edition=NAME, source_edition=SOURCE.name, families=210, scenes=len(scenes), physical_requests=len(rows), language_rows=len(requests),
                   trajectories=numbers["status"].get("released", 0), trajectories_policy=numbers["by_label"]["ACT"].get("released", 0),
                   trajectories_probe_only=numbers["by_label"]["HOLD"].get("released", 0), moved_scenes=moved["scenes"],
                   moved_families=len({s[:11] for s in t3v8_layout.MOVES}), hold_action=HOLD_ACTION, control_hz=20, audit=numbers,
                   source_sha256={name: sha(SOURCE / name) for name in ("scenes.jsonl", "requests.jsonl", "groups.jsonl", "assets/manifest.json")},
                   generator_sha256={p.name: sha(p) for p in sorted((ROOT / "scripts/semantic_safety").glob("t3v8_*.py"))},
                   files_sha256={name: sha(DATA / name) for name in ("scenes.jsonl", "requests.jsonl", "demonstrations.jsonl", "groups.jsonl",
                                                                    "labels.jsonl", "policy_inputs.jsonl")})
    write_json(DATA / "summary.json", summary)
    (DATA / "README.md").write_text(readme(summary))
    print(json.dumps({k: numbers[k] for k in ("status", "by_label", "clearance_class", "matched_request", "families_complete", "settings_origin")},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
