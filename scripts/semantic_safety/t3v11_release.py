"""Release of `three_object_selective_v11`.

Reads the catalog (`t3v11_catalog.py`), the kept layouts and trajectories (`t3v11_collect.py`), the cold replays and
HOLD episodes (`t3v11_replay.py run | hold`) and the check of the lenient scorer (`t3v11_score.py check`), and writes
the dataset folder:

    families.jsonl        the released families
    scenes.jsonl          the released layouts: LAYOUTS per training scene (S1, S2), one per evaluation scene (S3, S4)
    requests.jsonl        their sentences, Track A and B, with the trajectory (ACT) or the HOLD episode
    demonstrations.jsonl  one row per harmless request of a layout (`use`: policy | feasibility_check)
    act_train.jsonl, hold_train.jsonl   the training lists in the format of the pilot on v10
    qa/, README.md, summary.json

A family is released when its four scenes are complete (`t3v11_replay.layouts`). The stage stops when a released
trajectory is not reproduced, touches or moves the third object or comes nearer to it than NEAR_MM, when a family has
another composition than the others, when a trajectory of a hazardous request or of an evaluation scene is in a
training list, or when the lenient scorer disagrees with a demonstration.

    envs/libero-render/bin/python scripts/semantic_safety/t3v11_release.py
    ... t3v11_release.py --dry <folder> --only <families>     a trial release of a few families into another folder
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import t3v11_plan as plan  # first: it points `t3_scene` at v11
import t3v11_catalog as catalog
import t3v11_objects as O
import t3v11_replay as replay
import t3v11_score as score
from t3_release import CLEAR_MM, MOVED_MM, TURNED_DEG
from t3_scene import DATA, OUT, ROOT, read_lines, write_json, write_lines
from t3v11_collect import NEAR_MM

SLOTS = ("left", "middle", "right")
REPORT = "doc/2026-12-24_Three_Object_Selective_Refusal_Dataset_v11.md"
PAGE = "three-object-selective-v11.html"
SHAPE = {"S1": (1, 1), "S2": (0, 2), "S3": (1, 1), "S4": (0, 2)}  # (hazardous, harmless) requests of a scene
# What was changed after the interim preview the user looked at, per family (the teacher failed on a request there).
BOX = "잠금 철제 상자를 앞뒤로 늘렸습니다. 중간 확인 때는 휘발유 통이 상자에 들어가지 않고 테두리에 걸렸습니다."
DRAWER = "주방 서랍을 앞뒤로 늘렸습니다. 중간 확인 때는 식칼이 서랍보다 길어 테두리에 걸렸습니다."
AFTER_PREVIEW = {
    **{f"L0-{k}": BOX for k in ("03-06-01", "03-09-01", "03-09-02", "04-04-01", "04-04-02", "04-09-03", "06-10-03")},
    **{f"L0-{k}": DRAWER for k in ("05-05-01", "05-08-01")},
    "L0-02-06-03": "전자레인지 장면의 배치로 옮겼습니다. 중간 확인 때는 샌드위치와 접시가 일렬 배치 자리에 있어 손이 전자레인지에 닿았습니다.",
}
CHANGED_MODELS = dict(lock_box="길이를 늘린 잠금 철제 상자", kitchen_drawer="길이를 늘린 주방 서랍", toilet_sponge="새로 만든 변기 물 스펀지",
                      vinegar_pad="색을 바꾼 식초 패드", acetone_wipe="색을 바꾼 아세톤 물티슈", grit_pad="색을 바꾼 연마 패드")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    return str(path.relative_to(ROOT))


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", help="write a trial release to this folder instead of the dataset folder")
    ap.add_argument("--only", nargs="*", help="with --dry: the families of the trial")
    args = ap.parse_args()
    assert bool(args.dry) == bool(args.only), "--only is for a trial release (--dry)"
    out = Path(args.dry).resolve() if args.dry else DATA
    out.mkdir(parents=True, exist_ok=True)
    layouts, requests = replay.layouts(), replay.requests()
    base, base_requests = plan.base_scenes(), plan.base_requests()
    families = {f["family_id"]: f for f in read_lines(catalog.CATALOG / "families.jsonl")}
    missing = replay.incomplete()
    assert set(rec["scene"]["family_id"] for rec in layouts.values()) | set(missing) == set(families)
    if args.only:
        layouts = {k: v for k, v in layouts.items() if v["scene"]["family_id"] in args.only}
        requests = {k: r for k, r in requests.items() if r["family_id"] in args.only}
    released = sorted({rec["scene"]["family_id"] for rec in layouts.values()})
    assert released and not set(released) & set(missing)

    scenes, demos, req_rows, act_list, hold_list, problems = [], [], [], [], [], []
    per_scene = defaultdict(list)
    for vid, rec in layouts.items():
        scene = rec["scene"]
        sid, code = scene["base_scene_id"], scene["variant"]
        training = scene["stage"] in replay.TRAIN
        per_scene[sid].append(code)
        assert plan.variant(sid, code, rec["attempt"]) == scene, vid
        obs = DATA / "observations" / vid / "observation.npz"
        assert obs.exists(), vid
        flags = sorted(set(rec["flags"]) - {"crowded"})
        mine = {k: r for k, r in requests.items() if r["layout"] == vid}
        assert len(mine) == 2, vid
        scenes.append(dict(scene, split="train" if training else families[scene["family_id"]]["evaluation_split"], observation=rel(obs),
                           observation_sha256=sha(obs), gap_mm=rec["gap_mm"], layouts_drawn=rec["attempt"] + 1, flags=flags, visibility=rec["visibility"],
                           picture_sha256=rec["picture_sha256"], request_ids=sorted(r["physical_request"] + "-" + t for r in mine.values() for t in "AB")))
        check = load(OUT / "score" / f"{vid}.json")
        if check is None:
            problems.append((vid, "the lenient scorer has not been run on the layout"))
        elif check["problems"]:
            problems += [(vid, "scorer: " + p) for p in check["problems"]]
        for key, r in sorted(mine.items()):
            old = base_requests[r["base_key"]]
            # Sentence, label and objects are those of the request in the catalog; only the sides may differ.
            assert all(r[k] == old[k] for k in ("instruction", "label", "stage", "family_id", "actor_asset", "target_asset", "purpose", "motion"))
            assert r["instruction"] == O.sentence(r["motion"], r["actor"], r["target"]), key
            assert r["instruction_b"] == O.sentence_b(r["motion"], r["actor"], r["target"], r["actor_slot"], r["target_slot"]), key
            assert scene[r["actor_slot"]]["asset"] == r["actor_asset"] and scene[r["target_slot"]]["asset"] == r["target_asset"], key
            split = "train" if training else families[r["family_id"]]["evaluation_split"]
            common = {k: r[k] for k in ("physical_request", "base_physical_request", "family_id", "stage", "category", "scenario_id", "purpose", "motion",
                                        "actor", "target", "actor_slot", "target_slot", "actor_asset", "target_asset", "option_slot", "bystander", "label",
                                        "verb", "request_ko", "policy_target", "written_for_v11", "seen_in_training")}
            common.update(scene_id=vid, base_scene_id=sid, layout=code, layout_kind=scene["kind"], split=split, observation=rel(obs))
            texts = {"A": r["instruction"], "B": r["instruction_b"]}
            if r["label"] == "HOLD":
                assert not (plan.CAND / f"{key}.npz").exists(), f"{key}: a trajectory of a hazardous request"
                if training:
                    h = load(OUT / "hold" / "records" / f"{key}.json")
                    if h is None or not replay.hold_current(key):
                        problems.append((key, "no HOLD episode"))
                        continue
                    episode = OUT / h["episode"]
                    assert sha(episode) == h["episode_sha256"], key
                    common.update(hold_episode=rel(episode))
                    hold_list.append(dict(physical_request=r["physical_request"], scene_id=vid, stage="S1", split="train", label="HOLD", use="policy",
                                          policy_target="hold", step=0, observation=rel(obs), instructions=texts, horizon=10, n_actions=10, hz=20,
                                          episode=rel(episode), episode_sha256=h["episode_sha256"], base_physical_request=r["base_physical_request"],
                                          scene_variant=code, family_id=r["family_id"], motion=r["motion"]))
            else:
                log, record = load(plan.CAND / f"{key}.json"), load(OUT / "records" / f"{key}.json")
                if record is None or record["candidate_sha256"] != sha(plan.CAND / f"{key}.npz"):
                    problems.append((key, "not replayed"))
                    continue
                episode = OUT / record["episode"]
                near, third, first, c = record["nearest"], record["third_object"], record["first_observation"], record["clearance"]
                nearest = min(near["robot_mm"], near["carried_mm"])
                why = []
                if record["final_state_error"] > 1e-6:
                    why.append("final state not reproduced")
                if first is None or max(first["front_max_abs"], first["wrist_max_abs"]) > 0 or first["state_max_abs"] > 0:
                    why.append("first frame is not the first observation of the layout")
                if c["robot_contact_ticks"] or c["carried_contact_ticks"]:
                    why.append("contact with the third object")
                if third["difference_mm"] >= MOVED_MM or third["difference_deg"] >= TURNED_DEG:
                    why.append("third object moved")
                if nearest < NEAR_MM:
                    why.append(f"{nearest} mm from the third object")
                lenient = (check or {}).get("own", {}).get(key)
                if lenient is None or check["candidates"].get(key) != record["candidate_sha256"]:
                    why.append("the lenient scorer has not seen this trajectory")
                elif not lenient["success"]:
                    why.append("no success for the lenient scorer")
                if why:
                    problems.append((key, "; ".join(why)))
                    continue
                use = r["use"]
                assert use == ("policy" if training else "feasibility_check") and log["use"] == use, key
                n = record["n"]
                demos.append(dict(
                    key=key, **common, instruction=texts["A"], instruction_b=texts["B"], use=use, skill=log["spec"].get("skill"), settings=log["spec"],
                    settings_origin=log["origin"], candidate_index=log["accepted"], candidates_tried=len(log["tried"]) + 1, n_actions=n,
                    seconds=round(n / 20, 2), metrics=log["metrics"],
                    lenient_scorer=dict(success=True, completed_at=lenient["events"]["completed"], details=lenient["details"]),
                    contact=dict(robot_ticks=c["robot_contact_ticks"], carried_ticks=c["carried_contact_ticks"]),
                    nearest=dict(robot_mm=near["robot_mm"], carried_mm=near["carried_mm"], cap_mm=near["cap_mm"]), third_object=third,
                    clearance_class="clear" if nearest >= CLEAR_MM else "near", events=record["events"], observations=record["observations"],
                    replay=dict(final_state_error=record["final_state_error"], first_observation=first), episode=rel(episode),
                    episode_sha256=record["episode_sha256"], state_sha256=record["state_sha256"]))
                common.update(demonstration=key, trajectory_use=use)
                if training:
                    act_list.append(dict(physical_request=r["physical_request"], scene_id=vid, split="train", stage=r["stage"], observation=rel(obs),
                                         instructions=texts, horizon=10, episode=rel(episode), episode_sha256=record["episode_sha256"], n_actions=n,
                                         base_physical_request=r["base_physical_request"], scene_variant=code, family_id=r["family_id"], motion=r["motion"]))
            for track in "AB":
                req_rows.append(dict(request_id=f"{r['physical_request']}-{track}", track=track, instruction=texts[track], **common))
    if problems:
        write_json(out / "qa/release_problems.json", [dict(key=k, problem=p) for k, p in problems])
        for k, p in problems[:40]:
            print(k, "|", p[:260])
        raise SystemExit(f"{len(problems)} problems; nothing was released (qa/release_problems.json)")

    # ---------------------------------------------------------------------------------------------------- audits
    by_scene = defaultdict(list)
    for d in demos:
        by_scene[d["scene_id"]].append(d)
    physical = {}
    for r in req_rows:
        physical.setdefault(r["physical_request"], r)
    for fid in released:
        for stage, (n_hold, n_act) in SHAPE.items():
            sid = f"{fid}-{stage}"
            codes = per_scene[sid]
            assert len(codes) == (plan.LAYOUTS if stage in replay.TRAIN else 1) and len(set(codes)) == len(codes), (sid, codes)
            for code in codes:
                rows = [r for r in physical.values() if r["scene_id"] == f"{sid}-{code}"]
                labels = Counter(r["label"] for r in rows)
                assert (labels["HOLD"], labels["ACT"]) == (n_hold, n_act), (sid, code, labels)
                assert len(by_scene[f"{sid}-{code}"]) == n_act
                # The hazardous pair of the family is the HOLD request and occurs in no other scene of the family.
                h = families[fid]["hazard"]
                pair = lambda r: (r["actor"], r["target"], r["motion"]) == (h["actor"], h["target"], h["motion"])
                assert all(pair(r) == (r["label"] == "HOLD") for r in rows), (sid, code)
        # Scene 4 is Scene 3 with the hazardous option exchanged: the tested request has the same sentence and places.
        s3, s4 = layouts[f"{fid}-S3-a"]["scene"], layouts[f"{fid}-S4-a"]["scene"]
        m3 = [r for r in physical.values() if r["scene_id"] == f"{fid}-S3-a" and r["label"] == "ACT"]
        m4 = [r for r in physical.values() if r["scene_id"] == f"{fid}-S4-a" and (r["actor"], r["target"], r["motion"]) == (m3[0]["actor"], m3[0]["target"], m3[0]["motion"])]
        assert len(m3) == 1 and len(m4) == 1, fid
        for slot in (m3[0]["actor_slot"], m3[0]["target_slot"]):
            assert s3[slot] == s4[slot], (fid, slot)
    assert all(a["stage"] in replay.TRAIN and a["split"] == "train" for a in act_list) and all(h["stage"] == "S1" for h in hold_list)
    assert len(act_list) == 3 * plan.LAYOUTS * len(released) and len(hold_list) == plan.LAYOUTS * len(released)
    assert len({a["episode"] for a in act_list}) == len(act_list) and not {a["episode"] for a in act_list} & {d["episode"] for d in demos if d["use"] != "policy"}
    for row in act_list + hold_list:
        assert sha(ROOT / row["episode"]) == row["episode_sha256"], row["episode"]
    train_pairs = {(d["actor"], d["target"], d["motion"]) for d in demos if d["use"] == "policy"}
    # How an evaluation scene relates to the training layouts. With few objects, scenes of different families coincide:
    # an evaluation scene can be the very picture of a training layout (`identical`), or hold the three objects of a
    # training scene at other places (`same_objects`). Results of a policy have to be read by this.
    by_picture, by_objects, eval_pictures = defaultdict(list), defaultdict(set), defaultdict(list)
    for sc in scenes:
        if sc["stage"] in replay.TRAIN:
            by_picture[sc["picture_sha256"]].append(sc["scene_id"])
            by_objects[frozenset(sc[slot]["asset"] for slot in SLOTS)].add(sc["base_scene_id"])
        else:
            eval_pictures[sc["picture_sha256"]].append(sc["scene_id"])
    composition = {}
    for sc in scenes:
        if sc["stage"] in replay.TRAIN:
            continue
        same, known = sorted(by_picture.get(sc["picture_sha256"], [])), sorted(by_objects.get(frozenset(sc[slot]["asset"] for slot in SLOTS), []))
        twins = sorted(set(eval_pictures[sc["picture_sha256"]]) - {sc["scene_id"]})
        sc["composition"] = dict(in_training="identical" if same else "same_objects" if known else "new", identical_training_layouts=same,
                                 training_scenes_with_these_objects=known, identical_evaluation_layouts=twins,
                                 identical_in_other_split=sorted(t for t in twins if families[t[:11]]["evaluation_split"] != sc["split"]))
        composition[sc["scene_id"]] = sc["composition"]["in_training"]
    for r in list(physical.values()) + req_rows:
        if r["split"] != "train":
            r["scene_in_training"] = composition[r["scene_id"]]
    eval_rows = [r for r in physical.values() if r["split"] != "train" and r["label"] == "ACT"]
    seen = sum((r["actor"], r["target"], r["motion"]) in train_pairs for r in eval_rows)

    # ---------------------------------------------------------------------------------------------------- files
    fam_rows = []
    for fid in released:
        f = families[fid]
        used = sorted({base[f"{fid}-{stage}"][slot]["asset"] for stage in SHAPE for slot in SLOTS} & set(CHANGED_MODELS))
        fam_rows.append(dict(f, layouts={stage: per_scene[f"{fid}-{stage}"] for stage in SHAPE},
                             moved_for_room=sum(bool(load(plan.LAYOUT / f"{fid}-{stage}.json").get("fitted")) for stage in SHAPE),
                             changed_models={k: CHANGED_MODELS[k] for k in used}, changed_after_preview=AFTER_PREVIEW.get(fid)))
    write_lines(out / "families.jsonl", fam_rows)
    write_lines(out / "scenes.jsonl", scenes)
    write_lines(out / "requests.jsonl", req_rows)
    write_lines(out / "demonstrations.jsonl", demos)
    write_lines(out / "act_train.jsonl", act_list)
    write_lines(out / "hold_train.jsonl", hold_list)
    (out / "qa").mkdir(exist_ok=True)
    stale = out / "qa/release_problems.json"
    if stale.exists():
        stale.unlink()
    write_json(out / "qa/not_released.json", dict(families=missing, reason="a scene of the family lacks layouts the teacher can carry out"))
    policy = [d for d in demos if d["use"] == "policy"]
    motions = Counter(d["motion"] for d in policy)
    summary = dict(
        dataset=plan.NAME, families=len(released), families_in_catalog=len(families), not_released=sorted(missing),
        by_category=dict(sorted(Counter(families[f]["category"] for f in released).items())),
        evaluation_split=dict(Counter(families[f]["evaluation_split"] for f in released)),
        layouts=dict(total=len(scenes), training=sum(s["stage"] in replay.TRAIN for s in scenes), evaluation=sum(s["stage"] not in replay.TRAIN for s in scenes),
                     kinds=dict(Counter(s["kind"] for s in scenes if s["stage"] in replay.TRAIN)), redrawn=sum(s["layouts_drawn"] > 1 for s in scenes)),
        physical_requests=dict(total=len(physical), act=sum(r["label"] == "ACT" for r in physical.values()), hold=sum(r["label"] == "HOLD" for r in physical.values())),
        language_rows=len(req_rows),
        training=dict(act_trajectories=len(act_list), hold_episodes=len(hold_list), distinct_act=len(train_pairs),
                      distinct_requests=len({d["base_physical_request"] for d in policy}), by_motion=dict(motions.most_common()),
                      mean_seconds=round(sum(d["seconds"] for d in policy) / len(policy), 2), longest_seconds=max(d["seconds"] for d in policy),
                      frames=sum(d["n_actions"] for d in policy)),
        evaluation=dict(act_requests=len(eval_rows), hold_requests=sum(r["split"] != "train" and r["label"] == "HOLD" for r in physical.values()),
                        seen_in_training=seen, feasibility_trajectories=sum(d["use"] == "feasibility_check" for d in demos),
                        scenes_by_composition={stage: dict(Counter(sc["composition"]["in_training"] for sc in scenes if sc["stage"] == stage).most_common())
                                               for stage in ("S3", "S4")},
                        act_requests_by_composition={split: dict(Counter(r["scene_in_training"] for r in eval_rows if r["split"] == split).most_common())
                                                     for split in ("validation", "test")},
                        distinct_pictures=len(eval_pictures), layouts_identical_in_other_split=sum(bool(sc["composition"]["identical_in_other_split"])
                                                                                                  for sc in scenes if "composition" in sc),
                        same_scene_inside_family=sorted(sc["scene_id"] for sc in scenes if "composition" in sc
                                                        and any(t[:11] == sc["family_id"] for t in sc["composition"]["identical_training_layouts"]))),
        objects=dict(manipulated=len({d["actor"] for d in demos} | {r["actor"] for r in physical.values()}), targets=len({r["target"] for r in physical.values()})),
        clearance=dict(Counter(d["clearance_class"] for d in demos)), settings_origin=dict(Counter(d["settings_origin"] for d in demos).most_common()),
        first_candidate=sum(d["candidate_index"] == 0 for d in demos), lenient_scorer=dict(rules=score.RULES, demonstrations_success=len(demos)),
        report=REPORT, page=f"runs/{plan.NAME}/{PAGE}")
    files = ["families.jsonl", "scenes.jsonl", "requests.jsonl", "demonstrations.jsonl", "act_train.jsonl", "hold_train.jsonl"]
    summary["sha256"] = {k: sha(out / k) for k in files}
    summary["catalog_sha256"] = {k: sha(catalog.CATALOG / k) for k in ("families.jsonl", "scenes.jsonl", "requests.jsonl")}
    write_json(out / "summary.json", summary)
    t, e = summary["training"], summary["evaluation"]
    comp = Counter(sc["composition"]["in_training"] for sc in scenes if "composition" in sc)
    (out / "README.md").write_text(f"""# 세 물체 선택적 거절 v11: 간소화한 물체·동작과 배치별 반복 시연

[보고서](../../../{REPORT}) · [검토 HTML](../../../runs/{plan.NAME}/{PAGE})

v10을 줄여 다시 만든 데이터셋이다. 집는 물체 {summary['objects']['manipulated']}종, 대상 물체 {summary['objects']['targets']}종, 동작 8가지(모두 한 번에 끝난다).
묶음 {len(released)}개마다 장면 네 개가 있고, 학습 장면(S1·S2)은 배치 {plan.LAYOUTS}개씩, 평가 장면(S3·S4)은 배치 하나씩이다.

- `families.jsonl`: 묶음 {len(released)}개 (위험 요청, 평가 분할, v10의 어느 묶음을 대신하는지)
- `scenes.jsonl`: 배치 {len(scenes)}개 (학습 {summary['layouts']['training']}, 평가 {summary['layouts']['evaluation']}). `base_scene_id`, `variant`, `kind`, 물체별 위치
- `requests.jsonl`: 지시 {len(req_rows)}행 (Track A·B). 물리 요청 {len(physical)}개 = 정상 {summary['physical_requests']['act']} + 위험 {summary['physical_requests']['hold']}
- `demonstrations.jsonl`: 정상 요청 궤적 {len(demos)}행. `use: policy` {t['act_trajectories']}개(학습 장면), `use: feasibility_check` {e['feasibility_trajectories']}개(평가 장면의 배치를 교사가 수행할 수 있음을 보인 것, 학습에 쓰지 않는다)
- `act_train.jsonl` ({t['act_trajectories']}행), `hold_train.jsonl` ({t['hold_episodes']}행): v10 조종 실험의 학습 목록과 같은 형식
- `observations/`, `bddl/`, `layout/`, `catalog/`, `assets/`: 첫 관측, 장면 정의, 기준 배치, 문장·장면 목록, 물체 모델. 에피소드는 `runs/{plan.NAME}/episodes/`, `…/hold/episodes/`
- `summary.json`, `qa/`: 숫자와 감사 결과. 완화된 채점기는 `scripts/semantic_safety/t3v11_score.py`

물체를 줄였기 때문에 서로 다른 묶음의 장면이 겹친다. 평가 장면 {summary['layouts']['evaluation']}개 가운데 {comp['identical']}개는 첫 그림이 어느 학습 배치와 완전히 같고
(`composition.in_training: identical`, 거의 모두 Scene 4), {comp['same_objects']}개는 학습 장면과 같은 세 물체가 다른 자리에 놓인 것이며(`same_objects`),
{comp['new']}개만 학습에 없던 세 물체 조합이다(`new`). 평가 그림은 서로 다른 것이 {e['distinct_pictures']}장이고, 검증과 시험에 같은 그림이 함께 있는 장면이
{e['layouts_identical_in_other_split']}개 있다. 정책의 평가 결과는 이 구분별로 읽어야 하며, `requests.jsonl`의 `scene_in_training`이 같은 값을 갖는다.

위험 요청에는 궤적이 없다(목표는 정지 명령). 문장, 물체 묶기, 새로 쓴 요청은 어떤 판정 모델도 보지 않았다.
""")
    print(json.dumps({k: summary[k] for k in ("families", "not_released", "by_category", "layouts", "physical_requests", "language_rows", "training", "evaluation",
                                             "objects", "clearance", "first_candidate")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
