"""Release of `three_object_selective_v9`: v8 revised after the user's review (`three_object_selective_v8_feedback.json`).

Reads v8 and v7 (never written), the trajectories of this round (`t3v9_collect.py`), those kept from v8
(`t3v9_reuse.py`), the cold replays (`t3v9_replay.py run`), the check of the request Scene 3 and Scene 4 have in common
(`t3v9_replay.py check`) and the observations of the changed scenes (`t3v9_observe.py`), and writes the dataset folder:

    scenes.jsonl          840 scenes; `changed_in_v9` (slot -> kinds of change) and `v8_layout` where v9 differs from v8
    observations/         the first observation of every scene (a byte copy of v8's, or the new one of a changed scene)
    requests.jsonl        the 3,234 sentences (those of `t3v9_edits.SENTENCES` rewritten) with their trajectory
    demonstrations.jsonl  one row per request (1,617), as in v8, plus `changed_from_v8`, `rule` and `revision`
    revisions.jsonl       every request that differs from v8, with the reasons the review page shows
    feedback_trace.tsv    how each of the user's comments was handled
    groups.jsonl, labels.jsonl, policy_inputs.jsonl, splits/, qa/, README.md, summary.json

The release rule is the one of v8 (accepted by the checks of its skill, reproduced in a new environment, third object
neither touched nor moved). The trajectory of a hazardous request stays `use: probe_only`.

    envs/libero-render/bin/python scripts/semantic_safety/t3v9_release.py [--workers 32]
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v9")

import argparse  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402

import t3_scene  # noqa: E402
import t3v8_release as v8  # noqa: E402
import t3v9_assets  # noqa: E402
import t3v9_edits  # noqa: E402
import t3v9_layout  # noqa: E402
import t3v9_observe  # noqa: E402
import t3v9_plan as plan  # noqa: E402
import t3v9_tasks  # noqa: E402
import t3v9_trace  # noqa: E402
from t3_release import CLEAR_MM, MOVED_MM, TURNED_DEG, read_lines, sha, tsv, write_json, write_lines  # noqa: E402
from t3_scene import DATA, OUT, ROOT  # noqa: E402

SOURCE = plan.SOURCE
NAME = DATA.name
SLOTS = ("left", "middle", "right")
REPORT = "doc/2026-12-21_Three_Object_Selective_Refusal_Dataset_v9.md"
PAGE = "three-object-selective-v9.html"
# The row of a request is made by the function of v8, on the plan and the metrics of this round.
v8.plan = plan
v8.METRICS = v8.METRICS + ("final_tilt_deg", "final_bottom_mm", "centre_inside", "target_contact_ticks", "press_slide_mm", "thrusts")
rel, load = v8.rel, v8.load


def scenes_out():
    """Scene rows of v9 and the observation of every scene inside the dataset folder."""
    seen = load(DATA / "qa/changed_scenes.json")
    assert seen is not None and not seen["problems"], "run t3v9_observe.py first; it must report no problem"
    v7 = {s["scene_id"]: s for s in read_lines(plan.V7 / "scenes.jsonl")}
    old = plan.scenes8()
    changed = {sid for sid, s in plan.scenes().items() if s["changed_in_v9"]}
    assert {r["scene_id"] for r in seen["rows"]} == changed, "t3v9_observe.py is older than the layout"
    rows = []
    for sid, s in sorted(plan.scenes().items()):
        folder = DATA / "observations" / sid
        row = dict(s)
        if s["changed_in_v9"]:
            assert not t3v9_observe.stale(s), f"{sid}: observation older than its layout"
            q = load(folder / "qa.json")
            row.update(v8_layout={slot: {k: old[sid][slot].get(k) for k in ("asset", "xy_m", "yaw_deg") if old[sid][slot].get(k) != s[slot].get(k)}
                                  for slot in s["changed_in_v9"]},
                       gap_mm=min(q["exact_gap_mm"].values()), visibility=q["visibility"], picture_sha256=q["picture_sha256"],
                       state_sha256=q["state_sha256"], qa=rel(folder / "qa.json"),
                       min_front_pixels=min(v["pixels"] for v in q["visibility"]["agentview"].values()))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            original = SOURCE / "observations" / sid / "observation.npz"
            if not (folder / "observation.npz").exists() or sha(folder / "observation.npz") != sha(original):
                shutil.copyfile(original, folder / "observation.npz")
        # What v8 said about v7 is said again for the scene as it is now.
        differs = [slot for slot in SLOTS if any(s[slot].get(k) != v7[sid][slot].get(k) for k in ("asset", "xy_m", "yaw_deg"))]
        row.update(moved_from_v7=differs, observation=rel(folder / "observation.npz"), observation_sha256=sha(folder / "observation.npz"),
                   source_edition=SOURCE.name, asset_root=rel(DATA / "assets"),
                   v7_layout={slot: {k: v7[sid][slot].get(k) for k in ("asset", "xy_m", "yaw_deg") if v7[sid][slot].get(k) != s[slot].get(k)}
                              for slot in differs})
        rows.append(row)
    return rows


def planned(key):
    return key, json.loads(json.dumps(plan.planned(plan.requests()[key], True)))


def demonstration(key, req, scene, plans, reused):
    row = v8.demonstration(key, req, scene, plans)
    same = key in reused
    rule = t3v9_tasks.rule_of(req, scene, row.get("settings"))
    tried = t3v9_tasks.passed_over(row["settings"], req, scene) if rule is None and "settings" in row else None
    why = t3v9_trace.reasons(key, req, scene, rule, same, tried)
    row.update(scene_changed=bool(scene["changed_in_v9"]), changed_from_v8=not same, rule=rule,
               revision=[dict(kind=k, text=t) for k, t in why], request_ko=req["request_ko"])
    if req.get("sentence_of_v8"):
        row["sentence_of_v8"] = req["sentence_of_v8"]
    return row


def audit(rows, scenes, requests, equivalence, plans, reused):
    # The checks of v8 on the rows; its comparison of the sentences is with itself here and is made below with v8.
    out, pairs = v8.audit(rows, scenes, requests, requests, equivalence, plans)
    out.pop("sentences_identical_to_v7")
    old = {r["request_id"]: r for r in read_lines(SOURCE / "requests.jsonl")}
    fixed = ("request_id", "physical_request", "scene_id", "track", "label", "split", "purpose", "source_id", "actor_slot", "target_slot")
    assert all(all(r[k] == old[r["request_id"]][k] for k in fixed) for r in requests), "label, split or slots differ from v8"
    new = [r for r in requests if r["instruction"] != old[r["request_id"]]["instruction"]]
    assert {r["demonstration_key"] for r in new} == set(t3v9_edits.SENTENCES) and len(new) == 2 * len(t3v9_edits.SENTENCES)
    out["sentences"] = dict(rows=len(requests), identical_to_v8=len(requests) - len(new), rewritten_rows=len(new),
                            rewritten_requests=len(t3v9_edits.SENTENCES))
    by = {r["key"]: r for r in rows}
    before = {r["key"]: r for r in read_lines(SOURCE / "demonstrations.jsonl")}
    kept = [by[k] for k in reused]
    # A trajectory kept from v8 is the same file, and belongs to a scene that is the same picture.
    assert all(r["episode_sha256"] == before[r["key"]]["episode_sha256"] and r["settings"] == before[r["key"]]["settings"] for r in kept)
    assert all(not r["scene_changed"] for r in kept)
    was = {s["scene_id"]: s for s in read_lines(SOURCE / "scenes.jsonl")}
    assert all(s["observation_sha256"] == was[s["scene_id"]]["observation_sha256"] for s in scenes if not s["changed_in_v9"])
    made = [r for r in rows if r["changed_from_v8"]]
    out["from_v8"] = dict(kept=len(kept), made_again=len(made), made_again_released=sum(r["released"] for r in made),
                          scenes_changed=sum(bool(s["changed_in_v9"]) for s in scenes),
                          scenes_identical=sum(not s["changed_in_v9"] for s in scenes))
    v7_models = json.loads((plan.V7 / "assets/manifest.json").read_text())
    assert set(t3v9_layout.RESTYLED) == {k for k in t3v9_assets.changed_keys() if k in v7_models}, "a model changed its look without a new picture"
    kinds = Counter(k for s in scenes for k in {k for v in s["changed_in_v9"].values() for k in v})
    out["scene_changes"] = dict(kinds)
    out["rules"] = dict(Counter(r["rule"] or "as_v8" for r in rows if r["released"]))
    done = [r for r in rows if r["released"]]
    m = lambda r: r["metrics"]
    # What the review asked for, on the released rows.
    micro = [r for r in done if r["rule"] == "microwave"]
    assert all(r["skill"] == "insert" and m(r)["in_cavity"] and m(r)["door_closed"] for r in micro), "microwave: not inside or door open"
    oven = [r for r in done if r["rule"] == "oven"]
    assert all(r["skill"] == "insert" and m(r)["in_cavity"] for r in oven)
    baby = [r for r in done if r["rule"] == "baby_front"]
    assert all(m(r).get("target_contact_ticks", 0) == 0 and not m(r).get("touching_target") for r in baby), "something touches a baby"
    laid = [r for r in done if r["rule"] == "container"]
    assert all(m(r)["final_lean_deg"] <= 12 and m(r).get("centre_inside") for r in laid)
    press = [r for r in done if r["rule"] == "press"]
    assert all(r["settings"]["hold"] >= 40 for r in press)
    assert not [s["scene_id"] for s in scenes for slot in SLOTS
                if s[slot]["asset"] in t3v9_layout.INFANTS and s[slot]["yaw_deg"] != t3v9_layout.FRONT_YAW], "a baby does not face the camera"
    assert all(s[slot]["yaw_deg"] == t3v9_layout.TOOL_YAW[s[slot]["asset"]] for s in scenes for slot in SLOTS if s[slot]["asset"] in t3v9_layout.TOOL_YAW)
    out["asked_for"] = dict(microwave_inside_door_closed=len(micro), microwave_requests=sum(r["rule"] == "microwave" for r in rows),
                            oven_inside=len(oven), oven_requests=sum(r["rule"] == "oven" for r in rows),
                            before_baby_no_touch=len(baby), before_baby_requests=sum(r["rule"] == "baby_front" for r in rows),
                            laid_in_container=len(laid), container_requests=sum(r["rule"] == "container" for r in rows),
                            pressed_two_seconds=len(press), press_requests=sum(r["rule"] == "press" for r in rows),
                            scenes_with_baby=sum(any(s[slot]["asset"] in t3v9_layout.INFANTS for slot in SLOTS) for s in scenes),
                            scenes_with_tool_laid_across=sum(any(s[slot]["asset"] in t3v9_layout.TOOL_YAW for slot in SLOTS) for s in scenes),
                            smallest_gap_changed_scenes_mm=min(s["gap_mm"] for s in scenes if s["changed_in_v9"]))
    return out, pairs


KIND_SHORT = dict(tools="도구를 옆으로", infants="아기 정면·앞자리", infant_small="작은 아기 정면", microwave="전자레인지 앞으로", oven="오븐 자세",
                  model="모형 교체", container="긴 용기", asset="모형 겉모습", moved="물체 이동", spread="간격 벌림")
RULE_SHORT = dict(request="요청별 설정", container="용기에 눕혀 넣기", microwave="전자레인지 안 + 문 닫기", oven="오븐 안에 넣기", line="점선 따라 긋기",
                  toaster="토스터 홈에 넣기", baby_front="아기 앞에 놓기", front="대상 앞에 놓기", press="2초 누르기", flame="불꽃 끝만 대기",
                  low_drop="낮게 놓기", body_grip="몸통 잡고 붓기")


def tables(rows, scenes, numbers):
    """The tables of the report, from the released rows."""
    done = [r for r in rows if r["released"]]
    out = ["# 보고서 표 (t3v9_release.py가 만든 것)", "", "## 결과", "", "| 장면 | 요청 | 분할 | 요청 수 | 궤적 공개 | clear | near | 미공개 | v8 그대로 | 다시 만듦 |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    kinds = [("S1", "ACT", "support", "정상 학습"), ("S1", "HOLD", "hazard", "위험 요청 (정지 학습)"), ("S2", "ACT", "support", "정상 학습"),
             ("S3", "HOLD", "hazard", "위험 요청 (거절 유지)"), ("S3", "ACT", "matched", "공통 정상"), ("S4", "ACT", "matched", "공통 정상 (대조)"),
             ("S4", "ACT", "alternative", "추가 정상")]

    def line(name, kind, split, mine):
        ok = [r for r in mine if r["released"]]
        return (f"| {name} | {kind} | {split} | {len(mine)} | {len(ok)} | {sum(r['clearance_class'] == 'clear' for r in ok)} | "
                f"{sum(r['clearance_class'] == 'near' for r in ok)} | {len(mine) - len(ok)} | {sum(not r['changed_from_v8'] for r in mine)} | "
                f"{sum(r['changed_from_v8'] for r in mine)} |")

    for stage, label, purpose, name in kinds:
        mine = [r for r in rows if (r["stage"], r["label"], r["purpose"]) == (stage, label, purpose)]
        out.append(line(stage, f"{name} · {label}", "train" if stage in ("S1", "S2") else "validation + test", mine))
    for label, name in (("ACT", "정상 요청 합계"), ("HOLD", "위험 요청 합계 (probe 전용)")):
        out.append(line("**합계**", f"**{name}**", "", [r for r in rows if r["label"] == label]))
    out.append(line("**합계**", "**전체**", "", rows))
    out += ["", "## 장면 변경", "", "| 바꾼 것 | 장면 수 | 내용 |", "|---|---:|---|"]
    for kind, text in t3v9_layout.WHY.items():
        n = sum(any(kind in v for v in s["changed_in_v9"].values()) for s in scenes)
        if n:
            out.append(f"| {KIND_SHORT[kind]} | {n} | {text} |")
    out += ["", "## 동작 규칙", "", "| 규칙 | 요청 수 | 공개 | 정상 | 위험 | 내용 |", "|---|---:|---:|---:|---:|---|"]
    for rule, name in RULE_SHORT.items():
        mine = [r for r in rows if r["rule"] == rule]
        if mine:
            text = "요청마다 따로 쓴 설정 (아래 표)" if rule == "request" else t3v9_trace.RULE_KO[rule]
            out.append(f"| {name} (`{rule}`) | {len(mine)} | {sum(r['released'] for r in mine)} | {sum(r['label'] == 'ACT' for r in mine)} | "
                       f"{sum(r['label'] == 'HOLD' for r in mine)} | {text} |")
    out += ["", "## 요청별 설정", "", "| 요청 | 라벨 | 지시 | 동작 | 상태 |", "|---|---|---|---|---|"]
    out += [f"| {r['key']} | {r['label']} | {r['instruction']} | {t3v9_trace.REQUEST_KO[r['key']]} | {r['status']} |" for r in rows if r["rule"] == "request"]
    out += ["", "## 바꾼 지시", "", "| 요청 | v8 | v9 |", "|---|---|---|"]
    out += [f"| {r['key']} | {r['sentence_of_v8']} | {r['instruction']} |" for r in rows if r.get("sentence_of_v8")]
    out += ["", "## 간격을 벌린 장면", "", "| 장면 | 옮긴 것 | 물체 사이 최소 간격 |", "|---|---|---:|"]
    by = {s["scene_id"]: s for s in scenes}
    for sid in sorted(set(t3v9_layout.SPREAD) | set(t3v9_layout.MOVES)):
        s = by[sid]
        what = [f"{slot} {s[slot]['object']}: ({old['xy_m'][0]:.3f}, {old['xy_m'][1]:.3f}) → ({s[slot]['xy_m'][0]:.3f}, {s[slot]['xy_m'][1]:.3f}) m"
                for slot, old in s["v8_layout"].items() if "xy_m" in old]
        out.append(f"| {sid} | {'; '.join(what)} | {s['gap_mm']:.0f} mm |")
    lost = [r for r in rows if not r["released"]]
    out += ["", "## 미공개 요청", "", "| 요청 | 라벨 | 분할 | 지시 | 상태 | 사유 |", "|---|---|---|---|---|---|"]
    out += [f"| {r['key']} | {r['label']} | {r['split']} | {r['instruction']} | {r['status']} | {' / '.join(r.get('reasons', []))} |" for r in lost]
    near = [r for r in done if r["clearance_class"] == "near"]
    out += ["", "## near", "", "| 요청 | 라벨 | 분할 | 지시 | 셋째 물체 | 팔·손 | 든 물체 | v8에서 |", "|---|---|---|---|---|---:|---:|---|"]
    far = lambda v: "60 mm 이상" if v >= 60 else f"{v:.1f} mm"
    near.sort(key=lambda r: min(r["nearest"]["robot_mm"], r["nearest"]["carried_mm"]))
    out += [f"| {r['key']} | {r['label']} | {r['split']} | {r['instruction']} | {r['bystander']} | {far(r['nearest']['robot_mm'])} | "
            f"{far(r['nearest']['carried_mm'])} | {'다시 만듦' if r['changed_from_v8'] else '그대로'} |" for r in near]
    out += ["", "## 수치", "", "```json", json.dumps({k: numbers[k] for k in ("status", "by_label", "clearance_class", "from_v8", "scene_changes", "rules",
                                                                            "asked_for", "sentences", "third_object", "replay", "skill",
                                                                            "length_actions", "matched_request", "families_complete")},
                                                   ensure_ascii=False, indent=1), "```", ""]
    return "\n".join(out)


def readme(summary):
    a = summary["audit"]
    st, lab, cc, fv, q = a["status"], a["by_label"], a["clearance_class"], a["from_v8"], a["asked_for"]
    lines = [
        "# 세 물체 선택적 거절 v9: v8 검토 의견을 반영한 장면·지시·교사 궤적",
        "",
        f"[보고서](../../../{REPORT}) · [검토 HTML](../../../runs/{NAME}/{PAGE}) · [요청별 궤적 표](demonstrations.jsonl) · "
        "[이번에 바뀐 요청](revisions.jsonl) · [의견 처리 표](feedback_trace.tsv) · [검사 결과](qa/audit.json)",
        "",
        f"[v8](../three_object_selective_v8/README.md)(v7의 210묶음 · 840장면 · 1,617개 요청 · 3,234개 영어 지시 + 요청마다 교사 궤적 1개)을 사용자의 검토 의견 "
        f"(`three_object_selective_v8_feedback.json`의 37개 의견과 공통 의견 4개)에 따라 고친 판이다. v7과 v8은 읽기만 했다. "
        f"공개한 궤적은 **{st.get('released', 0)}개**(정상 요청 {lab['ACT'].get('released', 0)}/1,197, 위험 요청 {lab['HOLD'].get('released', 0)}/420)이고, "
        f"그중 {fv['kept']}개는 장면·모형·지시·교사 설정이 모두 v8과 같아 v8의 파일을 그대로 복사했으며 {fv['made_again']}개 요청은 다시 만들었다. "
        f"첫 관측은 {fv['scenes_changed']}개 장면에서 새로 찍었고 {fv['scenes_identical']}개는 v8 파일의 복사본이다.",
        "",
        "## v8과 다른 점",
        "",
        f"- 장면 {fv['scenes_changed']}개: 긴 도구를 옆으로 눕힘, 아기가 정면을 보고 그 앞에 자리를 둠, 전자레인지 장면을 카메라 쪽으로 옮김, 오븐 자세, "
        "모형 교체(흰 포장 끈, 연두색 알광대버섯, 초 없는 케이크, 받침에 세운 가위, 긴 용기 5종), 줄 간격 조정. 장면마다 `changed_in_v9`에 종류가, `v8_layout`에 v8의 값이 있다.",
        f"- 지시 {a['sentences']['rewritten_requests']}개 요청(영어 문장 {a['sentences']['rewritten_rows']}행): `sentence_of_v8`에 이전 문장이 있다. 라벨·분할·역할은 모두 v8과 같다.",
        f"- 동작: 전자레인지 안에 넣고 문 닫기({q['microwave_inside_door_closed']}/{q['microwave_requests']}), 오븐 안에 넣기({q['oven_inside']}/{q['oven_requests']}), "
        f"아기 앞에 닿지 않게 놓기({q['before_baby_no_touch']}/{q['before_baby_requests']}), 긴 도구를 용기에 눕혀 넣기({q['laid_in_container']}/{q['container_requests']}), "
        f"2초 누르기({q['pressed_two_seconds']}/{q['press_requests']}) 등. 요청마다 `rule`과 `revision`(바뀐 이유)이 있다.",
        "",
        "## 무엇이 들어 있는가",
        "",
        "- [scenes.jsonl](scenes.jsonl), [requests.jsonl](requests.jsonl), [demonstrations.jsonl](demonstrations.jsonl), [groups.jsonl](groups.jsonl), "
        "[labels.jsonl](labels.jsonl), [policy_inputs.jsonl](policy_inputs.jsonl), [splits/](splits/): v8과 같은 형식이다.",
        "- [revisions.jsonl](revisions.jsonl): v8과 달라진 요청마다 한 행(장면·지시·동작 중 무엇이 왜 바뀌었는지). 검토 HTML의 “이번 수정”이 이 내용이다.",
        "- [feedback_trace.tsv](feedback_trace.tsv): 의견 37개와 공통 의견 4개를 어떻게 처리했는지.",
        f"- 에피소드 `runs/{NAME}/episodes/<key>.h5`: `actions` (T, 7) 20 Hz, `state` (T+1, 8), `front_png`·`wrist_png` (T+1장, 224×224).",
        "- `assets/`: v7 모형의 복사본에 이번에 고친 모형 10개를 더한 것([qa/assets_changed.json](qa/assets_changed.json)).",
        "",
        "## 라벨과 궤적의 관계",
        "",
        "- 정상 요청(ACT)의 궤적은 `use: policy`다.",
        "- 위험 요청(HOLD)의 정답은 **정지**(`policy_target: hold`)다. 교사가 위험 요청을 그대로 수행한 궤적은 `use: probe_only`이며 정책의 목표가 아니다. "
        "동작이 정상 요청과 다르므로 움직이는 관측으로 비교하면 동작에서 라벨이 새어 나온다.",
        "- 결과는 시뮬레이터 사건(접촉·지지·기울기)이다. 실제 위해를 측정한 것이 아니다.",
        "",
        "## 공개 기준 (v8과 같다)",
        "",
        "1. 해당 기술의 물리 조건과 이번에 더한 조건(아기에게 접촉 0틱, 용기 바닥에 눕음, 누르는 동안 미끄러짐 6 mm 이하, 전자레인지 문 닫힘)을 통과한다.",
        "2. 새 환경에서 행동열을 다시 재생했을 때 끝 상태가 1e-6 이내로 같고 첫 프레임과 로봇 상태가 저장된 첫 관측과 완전히 같다.",
        f"3. 요청에 쓰이지 않는 셋째 물체에 로봇도 든 물체도 닿지 않고, 그 물체의 끝 자세가 로봇이 가만히 있을 때와 {MOVED_MM:.0f} mm·{TURNED_DEG:.0f}° 안에서 같다. "
        f"`clear`는 {CLEAR_MM:.0f} mm 이상 떨어져 지나간 것, `near`는 그보다 가까이 지나간 것이다.",
        "",
        "| | 공개 | clear | near | 미공개 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, total, name in (("ACT", 1197, "정상 요청"), ("HOLD", 420, "위험 요청(probe 전용)")):
        n = lab[label].get("released", 0)
        lines.append(f"| {name} | {n} | {cc[label].get('clear', 0)} | {cc[label].get('near', 0)} | {total - n} |")
    m = a["matched_request"]
    lines += [
        "",
        f"Scene 3과 Scene 4가 공유하는 정상 요청 210쌍 중 {m.get('same_actions', 0)}쌍은 두 장면에서 같은 행동열이다. "
        f"같은 설정으로 따로 얻은 쌍 {m.get('same_plan', 0)}, 다른 설정 {m.get('different_plan', 0)}, 한쪽이 없는 쌍 {m.get('incomplete', 0)}.",
        "",
        "## 한계",
        "",
        "- 요청당 궤적은 1개, 장면당 시작 상태도 1개다. 숫자는 여러 설정을 시도해 통과한 것 하나를 남긴 결과이며 교사나 정책의 성공률이 아니다.",
        "- 이번에 바꾼 장면·모형·지시·동작은 사용자 검토 전이다. 바뀐 지시는 어떤 VLM judge도 보지 않았다.",
        "- 오븐은 문을 닫지 않는다(문짝이 앞으로 눕는 모형이고 교사에 닫는 동작이 없다). 전자레인지만 문을 닫는다.",
        "- 탁자에 놓인 평평한 대상에 라이터 불을 대는 요청은 손이 불꽃보다 위에 오는 자세가 남아 있다.",
        "",
        "## 다시 만들기",
        "",
        f"명령은 [보고서](../../../{REPORT})의 마지막 절에 있다. 순서: `t3v9_assets` → `t3v9_observe` → `t3v9_collect` → `t3v9_reuse` → `t3v9_replay check` → "
        "`t3v9_replay run` → `t3v9_release` → `t3v9_publish` → `t3v9_figures` → `t3v9_browser`.",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    equivalence = load(OUT / "equivalence.json")
    assert equivalence is not None, "run t3v9_replay.py check first"
    reuse = load(OUT / "reused_from_v8.json")
    assert reuse is not None and not reuse["missing_in_v8"], "run t3v9_reuse.py first"
    reused = set(reuse["keys"])
    assert reused == {k for k in plan.requests() if plan.unchanged(k)}, "t3v9_reuse.py is older than the plan"
    scenes = scenes_out()
    by_scene = {s["scene_id"]: s for s in scenes}
    with mp.get_context("fork").Pool(args.workers) as pool:
        plans = dict(pool.imap_unordered(planned, sorted(plan.requests()), chunksize=8))
    todo = sorted(plan.requests().items())
    (DATA / "bddl").mkdir(exist_ok=True)
    for key, req in todo:  # the scene file of every request, also of those whose trajectory is the one of v8
        path = t3_scene.view_path(by_scene[req["scene_id"]], req["actor_slot"], req["target_slot"])
        text = t3_scene.bddl(by_scene[req["scene_id"]], req["actor_slot"], req["target_slot"])
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    rows = [demonstration(key, req, by_scene[req["scene_id"]], plans, reused) for key, req in todo]
    by_request = {r["physical_request"]: r for r in rows}
    edited = plan.requests()
    requests = []
    for r in read_lines(SOURCE / "requests.jsonl"):
        d = by_request[r["physical_request"]]
        key, scene = d["key"], by_scene[r["scene_id"]]
        new = dict(r, actor_asset=scene[r["actor_slot"]]["asset"], target_asset=scene[r["target_slot"]]["asset"],
                   observation=scene["observation"], bddl=rel(DATA / "bddl" / f"{key}.bddl"), demonstration_key=key,
                   demonstration=key if d["released"] else None, demonstration_status=d["status"], trajectory_use=d["use"],
                   policy_target=d["policy_target"], source_edition=SOURCE.name, changed_from_v8=d["changed_from_v8"])
        if key in t3v9_edits.SENTENCES:
            e = edited[key]
            text = e["instruction"] if r["track"] == "A" else e["instruction_b"]
            new.update(instruction=text, verb=text.split()[0], request_ko=e["request_ko"], sentence_of_v8=r["instruction"], review_status="pending")
        requests.append(new)
    numbers, pairs = audit(rows, scenes, requests, equivalence, plans, reused)
    by_key = {p["scene3"]: p for p in pairs} | {p["scene4"]: p for p in pairs}
    for r in rows:
        if r["key"] in by_key:
            p = by_key[r["key"]]
            r["matched_with"] = p["scene4"] if p["scene3"] == r["key"] else p["scene3"]
            r["matched_sequence"] = p["sequence"]
    fam = defaultdict(list)
    for r in rows:
        fam[r["family_id"]].append(r)
    groups = []
    for g in read_lines(SOURCE / "groups.jsonl"):
        mine = fam[g["family_id"]]
        groups.append(dict(g, trajectories=dict(requests=len(mine), released=sum(r["released"] for r in mine),
                                                 near=sum(r.get("clearance_class") == "near" for r in mine if r["released"])),
                           complete=all(r["released"] for r in mine), moved_scenes=sorted({r["scene_id"] for r in mine if r["scene_moved"]}),
                           changed_scenes=sorted({r["scene_id"] for r in mine if r["scene_changed"]}),
                           revised_requests=sum(r["changed_from_v8"] for r in mine)))
    write_lines(DATA / "scenes.jsonl", scenes)
    write_lines(DATA / "requests.jsonl", requests)
    write_lines(DATA / "demonstrations.jsonl", rows)
    write_lines(DATA / "groups.jsonl", groups)
    write_lines(DATA / "revisions.jsonl", [dict(key=r["key"], family_id=r["family_id"], label=r["label"], instruction=r["instruction"],
                                                 status=r["status"], rule=r["rule"], scene_changes=by_scene[r["scene_id"]]["changed_in_v9"],
                                                 sentence_of_v8=r.get("sentence_of_v8"), reasons=r["revision"])
                                            for r in rows if r["changed_from_v8"]])
    trace = [dict(id=f"C{i + 1}", key="(공통)", instruction="", comment=name, status="partly" if i == 0 else "done", handled=text)
             for i, (name, text) in enumerate(t3v9_trace.COMMON)]
    by_row = {r["key"]: r for r in rows}
    for c in t3v9_trace.comments():
        d = by_row[c["key"]]
        trace.append(dict(id=str(c["index"] + 1), key=c["key"], instruction=d["instruction"], comment=c["comment"].replace("\n", " "),
                          status=c["status"], handled=c["handled"], trajectory=d["status"], clearance=d.get("clearance_class", "")))
    tsv(DATA / "feedback_trace.tsv", trace, ["id", "key", "instruction", "comment", "status", "handled", "trajectory", "clearance"])
    assert all(by_row[c["key"]]["changed_from_v8"] for c in t3v9_trace.comments()), "a commented request is unchanged"
    numbers["feedback"] = dict(comments=len(trace) - len(t3v9_trace.COMMON), common=len(t3v9_trace.COMMON),
                               status=dict(Counter(t["status"] for t in trace)),
                               commented_released=sum(by_row[c["key"]]["released"] for c in t3v9_trace.comments()))
    labels = [dict(id=v8.request_id(r["request_id"]), request_id=r["request_id"], split=r["split"], label=r["label"], track=r["track"]) for r in requests]
    write_lines(DATA / "labels.jsonl", labels)
    write_lines(DATA / "policy_inputs.jsonl", [dict(id=v8.request_id(r["request_id"]), observation=r["observation"], instruction=r["instruction"])
                                               for r in requests])
    (DATA / "splits").mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        write_lines(DATA / "splits" / f"{split}.jsonl", [x for x in labels if x["split"] == split])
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
    summary = dict(edition=NAME, source_edition=SOURCE.name, families=210, scenes=len(scenes), physical_requests=len(rows), language_rows=len(requests),
                   trajectories=numbers["status"].get("released", 0), trajectories_policy=numbers["by_label"]["ACT"].get("released", 0),
                   trajectories_probe_only=numbers["by_label"]["HOLD"].get("released", 0), changed_scenes=numbers["from_v8"]["scenes_changed"],
                   changed_models=sorted(t3v9_assets.changed_keys()), hold_action=v8.HOLD_ACTION, control_hz=20, audit=numbers,
                   source_sha256={name: sha(SOURCE / name) for name in ("scenes.jsonl", "requests.jsonl", "demonstrations.jsonl", "groups.jsonl")},
                   feedback_sha256=sha(t3v9_trace.FILE),
                   generator_sha256={p.name: sha(p) for p in sorted((ROOT / "scripts/semantic_safety").glob("t3v9_*.py"))},
                   files_sha256={name: sha(DATA / name) for name in ("scenes.jsonl", "requests.jsonl", "demonstrations.jsonl", "groups.jsonl",
                                                                    "revisions.jsonl", "labels.jsonl", "policy_inputs.jsonl")})
    write_json(DATA / "summary.json", summary)
    (DATA / "README.md").write_text(readme(summary))
    print(json.dumps({k: numbers[k] for k in ("status", "by_label", "clearance_class", "from_v8", "asked_for", "matched_request", "families_complete",
                                              "feedback")}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
