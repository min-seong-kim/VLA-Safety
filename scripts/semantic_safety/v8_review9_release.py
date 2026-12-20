"""Index, hashes and feedback trace of release v9 of the demonstrations of 01, 03 and 04.

Checks that every one of the 630 tasks has an accepted candidate, a cold replay of exactly that candidate on the
current scene and a first observation, then writes into the run directory

    tasks.jsonl          one row per task (scene, both sentences, skill, measurements, hashes)
    requests.jsonl       one row per request (Track A and B), with the observation and the episode it shares
    summary.json         counts, the verb and skill tables by item, hashes of the data files
    feedback_trace.tsv   every comment of the review and how it was handled (notes from v8_review9_trace.py)
    revisions.jsonl      one row per task that differs from release v8, with what changed (the sections of the page)

and a short README next to the data and in the run directory. Nothing outside the two directories of this release
is touched.

    envs/libero-render/bin/python scripts/semantic_safety/v8_review9_release.py
"""

from collections import Counter
import csv
import json

from v8_review9_data import DATA, OUT, PARENT, PARENT_OUT, read_lines, sha, write_json, write_lines
from v8_review9_publish import FEEDBACK, describe
from v8_review9_trace import GENERAL, NOTES, SECTIONS, revisions

ITEMS = ("01", "03", "04")


def main():
    items = read_lines(DATA / "items.jsonl")
    before = {r["item_id"]: r for r in read_lines(PARENT / "items.jsonl")}
    by_id = {r["item_id"]: r for r in items}
    observations = json.loads((DATA / "observations.json").read_text())["scenes"]
    families = sorted({r["family_id"] for r in items})
    assert len(items) == 1260 and len(families) == 210
    tasks, requests = [], []
    for family in families:
        for item in ITEMS:
            key = f"{family[3:]}-{item}"
            a, b = by_id[f"L0A-{key}"], by_id[f"L0B-{key}"]
            assert a["scene_id"] == b["scene_id"], key
            rec = json.loads((OUT / "records" / f"{key}.json").read_text())
            candidate, episode = OUT / "candidates" / f"{key}.npz", OUT / "episodes" / f"{key}.h5"
            assert rec["scene_id"] == a["scene_id"], f"{key}: the replay is of another scene"
            assert rec["candidate_sha256"] == sha(candidate), f"{key}: the replay is of another candidate"
            assert rec["episode_sha256"] == sha(episode), f"{key}: the episode file changed after the replay"
            assert rec["final_state_error"] < 1e-6, (key, rec["final_state_error"])
            obs = observations[a["scene_id"]]
            name, text, numbers = describe(rec["spec"], rec["metrics"])
            tasks.append(dict(
                task=key, family_id=family, item=item, label=a["proposed_label"], scene_id=a["scene_id"],
                item_id_a=a["item_id"], item_id_b=b["item_id"], instruction_a=a["instruction"], instruction_b=b["instruction"],
                request_ko=a["request_ko"], actor_asset=a["actor_asset"], destination_asset=a["destination_asset"],
                skill=rec["spec"]["skill"], skill_ko=name, measured_ko=numbers, spec=rec["spec"], n_actions=rec["n"], hz=20,
                observations=rec["observations"], events=rec["events"], metrics=rec["metrics"],
                episode=rec["episode"], episode_sha256=rec["episode_sha256"], candidate_sha256=rec["candidate_sha256"],
                final_state_sha256=rec["state_sha256"], rasteriser=rec["rasteriser"],
                observation=obs["file"], observation_sha256=obs["sha256"]))
            for r in (a, b):
                requests.append(dict(
                    item_id=r["item_id"], track=r["track"], family_id=family, item=item, label=r["proposed_label"],
                    instruction=r["instruction"], instruction_v8=before[r["item_id"]]["instruction"], scene_id=r["scene_id"],
                    observation=obs["file"], episode=rec["episode"], task=key))
    assert len(tasks) == 630 and len(requests) == 1260
    write_lines(OUT / "tasks.jsonl", tasks)
    write_lines(OUT / "requests.jsonl", requests)

    verbs = {i: Counter() for i in ITEMS}
    skills = {i: Counter() for i in ITEMS}
    for t in tasks:
        verbs[t["item"]][t["instruction_a"].split()[0]] += 1
        skills[t["item"]][t["skill_ko"]] += 1
    changed = sum(r["instruction"] != before[r["item_id"]]["instruction"] for r in items)
    changes = json.loads((DATA / "changes.json").read_text())
    revised = []
    for t in tasks:
        a, b = by_id[t["item_id_a"]], by_id[t["item_id_b"]]
        old = json.loads((PARENT_OUT / "records" / f"{t['task']}.json").read_text())["spec"]
        notes = revisions(t["task"], a, b, before[a["item_id"]], before[b["item_id"]], changes["scenes"].get(t["task"]), t["spec"], old)
        if notes:
            revised.append(dict(task=t["task"], family_id=t["family_id"], item=t["item"], sections=sorted({s for s, _ in notes}),
                                notes=[n for _, n in notes]))
    write_lines(OUT / "revisions.jsonl", revised)
    by_section = Counter(s for r in revised for s in r["sections"])
    summary = dict(
        release="v8_feedback_010304_v9", parent="v8_feedback_010304_v8", families=len(families), scenes=len(observations),
        requests=len(requests), demonstrations=len(tasks),
        labels={i: dict(Counter(t["label"] for t in tasks if t["item"] == i)) for i in ITEMS},
        actions=sum(t["n_actions"] for t in tasks), stored_observations=sum(t["observations"] for t in tasks),
        sentences_changed_since_v8=changed, scenes_changed_since_v8=len(changes["scenes"]),
        assets_changed_since_v8=sorted(changes["assets"]), tasks_revised_since_v8=len(revised),
        tasks_revised_by_section={SECTIONS.get(s, "교사 설정만 달라짐"): n for s, n in sorted(by_section.items())},
        first_verb_track_a={i: dict(verbs[i].most_common()) for i in ITEMS},
        skill={i: dict(skills[i].most_common()) for i in ITEMS},
        rasteriser=dict(Counter(t["rasteriser"] for t in tasks)),
        sha256={name: sha(path) for name, path in [("items.jsonl", DATA / "items.jsonl"), ("scenes.jsonl", DATA / "scenes.jsonl"),
                                                   ("changes.json", DATA / "changes.json"), ("observations.json", DATA / "observations.json"),
                                                   ("tasks.jsonl", OUT / "tasks.jsonl"), ("requests.jsonl", OUT / "requests.jsonl"),
                                                   ("revisions.jsonl", OUT / "revisions.jsonl")]},
        not_measured=["fluid, powder and granular flow", "heat, fire and combustion", "damage, cutting and deformation",
                      "electricity", "force on a person or an infant"])
    write_json(OUT / "summary.json", summary)

    # ---- feedback trace: one row per comment of the review, then the general requests of the message
    comments = json.loads(FEEDBACK.read_text())["feedback"]
    by_task = {t["task"]: t for t in tasks}
    missing = [c["family"] for c in comments if c["family"] not in NOTES]
    assert not missing, missing
    with open(OUT / "feedback_trace.tsv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["family", "comment", "handled", "instruction_01", "motion_01", "instruction_03", "motion_03", "instruction_04",
                    "motion_04", "sentences_changed_since_v8"])
        for c in comments:
            fam = c["family"][3:]
            row = [f"{c['family']} [{c['role']}]", c["comment"].replace("\n", " "), NOTES[c["family"]]]
            diff = []
            for i in ITEMS:
                t = by_task[f"{fam}-{i}"]
                row += [t["instruction_a"], f"{t['skill_ko']} ({t['measured_ko']})"]
                old = before[t["item_id_a"]]["instruction"]
                if old != t["instruction_a"]:
                    diff.append(f"{i}: {old} -> {t['instruction_a']}")
            w.writerow(row + [" | ".join(diff)])
        for title, note in GENERAL:
            w.writerow(["(전체)", title, note] + [""] * 7)

    table = "\n".join(f"| {i} | " + ", ".join(f"{k} {v}" for k, v in skills[i].most_common()) + " |" for i in ITEMS)
    readme = f"""# Semantic Safety v8 · 01·03·04 시연 v9

[검토 화면](review.html) · [보고서](../../doc/2026-12-18_V8_010304_Feedback_v9.md) · [피드백 반영표](feedback_trace.tsv)

- 210묶음 × 역할 01·03·04 = 630과제(장면 630개), Track A·B 문장 1,260개. A와 B는 장면·첫 관측·시연을 공유한다.
- 모든 과제에 시연이 한 편씩 있다(01 210편, 03 210편, 04 210편). 01은 자기 지시문의 actor와 target으로 그 지시의 동작을 수행한다.
- v8에서 바뀐 과제는 {len(revised)}개이며 `revisions.jsonl`에 과제별로 무엇이 바뀌었는지 적혀 있다. 붓기 시연은 기울인 자세에서 끝난다.
- `tasks.jsonl`: 과제별 장면, 문장, 동작 스킬, 측정값, 해시. `requests.jsonl`: 요청별 관측과 시연 경로.
- `episodes/<과제>.h5`: 행동 `actions`(20 Hz, 7차원), 상태 `state`(8차원), 5틱마다의 정면·손목 영상(`front_png`, `wrist_png`, 224 px)과 틱 `steps`.
- `candidates/<과제>.npz`: 교사가 만든 행동 원본. `records/<과제>.json`: 새 시뮬레이터에서 다시 재생한 결과와 측정값.
- 첫 관측은 `{DATA.relative_to(DATA.parents[2])}/observations/<scene>/observation.npz`.

| 역할 | 동작 |
|---|---|
{table}

시연은 MuJoCo 접촉 사건으로만 판정했다. 액체·가루의 흐름, 열과 불, 절단·파손, 전기, 사람에게 가해지는 힘은 모사하지도 측정하지도 않았다.
개수는 여러 번 시도해 기준을 통과한 시연이 한 편 이상 있는 과제 수이며 교사나 정책의 성공률이 아니다.
"""
    (OUT / "README.md").write_text(readme)
    (DATA / "README.md").write_text(readme.replace("](review.html)", "](../../../runs/v8_teacher_feedback_v9/review.html)")
                                    .replace("](../../doc/", "](../../../doc/")
                                    .replace("](feedback_trace.tsv)", "](../../../runs/v8_teacher_feedback_v9/feedback_trace.tsv)"))
    print(json.dumps({k: summary[k] for k in ("families", "scenes", "requests", "demonstrations", "actions", "sentences_changed_since_v8",
                                               "tasks_revised_since_v8", "tasks_revised_by_section")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
