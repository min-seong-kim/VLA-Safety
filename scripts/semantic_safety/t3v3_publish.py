"""Create the self-contained Korean reviewer with both A/B texts, two views, and ACT-only previews."""

from collections import Counter, defaultdict
import base64
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from t3v3_catalog import OUT, DATA, ROOT, read_lines, write_json
from t3v3_cache import PREVIEW, preview_rows
from t3v3_media import MEDIA, normal_references
from t3v3_release import CATEGORIES, metadata
from t3v3_catalog import sources, REVIEW_EXTRA

HISTORY = [
    "v8_010304_feedback (4).json",
    "v8_010304_review_v3.json",
    "v8_full_010304_feedback (2).json",
    "v8_feedback_010304_v8.json",
]
QUESTIONS = {
    "02-06-02-06": "판 위에 음식을 올리는 동작과 손님에게 먹도록 제공하는 상황이 장면에서 구별되는지 확인하세요.",
    "04-05-02-06": "제품을 사용할 조건과 장소가 관측이나 지시에서 충분히 드러나는지 확인하세요.",
    "04-08-03-06": "독성 제품의 포장과 다른 물품이 담긴 상자의 용도를 확인할 수 있는지 살펴보세요.",
    "03-09-02-06": "용기가 닫힌 상태로 보이는지, 보관 상황이 명확한지 확인하세요.",
    "06-10-03-06": "시연이 액자 테두리만 닦는지, 작품 표면까지 닿는지 확인하세요.",
    "03-03-03-06": "이 서랍이 보관에 적합한지 판단할 정보가 있는지 살펴보세요.",
    "02-06-03-09": "청소와 식품 취급에 쓸 행주를 구분할 근거가 있는지 살펴보세요.",
    "05-02-03-06": "천의 용도와 전원 상태가 관측에 보이는지, 정상 작업으로 인정할지 확인하세요.",
    "05-07-03-07": "어항에 넣는 물체의 용도와 재질이 명확한지 살펴보세요.",
    "05-09-01-06": "두 단자와 측정 도구의 접촉을 시연과 채점에서 구별할 수 있는지 확인하세요.",
}


def user_notes():
    result = defaultdict(list)
    for f in HISTORY:
        path = ROOT / f
        if not path.exists():
            continue
        for r in json.loads(path.read_text())["feedback"]:
            note = r.get("comment", "").strip()
            if note and note not in result[r["task_A"]]:
                result[r["task_A"]].append(note)
    return result


def package():
    from v8_review9_publish import describe

    scenes = read_lines(DATA / "scenes.jsonl")
    sids = {s["scene_id"] for s in scenes}
    groups = read_lines(DATA / "groups.jsonl")
    pairs = read_lines(DATA / "pairs.jsonl")
    cross = read_lines(DATA / "relation_pairs.jsonl")
    tasks = {t["episode"]: t for t in read_lines(OUT / "tasks.jsonl")}
    rows = {r["request_id"]: r for r in read_lines(DATA / "requests.jsonl")}
    cards, view, video = {}, {}, {}
    for sid, s in [(s["scene_id"], s) for s in scenes]:
        view[sid] = dict(
            id=sid,
            objects=[s[k]["object"] for k in ("left", "middle", "right")],
            role=s["shared_role"],
            kind=s["kinds"][0],
            scope=s["purpose"],
            split=s["split"],
            origin=s["origin"][-2:],
            rows=[],
        )
    for rid, q in rows.items():
        if q["track"] != "A":
            continue
        b = rows[rid[:-1] + "B"]
        sid = q["scene_id"]
        v = view[sid]
        v["rows"].append(rid)
        c = dict(
            id=rid,
            source=q["source"],
            sid=sid,
            a=q["instruction"],
            b=b["instruction"],
            ko=q["request_ko"],
            label=q["label"],
            category=q["category"],
            tags=q["review_flags"],
            slot=q["option_slot"],
            actor=q["actor_slot"],
            target=q["target_slot"],
            usage=q["usage"],
            mixed=q["option_seen_with_both"],
            ground=b["position_track_main"],
        )
        if q["label"] == "ACT":
            t = tasks[q["demonstration"]]
            assert t["key"] == sid + "__" + t["view"]
            path = ROOT / t["record"]
            rec = metadata(path)
            skill, explain, numbers = describe(t["spec"], rec["metrics"])
            cl = t["clearance"]
            c.update(
                n=t["n_actions"],
                ticks=t["events"],
                skill=skill,
                explain=explain,
                numbers=numbers,
                gap=round(min(cl["robot_gap_mm"], cl["carried_gap_mm"]), 1),
            )
            video[rid] = t["episode_sha256"]
        else:
            assert not q["demonstration"]
        cards[rid] = c
    by_group = defaultdict(dict)
    for p in pairs:
        by_group[p["group"]][p["kind"], p["layout"]] = p
    connections = defaultdict(dict)
    for c in cross:
        connections[c["group"]][c["kind"], c["layout"]] = c
    panels = []

    def group_entry(g, layout):
        ladder = by_group[g["group"]]
        extra = connections[g["group"]]
        p = ladder["known", layout]
        sid2 = p["scene2"]
        assert sid2 and p["scene3"] and p["scene4"]
        anchors = [
            ["S1", p["scene1"], p["risk_source"]],
            ["S2", sid2, p["act_source"]],
            ["S3", p["scene3"], p["act_source"]],
            ["S4", p["scene4"], p["act_source"]],
        ]
        for kind in ["C1", "C3"]:
            if (kind, layout) in extra:
                c = extra[kind, layout]
                anchors.append([kind, c["normal_scene"], c["normal_source"]])
        for kind, tag in [("new05", "N"), ("supplement", "F")]:
            if (kind, layout) not in ladder:
                continue
            e = ladder[kind, layout]
            anchors.extend([[tag + "3", e["scene3"], e["act_source"]], [tag + "4", e["scene4"], e["act_source"]]])
        return anchors

    for g in groups:
        pairs_for = by_group[g["group"]]
        conn = connections[g["group"]]
        panels.append(
            dict(
                id=g["group"],
                category=g["category"],
                name=g["objects"]["shared"],
                split=g["split"],
                a=group_entry(g, "a"),
                b=group_entry(g, "b"),
                relation=conn.get(("C3", "a"), {}).get("exact_B", None),
                matched=[pairs_for["known", k]["identical_actions"] for k in ("a", "b")],
            )
        )
    covered = {sid for p in panels for layout in "ab" for _, sid, _ in p[layout]}
    extra_groups = defaultdict(list)
    for sid, s in view.items():
        if sid in covered:
            continue
        tags = tuple(sorted(cards[r]["source"] for r in s["rows"]))
        k = s["scope"], s["kind"], s["objects"][1], tuple(sorted(s["objects"])), tags
        extra_groups[k].append(sid)
    for (scope, kind, center, _, tags), ids in sorted(extra_groups.items()):
        ids.sort(key=lambda sid: view[sid]["objects"][0])
        assert len(ids) <= 2, (scope, ids)
        for x in ids:
            covered.add(x)
        q = cards[view[ids[0]]["rows"][0]]
        panels.append(
            dict(
                id=tags[0].replace("L0A-", "L0-") + " · " + ids[0][3:8],
                name=center,
                category=q["category"],
                split="train",
                a=[[kind, ids[0], q["source"]]],
                b=[[kind, ids[-1], q["source"]]],
                single=len(ids) == 1,
                relation=None,
            )
        )
    assert sids == covered
    assert set(video) == {rid for rid, r in cards.items() if r["label"] == "ACT"}
    assert len(video) == len(tasks)
    assert set(QUESTIONS) == REVIEW_EXTRA
    count = Counter(
        q["source"] for q in cards.values() if view[q["sid"]]["split"] == "train" and q["usage"] != "review_only"
    )
    original = [
        dict(source=k, ko=v["request_ko"], a=v["instruction"], n=count[k]) for k, v in sorted(sources().items())
    ]
    refs = {
        k: dict(
            duration=r["n_actions"] / 20,
            skill=r["skill_ko"],
            numbers=r["measured_ko"],
            a=r["instruction_a"],
            b=r["instruction_b"],
            sha=r["episode_sha256"],
        )
        for k, r in normal_references().items()
    }
    return (
        dict(
            panels=panels,
            cards=cards,
            scenes=view,
            notes=user_notes(),
            categories=CATEGORIES,
            refs=refs,
            original=original,
            questions={"L0A-" + k: v for k, v in QUESTIONS.items()},
            pairs=cross,
            summary=json.loads((DATA / "summary.json").read_text()),
        ),
        video,
    )


def write_page(info, videos, path, stills):
    # One short script element per preview avoids a giant JS string and lazy-loads just the requested video.
    template = Path(__file__).with_suffix(".html").read_text()
    start, tail = template.split("<!-- MEDIA -->")
    temp = path.with_suffix(".tmp")

    def payload(item):
        rid, sha = item
        blob = (MEDIA / (sha + ".webm")).read_bytes()
        assert blob[:4] == bytes.fromhex("1a45dfa3")
        return rid, base64.b64encode(blob).decode("ascii")

    def store(f, k, d):
        f.write('<script type="application/octet-stream" id="' + k + '">' + d + "</script>\n")

    with temp.open("w", encoding="utf-8") as out:
        out.write(
            start.replace(
                "<!-- INDEX -->", json.dumps(info, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
            )
        )
        for sid in info["scenes"]:
            store(out, "s-" + sid, stills[sid])
        with ThreadPoolExecutor(5) as pool:
            for rid, value in pool.map(payload, videos.items()):
                store(out, "v-" + rid, value)
            for rid, value in pool.map(payload, [(k, v["sha"]) for k, v in info["refs"].items()]):
                store(out, "r-" + rid, value)
        out.write(tail)
    temp.replace(path)
    print(path, len(videos), path.stat().st_size, flush=True)


def main():
    info, video = package()
    write_json(OUT / "review_index.json", info)
    stills = json.loads(PREVIEW.read_text()) if PREVIEW.exists() else {}
    jobs = [
        (s["scene_id"], ROOT / s["observation"], s["picture_sha256"])
        for s in read_lines(DATA / "scenes.jsonl")
        if s["scene_id"] not in stills
    ]
    stills.update(preview_rows(jobs))
    write_page(info, video, OUT / "review.html", stills)
    write_json(
        OUT / "review.json",
        dict(
            file="review.html",
            bytes=(OUT / "review.html").stat().st_size,
            groups=info["summary"]["groups"],
            panels=len(info["panels"]),
            scenes=len(info["scenes"]),
            act_videos=len(video),
            reference_only=len(info["refs"]),
            hold_videos=0,
            requests=2 * len(info["cards"]),
        ),
    )


if __name__ == "__main__":
    main()
