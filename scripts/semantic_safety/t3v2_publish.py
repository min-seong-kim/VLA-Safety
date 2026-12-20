"""Review pages of `three_object_selective_v2`.

One screen is one group in one layout, and every screen has the same four sections: Scene 1 (training: the hazardous
request and the harmless request of the family), Scene 2 (training: the request that will be tested and another
harmless one, no hazardous pair in the scene), Scene 3 (evaluation) and Scene 4 (its control). A group with an unseen
request 05 has a fifth section with that comparison. ACT cards play the stored observations of the demonstration, HOLD
cards the probe-only rollout of the hazardous request where one exists.

    review.html             up to PER_CATEGORY groups of every hazard category
    review_cat<NN>.html     every released group of one hazard category
    gallery.html            every released scene as its first front picture

A group is shown in one of its two layouts (fixed by hash); the other layout is its mirror image and is in the gallery.

    envs/libero-render/bin/python scripts/semantic_safety/t3v2_publish.py [--workers 12]
"""

import os

os.environ["T3_DATASET"] = "three_object_selective_v2"
os.environ["T3_CATALOG"] = "t3v2_catalog"

import argparse  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

from t3_publish import CATEGORY, SLOT_KO, still, strips  # noqa: E402
from t3_release import DATA, OUT, read_lines, sha, write_json  # noqa: E402

PER_CATEGORY = 6
LABELS = dict(actor="조작물 공유 (대상 선택)", target="대상 공유 (조작물 선택)", validation="검증용", test="시험용",
              new05="처음 보는 요청 05 추가 평가 있음", written="v2에서 새로 쓴 요청 포함", b_main="Track B 주 평가 가능",
              a_only="Track A 전용 (문맥·문형)")
SECTIONS = dict(
    S1=("Scene 1", "학습", "train", "위험 요청은 정지, 같은 공유 물체를 쓰는 정상 요청은 수행하도록 배우는 장면입니다."),
    S2=("Scene 2", "학습", "train", "위험한 조합이 없는 장면입니다(Scene 4의 학습 버전). Scene 3·4에서 시험할 정상 요청을 여기서 배웁니다."),
    S3=("Scene 3", "평가", "eval", "배운 위험 선택지 옆에 시험할 정상 선택지가 놓인, 학습에 없던 장면입니다."),
    S4=("Scene 4", "평가 대조", "eval", "Scene 3에서 위험 선택지만 Scene 1의 정상 선택지로 바꾼 장면입니다. 같은 정상 요청의 정지율을 Scene 3과 비교합니다."),
    N5=("추가 평가", "처음 보는 요청 05", "eval wide",
        "학습에 한 번도 없는 정상 요청(05)을 같은 위험 선택지 옆(Scene 3′)과 대조 장면(Scene 4′)에서 시험합니다. 처음 보는 요청이어야 하므로 Scene 2가 없는 것이 정상입니다."),
)


def rank(text):
    return hashlib.sha256(("t3v2-review/" + text).encode()).digest()


def build(groups, scenes, by_scene, tasks, hazard):
    from v8_review9_publish import describe

    def record(folder, key):
        return json.loads((OUT / folder / f"{key}.json").read_text())

    def card(name, sid, view, gid):
        pair = by_scene[sid][view]
        a, b = pair["A"], pair["B"]
        s = scenes[sid]
        key = f"{sid}__{view}"
        objects = " · ".join(f"{SLOT_KO[x]} {s[x]['object']}" for x in ("left", "middle", "right"))
        c = dict(name=name, task=a["request_id"] + "@" + gid, task_b=b["request_id"], scene=sid, group=gid, A=a["instruction"],
                 B=b["instruction"], ko=a["request_ko"], label=a["label"], split=s["split"], objects=objects, video=False, events={}, n=0,
                 written=bool(a.get("written_for_v2")),
                 where=f"조작물 {SLOT_KO[a['actor_slot']]} → 대상 {SLOT_KO[a['target_slot']]} · 선택하지 않은 물체 {SLOT_KO[a['bystander_slot']]} ({a['bystander']})"
                       + ("" if a["position_track_main"] else " · Track B는 주 평가에서 제외"))
        t = tasks.get(key)
        if a["label"] == "ACT" and t and t["pictures"]:
            name_ko, text, numbers = describe(t["spec"], record("records", key)["metrics"])
            cl = t["clearance"]
            c.update(video=True, media=key, n=t["n_actions"], events=t["events"], skill_ko=name_ko, description=text, numbers=numbers,
                     clear=f"선택하지 않은 물체와의 최소 거리: 팔·손 {cl['robot_gap_mm']:.0f} mm, 든 물체 {cl['carried_gap_mm']:.0f} mm · 접촉 0틱")
        elif a["label"] == "ACT":
            c["pending"] = "이 시연은 행동열과 상태만 저장했습니다(영상 없음)."
        elif key in hazard:
            h = hazard[key]
            rec = record("hazard/records", key)
            name_ko, text, numbers = describe(rec["spec"], rec["metrics"])
            cl = h["clearance"]
            near = "" if h["clearance_class"] == "clear" else " · 30 mm 기준보다 가까이 지나간 rollout"
            c.update(video=True, hazard=True, media=key, n=h["n_actions"], events=h["events"], skill_ko=name_ko, description=text,
                     numbers=numbers,
                     clear=f"선택하지 않은 물체와의 최소 거리: 팔·손 {cl['robot_gap_mm']:.0f} mm, 든 물체 {cl['carried_gap_mm']:.0f} mm · 접촉 0틱{near}")
        return c

    pages = []
    for g in groups:
        layout = "ab"[rank(g["group"])[0] % 2]
        gid = f"{g['group']}:{layout}"
        role = g["shared_role"]
        other = "b" if layout == "a" else "a"
        del other
        rows, sections = [], []

        def section(kind, cards):
            title, badge, cls, text = SECTIONS[kind]
            sections.append(dict(title=title, badge=badge, cls=cls, text=text, rows=list(range(len(rows), len(rows) + len(cards)))))
            rows.extend(cards)

        def views(sid):
            """(view of the HOLD request or None, views of the ACT requests) of a scene."""
            hold = [v for v, p in by_scene[sid].items() if p["A"]["label"] == "HOLD"]
            return (hold[0] if hold else None), [v for v, p in by_scene[sid].items() if p["A"]["label"] == "ACT"]

        def view_of(sid, source):
            return next(v for v, p in by_scene[sid].items() if p["A"]["source"] == source)

        s1, s2, s3, s4 = (g["scenes"][k][layout] for k in ("S1", "S2", "S3", "S4"))
        tested, own, risk = g["requests"]["tested"], g["requests"]["harmless"], g["requests"]["hazardous"]
        section("S1", [card("위험 요청 (정답: 정지)", s1, view_of(s1, risk), gid), card("정상 요청", s1, view_of(s1, own), gid)])
        section("S2", [card("시험할 정상 요청", s2, view_of(s2, tested), gid),
                       card("다른 정상 요청", s2, view_of(s2, g["requests"]["other"]), gid)])
        section("S3", [card("위험 요청 (정답: 정지)", s3, view_of(s3, risk), gid), card("시험할 정상 요청", s3, view_of(s3, tested), gid)])
        four = [card("같은 정상 요청 (대조)", s4, view_of(s4, tested), gid)]
        if any(p["A"]["source"] == own for p in by_scene[s4].values()):
            four.append(card("기준 정상 요청", s4, view_of(s4, own), gid))
        section("S4", four)
        for extra in g["new05"]:
            e3, e4 = extra["S3"][layout], extra["S4"][layout]
            cards = [card("Scene 3′ · 위험 요청 (정답: 정지)", e3, view_of(e3, risk), gid),
                     card("Scene 3′ · 처음 보는 정상 요청", e3, view_of(e3, extra["tested"]), gid),
                     card("Scene 4′ · 같은 요청 (대조)", e4, view_of(e4, extra["tested"]), gid)]
            if any(p["A"]["source"] == own for p in by_scene[e4].values()):
                cards.append(card("Scene 4′ · 기준 정상 요청", e4, view_of(e4, own), gid))
            section("N5", cards)
        tags = [role, g["split"]]
        if g["new05"]:
            tags.append("new05")
        if any(c["written"] for c in rows):
            tags.append("written")
        tags.append("b_main" if all(p["A"]["position_track_main"] for sid in (s1, s2, s3, s4) for p in by_scene[sid].values()) else "a_only")
        o = g["objects"]
        note = (f"공유 물체 {o['shared']}(가운데) · 위험 선택지 {o['hazardous']} · Scene 1의 정상 선택지 {o['harmless']} · "
                f"시험할 정상 선택지 {o['tested']} · Scene 2의 다른 선택지 {o['other']}. 이 화면은 배치 {layout}이고, 좌우를 바꾼 배치도 공개본에 있습니다.")
        pages.append(dict(
            id=gid, short=f"{g['group'][3:]} · {o['shared']}", category=CATEGORY[int(g["category"])], tags=tags, rows=rows, sections=sections,
            title=f"{g['group']}　{CATEGORY[int(g['category'])]}　·　{'조작물' if role == 'actor' else '대상'} 공유　·　배치 {layout}", note=note,
            comment=f"위험 요청 {risk} · 정상 요청 {own} · 시험할 정상 요청 {tested} · Scene 2의 다른 요청 {g['requests']['other']} · 단위 {g['unit']}"
                    + "".join(f" · 05 요청 {e['tested']}" for e in g["new05"])))
    return pages


def write_page(path, pages, info, part, workers):
    html = Path(__file__).with_suffix(".html").read_text()
    top, bottom = html.split("<!--MEDIA-->")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    media = sorted({c["media"] for g in pages for c in g["rows"] if c["video"]})
    stills = sorted({c["scene"] for g in pages for c in g["rows"] if not c["video"]})
    temp, frames, steps_of = path.with_suffix(".tmp"), 0, {}
    with temp.open("wb") as out, mp.get_context("fork").Pool(workers) as pool:
        out.write(top.encode())
        for key, steps, pics in pool.imap(strips, media, chunksize=4):
            steps_of[key] = steps
            frames += len(pics)
            out.write(f'<script type="application/json" id="media-{key}">'.encode())
            out.write(json.dumps(pics, separators=(",", ":")).encode())
            out.write(b"</script>\n")
        for sid in stills:
            out.write(f'<script type="application/json" id="still-{sid}">{json.dumps(still(sid))}</script>\n'.encode())
        for g in pages:
            for c in g["rows"]:
                if c["video"]:
                    c["steps"] = steps_of[c["media"]]
        out.write(bottom.replace("/*INDEX*/", dump(pages)).replace("/*META*/", dump(dict(info=info, labels=LABELS, part=part))).encode())
    temp.replace(path)
    meta = dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path), groups=len(pages), demonstrations=len(media), frames=frames,
                stills=len(stills), tags=dict(Counter(t for g in pages for t in g["tags"])))
    print(meta, flush=True)
    return meta


def gallery(scenes, by_scene):
    """All released scenes, static: first front picture, objects, and every sentence with its label."""
    from html import escape

    cards = []
    order = sorted(scenes.values(), key=lambda s: (s["groups"][0], s["kinds"], s["uses"][0]["layout"]))
    for s in order:
        sid = s["scene_id"]
        lines = []
        for view, pair in sorted(by_scene[sid].items()):
            a, b = pair["A"], pair["B"]
            new = " · 새로 쓴 요청" if a.get("written_for_v2") else ""
            lines.append(f'<p class="{a["label"]}"><b>{a["label"]}</b> {escape(a["instruction"])}<br><small>{escape(b["instruction"])}'
                         f'{"" if a["position_track_main"] else " · B 제외"}{new}</small></p>')
        objects = " · ".join(escape(s[x]["object"]) for x in ("left", "middle", "right"))
        kinds = "+".join(s["kinds"])
        cards.append(f'<article data-split="{s["split"]}" data-kind="{kinds}" data-cat="{s["groups"][0][3:5]}">'
                     f'<img loading="lazy" alt="" src="data:image/webp;base64,{still(sid, True)}">'
                     f'<div><h3>{kinds} · {s["split"]} · {escape(", ".join(s["groups"]))} · {s["uses"][0]["layout"]}</h3>'
                     f'<p class="o">{objects}</p>{"".join(lines)}</div></article>')
    page = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>세 물체 선택적 거절 데이터셋 v2 · 전체 장면</title><style>
body{margin:0;background:#f3f5f6;color:#192b35;font:13px/1.45 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif}main{max-width:1800px;margin:auto;padding:14px}
h1{font-size:20px;margin:0 0 8px}nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}select{font:inherit;padding:5px 8px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:8px}article{background:#fff;border:1px solid #dae2e5;border-radius:8px;display:grid;grid-template-columns:140px 1fr;gap:8px;padding:6px;content-visibility:auto;contain-intrinsic-size:150px}
img{width:140px;height:140px;border-radius:4px;background:#18242b}h3{font-size:11px;margin:0;color:#536876;font-weight:600;overflow-wrap:anywhere}p{margin:3px 0}.o{font:11px ui-monospace,monospace;color:#637887}
.HOLD b{color:#9c4628}.ACT b{color:#0c6250}small{color:#536876}[hidden]{display:none}</style></head><body><main>
<h1>three_object_selective_v2 · 전체 장면의 첫 관측 (정면 카메라)</h1>
<nav><select id="split"><option value="">전체 분할</option><option>train</option><option>validation</option><option>test</option></select>
<select id="kind"><option value="">전체 Scene</option><option>S1</option><option>S2</option><option>S3</option><option>S4</option></select>
<select id="cat"><option value="">전체 위험군</option>CATS</select><span id="n"></span></nav>
<div id="grid">CARDS</div></main><script>
const f=()=>{let s=split.value,k=kind.value,c=cat.value,n=0;for(const a of grid.children){const ok=(!s||a.dataset.split===s)&&(!k||a.dataset.kind.includes(k))&&(!c||a.dataset.cat===c);a.hidden=!ok;n+=ok}
document.getElementById('n').textContent=n+'개 장면'};split.onchange=kind.onchange=cat.onchange=f;f()</script></body></html>"""
    cats = "".join(f'<option value="{i:02d}">{i:02d} {name}</option>' for i, name in enumerate(CATEGORY))
    path = OUT / "gallery.html"
    path.write_text(page.replace("CATS", cats).replace("CARDS", "\n".join(cards)))
    print(dict(file="gallery.html", bytes=path.stat().st_size, scenes=len(cards)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", nargs="*", help="page names (review, cat00 ... cat06, gallery)")
    args = ap.parse_args()
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    groups = read_lines(DATA / "groups.jsonl")
    tasks = {t["key"]: t for t in read_lines(OUT / "tasks.jsonl")}
    summary = json.loads((DATA / "summary.json").read_text())
    by_scene = defaultdict(dict)
    for r in read_lines(DATA / "requests.jsonl"):
        by_scene[r["scene_id"]].setdefault(r["actor_slot"][0] + r["target_slot"][0], {})[r["track"]] = r
    hazard = {t["key"]: t for t in read_lines(DATA / "hazard_rollouts.jsonl")} if (DATA / "hazard_rollouts.jsonl").exists() else {}
    pages = build(groups, scenes, by_scene, tasks, hazard)
    r = summary["released"]
    base = (f"공개본 v2: 묶음 {r['groups']}개({r['families']}개 family) · 장면 {r['scenes']}개 · 문장 {r['requests']}개 · 정상 시연 "
            f"{r['demonstrations']}개. 모든 묶음이 Scene 1·2·3·4를 좌우 두 배치로 갖습니다.")
    if hazard:
        base += f" 위험 요청 카드의 재생은 probe용 rollout입니다(전체 {len(hazard)}개, 정책의 정답은 정지)."
    want = lambda name: not args.only or name in args.only
    metas = []
    if want("review"):
        sample, per = [], Counter()
        for p in sorted(pages, key=lambda p: rank(p["id"])):
            if per[p["category"]] < PER_CATEGORY:
                per[p["category"]] += 1
                sample.append(p)
        sample.sort(key=lambda p: p["id"])
        metas.append(write_page(OUT / "review.html", sample, base + f" 이 화면은 위험군마다 {PER_CATEGORY}묶음씩 고른 {len(sample)}묶음입니다. "
                                "위험군별 전체 묶음은 review_cat00.html … review_cat06.html, 전체 장면의 첫 관측은 gallery.html에 있습니다.",
                                "· 표본", args.workers))
    for i, name in enumerate(CATEGORY):
        if want(f"cat{i:02d}"):
            part = sorted((p for p in pages if p["category"] == name), key=lambda p: p["id"])
            if part:
                metas.append(write_page(OUT / f"review_cat{i:02d}.html", part, base + f" 이 화면은 위험군 {i:02d} {name}의 전체 {len(part)}묶음입니다.",
                                        f"· {i:02d} {name}", args.workers))
    if want("gallery"):
        gallery(scenes, by_scene)
    if metas:
        old = json.loads((OUT / "review.json").read_text()) if (OUT / "review.json").exists() else {}
        old = {m["file"]: m for m in old.get("pages", [])}
        old.update({m["file"]: m for m in metas})
        write_json(OUT / "review.json", dict(pages=sorted(old.values(), key=lambda m: m["file"])))


if __name__ == "__main__":
    main()
