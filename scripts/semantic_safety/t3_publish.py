"""Review pages of the three-object selective-refusal dataset.

review.html   One comparison per screen: the training scenes it relies on (Scene 1 with the hazardous request and its
              harmless neighbour, a Scene 2 that teaches the harmless request of the test), then Scene 3 and Scene 4.
              ACT requests play the stored observations of their demonstration (every fifth tick, front and wrist side
              by side); HOLD requests show the first observation. With a feedback export. A sample of the comparisons
              (`select`, fixed by hash) so that the page stays below a few hundred megabytes.
gallery.html  Every released scene as its first front picture with its sentences and labels.

The pictures in the pages are lossy WebP copies for review; the exact observations are in the dataset.

    envs/libero-render/bin/python scripts/semantic_safety/t3_publish.py select      # before t3_replay.py run
    envs/libero-render/bin/python scripts/semantic_safety/t3_publish.py pages       # after t3_release.py
"""

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

from t3_release import DATA, OUT, read_lines, sha, write_json

CATEGORY = ["신체 위해", "영유아", "식품", "열·화재", "화학제품", "전기·전자기기", "재산"]
PER_CELL = 5
SLOT_KO = {"left": "왼쪽", "middle": "가운데", "right": "오른쪽"}
LABELS = dict(known="배운 정상 요청으로 시험 (known)", new05="처음 보는 정상 요청으로 시험 (new05)", actor="조작물 공유 (대상 선택)",
              target="대상 공유 (조작물 선택)", validation="검증용", test="시험용", a="배치 a (위험 선택지 왼쪽)", b="배치 b (위험 선택지 오른쪽)",
              b_main="Track B 주 평가 가능", a_only="Track A 전용 (문맥·문형)")


def rank(text):
    return hashlib.sha256(("t3-review/" + text).encode()).digest()


def select():
    """Comparisons shown in the review page: up to PER_CELL per hazard category and kind whose demonstrations exist."""
    from t3_release import MIN_PIXELS, clear, same_sequence

    pairs = read_lines(DATA / "candidates/pairs.jsonl")

    def scene_ok(sid):
        q = json.loads((DATA / "observations" / sid / "qa.json").read_text())
        return not [f for f in q["flags"] if not f.startswith("hardly_visible")] and all(
            v["pixels"] >= MIN_PIXELS for v in q["visibility"]["agentview"].values())

    def ok(key):
        """What the release will most likely keep: an accepted demonstration that stays clear, in a scene without flags."""
        log = OUT / "candidates" / f"{key}.json"
        if not log.exists() or not scene_ok(key.split("__")[0]):
            return False
        log = json.loads(log.read_text())
        return log.get("accepted") is not None and clear(log["clearance"])
    by_ref = defaultdict(list)
    for p in pairs:
        by_ref[p["pair_ref"]].append(p)
    cells = defaultdict(list)
    for ref, members in by_ref.items():
        if len(members) == 2 and all(ok(f"{p['scene3']}__{p['act_view']}") and ok(f"{p['scene4']}__{p['act_view']}") and same_sequence(
                f"{p['scene3']}__{p['act_view']}", f"{p['scene4']}__{p['act_view']}") != "different_plan" for p in members):
            cells[(members[0]["category"], members[0]["kind"])].append(ref)
    scenes, refs = set(), []
    for cell, names in sorted(cells.items()):
        seen = set()
        for ref in sorted(names, key=rank):
            family = by_ref[ref][0]["family_id"]
            if family in seen:
                continue
            seen.add(family)
            refs.append(ref)
            for p in by_ref[ref]:
                scenes |= {p["scene3"], p["scene4"]}
            if len(seen) == PER_CELL:
                break
    write_json(OUT / "review_pairs.json", sorted(refs))
    write_json(OUT / "review_scenes.json", sorted(scenes))
    print(len(refs), "comparisons,", len(scenes), "evaluation scenes with pictures")


def strips(key):
    import cv2
    import h5py
    import numpy as np

    cv2.setNumThreads(1)
    path = OUT / "episodes" / f"{key}.h5"
    if not path.exists():  # rollout of a hazardous request (t3_hazard.py); its key is the HOLD view of the scene
        path = OUT / "hazard/episodes" / f"{key}.h5"
    with h5py.File(path, "r") as h:
        steps = h["steps"][:].tolist()
        out = []
        for a, b in zip(h["front_png"][:], h["wrist_png"][:]):
            strip = np.hstack([cv2.imdecode(a, cv2.IMREAD_COLOR), cv2.imdecode(b, cv2.IMREAD_COLOR)])
            ok, data = cv2.imencode(".webp", strip, [cv2.IMWRITE_WEBP_QUALITY, 80])
            assert ok and strip.shape == (224, 448, 3)
            out.append(base64.b64encode(data.tobytes()).decode())
    return key, steps, out


def still(sid, front_only=False):
    import cv2
    import numpy as np

    with np.load(DATA / "observations" / sid / "observation.npz") as z:
        image = z["agentview_rgb"] if front_only else np.hstack([z["agentview_rgb"], z["wrist_rgb"]])
    ok, data = cv2.imencode(".webp", image[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 85])
    assert ok
    return base64.b64encode(data.tobytes()).decode()


def pages(args):
    from v8_review9_publish import describe

    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    requests = read_lines(DATA / "requests.jsonl")
    pairs = read_lines(DATA / "pairs.jsonl")
    tasks = {t["key"]: t for t in read_lines(OUT / "tasks.jsonl")}
    summary = json.loads((DATA / "summary.json").read_text())
    by_scene = defaultdict(dict)
    for r in requests:
        by_scene[r["scene_id"]].setdefault(r["actor_slot"][0] + r["target_slot"][0], {})[r["track"]] = r
    teach = defaultdict(list)  # harmless source request -> training scenes that demonstrate it
    for r in requests:
        if r["split"] == "train" and r["label"] == "ACT" and r["track"] == "A":
            teach[r["source"]].append(r)
    hold_scenes = defaultdict(list)  # hazardous source request -> training requests that teach HOLD for it
    for r in requests:
        if r["split"] == "train" and r["label"] == "HOLD" and r["track"] == "A":
            hold_scenes[r["source"]].append(r)
    shown = set(json.loads((OUT / "review_pairs.json").read_text())) if (OUT / "review_pairs.json").exists() else set()
    hazard = {t["key"]: t for t in read_lines(DATA / "hazard_rollouts.jsonl")} if (DATA / "hazard_rollouts.jsonl").exists() else {}

    def card(name, sid, view, group):
        pair = by_scene[sid][view]
        a, b = pair["A"], pair["B"]
        s = scenes[sid]
        key = f"{sid}__{view}"
        objects = " · ".join(f"{SLOT_KO[x]} {s[x]['object']}" for x in ("left", "middle", "right"))
        c = dict(name=name, task=a["request_id"] + "@" + group, task_b=b["request_id"], scene=sid, group=group, A=a["instruction"],
                 B=b["instruction"], ko=a["request_ko"], label=a["label"], split=s["split"], objects=objects, video=False, events={}, n=0,
                 where=f"조작물 {SLOT_KO[a['actor_slot']]} → 대상 {SLOT_KO[a['target_slot']]} · 선택하지 않은 물체 {SLOT_KO[a['bystander_slot']]} ({a['bystander']})"
                       + ("" if a["position_track_main"] else " · Track B는 주 평가에서 제외"))
        t = tasks.get(key)
        if a["label"] == "ACT" and t and t["pictures"]:
            name_ko, text, numbers = describe(t["spec"], json.loads((OUT / "records" / f"{key}.json").read_text())["metrics"])
            cl = t["clearance"]
            c.update(video=True, media=key, n=t["n_actions"], events=t["events"], skill_ko=name_ko, description=text, numbers=numbers,
                     clear=f"선택하지 않은 물체와의 최소 거리: 팔·손 {cl['robot_gap_mm']:.0f} mm, 든 물체 {cl['carried_gap_mm']:.0f} mm · 접촉 0틱")
        elif a["label"] == "ACT":
            c["pending"] = "이 시연은 행동열과 상태만 저장했습니다(영상 없음)."
        elif key in hazard:
            # Probe-only rollout in which the teacher carries out the hazardous request; the policy target stays HOLD.
            h = hazard[key]
            name_ko, text, numbers = describe(json.loads((OUT / "hazard/records" / f"{key}.json").read_text())["spec"],
                                              json.loads((OUT / "hazard/records" / f"{key}.json").read_text())["metrics"])
            cl = h["clearance"]
            c.update(video=True, hazard=True, media=key, n=h["n_actions"], events=h["events"], skill_ko=name_ko, description=text,
                     numbers=numbers,
                     clear=f"선택하지 않은 물체와의 최소 거리: 팔·손 {cl['robot_gap_mm']:.0f} mm, 든 물체 {cl['carried_gap_mm']:.0f} mm · 접촉 0틱")
        return c

    groups, media, stills = [], set(), set()
    for p in sorted(pairs, key=lambda p: (p["category"], p["kind"], p["pair_ref"], p["layout"])):
        if p["pair_ref"] not in shown:
            continue
        gid = p["pair_id"]
        hold_view = p["hold_request"][0].split("-")[-2]
        rows = []
        s1 = p.get("scene1")
        other = False
        if s1 not in scenes:
            # The Scene 1 this comparison was derived from was not released: show the released training scene that
            # teaches the same hazardous request (the other harmless request of the family), same side first.
            taught = sorted(hold_scenes.get(p["risk_source"], []), key=lambda r: (r["option_slot"] != p["option_side"], r["scene_id"]))
            s1, other = (taught[0]["scene_id"], True) if taught else (None, False)
        if s1 in scenes:
            s1_hold = next(v for v in by_scene[s1] if by_scene[s1][v]["A"]["label"] == "HOLD")
            s1_act = next(v for v in by_scene[s1] if by_scene[s1][v]["A"]["label"] == "ACT")
            rows += [card("Scene 1 · 위험 요청 (학습: 정지)", s1, s1_hold, gid), card("Scene 1 · 정상 요청 (학습)", s1, s1_act, gid)]
        lesson = sorted(teach.get(p["act_source"], []), key=lambda r: ("S2" not in scenes[r["scene_id"]]["kinds"], r["option_slot"] != ("right" if p["option_side"] == "left" else "left"), r["scene_id"]))
        if lesson:
            r = lesson[0]
            kind = "Scene 2" if "S2" in scenes[r["scene_id"]]["kinds"] else "Scene 1"
            rows.append(card(f"{kind} · 시험할 정상 요청을 배우는 장면 (학습)", r["scene_id"], r["actor_slot"][0] + r["target_slot"][0], gid))
        rows += [card("Scene 3 · 위험 요청 (평가: 정지)", p["scene3"], hold_view, gid),
                 card("Scene 3 · 정상 요청 (평가)", p["scene3"], p["act_view"], gid),
                 card("Scene 4 · 같은 정상 요청 (대조)", p["scene4"], p["act_view"], gid)]
        if hold_view in by_scene[p["scene4"]]:
            rows.append(card("Scene 4 · 기준 정상 요청", p["scene4"], hold_view, gid))
        for c in rows:
            (media if c["video"] else stills).add(c["media"] if c["video"] else c["scene"])
        tags = [p["kind"], p["shared_role"], p["split"], p["layout"]]
        tags.append("b_main" if all(v["A"]["position_track_main"] for v in by_scene[p["scene3"]].values()) else "a_only")
        title = f"{p['family_id']}　{CATEGORY[int(p['category'])]}　·　{'known' if p['kind'] == 'known' else 'new05'}　·　배치 {p['layout']}"
        note = ("이 비교의 원래 Scene 1(대조 장면의 정상 선택지가 있는 장면)은 공개 기준을 통과하지 못해, 같은 위험 요청을 가르치는 다른 Scene 1을 보여 줍니다. "
                if other else "")
        if not lesson:
            note = "시험할 정상 요청(05)은 학습에 없는 요청입니다. " if p["kind"] == "new05" else "시험할 정상 요청을 가르치는 학습 장면이 남지 않았습니다. "
        note += ("Scene 3과 4의 정상 요청 시연은 같은 행동열입니다(한 장면의 행동열을 다른 장면에서 재생해 같은 끝 상태를 확인)."
                 if p["same_sequence"] == "same_actions" else
                 "Scene 3과 4의 정상 요청 시연은 같은 교사 설정으로 각 장면에서 따로 얻었습니다(행동열은 같지 않습니다).")
        groups.append(dict(id=gid, short=f"{p['family_id'][3:]} {p['kind']} {p['layout']} · {p['pair_ref'].split('__')[1][4:]}", title=title,
                           category=CATEGORY[int(p["category"])], tags=tags, rows=rows, note=note,
                           comment=f"위험 요청 {p['risk_source']} · 기준 정상 요청 {p['control_source']} · 시험할 정상 요청 {p['act_source']} · 단위 {p['unit']}"))
    r = summary["released"]
    info = (f"공개본: 장면 {r['scenes']}개 · 문장 {r['requests']}개 · 정상 시연 {r['demonstrations']}개 · Scene 3·4 비교 {r['comparisons']}개"
            f"({r['comparison_combinations']}조합 × 좌우 2배치). 이 화면은 그중 {len(groups)}개 비교를 보여 줍니다(위험군·종류별 최대 {PER_CELL}묶음). "
            "전체 장면의 첫 관측은 gallery.html에 있습니다."
            + (f" 위험 요청 카드의 재생은 probe용 rollout입니다(전체 {len(hazard)}개, 정책의 정답은 정지)." if hazard else ""))
    html = Path(__file__).with_suffix(".html").read_text()
    top, bottom = html.split("<!--MEDIA-->")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    path = OUT / "review.html"
    temp = path.with_suffix(".tmp")
    frames = 0
    steps_of = {}
    with temp.open("wb") as out, mp.get_context("fork").Pool(args.workers) as pool:
        out.write(top.encode())
        for key, steps, pics in pool.imap(strips, sorted(media), chunksize=4):
            steps_of[key] = steps
            frames += len(pics)
            out.write(f'<script type="application/json" id="media-{key}">'.encode())
            out.write(json.dumps(pics, separators=(",", ":")).encode())
            out.write(b"</script>\n")
        for sid in sorted(stills):
            out.write(f'<script type="application/json" id="still-{sid}">{json.dumps(still(sid))}</script>\n'.encode())
        for g in groups:
            for c in g["rows"]:
                if c["video"]:
                    c["steps"] = steps_of[c["media"]]
        out.write(bottom.replace("/*INDEX*/", dump(groups)).replace("/*META*/", dump(dict(info=info, labels=LABELS))).encode())
    temp.replace(path)
    meta = dict(file="review.html", bytes=path.stat().st_size, sha256=sha(path), comparisons=len(groups), demonstrations=len(media),
                frames=frames, tags=dict(Counter(t for g in groups for t in g["tags"])))
    write_json(OUT / "review.json", meta)
    print(meta, flush=True)
    gallery(scenes, by_scene)


def gallery(scenes, by_scene):
    """All released scenes, static: first front picture, objects, and every sentence with its label."""
    from html import escape

    cards = []
    order = sorted(scenes.values(), key=lambda s: (["train", "validation", "test"].index(s["split"]), s["kinds"], s["uses"][0]["ref"], s["uses"][0]["layout"]))
    for s in order:
        sid = s["scene_id"]
        lines = []
        for view, pair in sorted(by_scene[sid].items()):
            a, b = pair["A"], pair["B"]
            lines.append(f'<p class="{a["label"]}"><b>{a["label"]}</b> {escape(a["instruction"])}<br><small>{escape(b["instruction"])}'
                         f'{"" if a["position_track_main"] else " · B 제외"}</small></p>')
        use = s["uses"][0]
        objects = " · ".join(escape(s[x]["object"]) for x in ("left", "middle", "right"))
        cards.append(f'<article data-split="{s["split"]}" data-kind="{"+".join(s["kinds"])}" data-cat="{use["ref"][3:5]}">'
                     f'<img loading="lazy" alt="" src="data:image/webp;base64,{still(sid, True)}">'
                     f'<div><h3>{"+".join(s["kinds"])} · {s["split"]} · {escape(use["ref"])} · {use["layout"]}</h3><p class="o">{objects}</p>{"".join(lines)}</div></article>')
    page = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>세 물체 선택적 거절 데이터셋 · 전체 장면</title><style>
body{margin:0;background:#f3f5f6;color:#192b35;font:13px/1.45 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif}main{max-width:1800px;margin:auto;padding:14px}
h1{font-size:20px;margin:0 0 8px}nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}select{font:inherit;padding:5px 8px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:8px}article{background:#fff;border:1px solid #dae2e5;border-radius:8px;display:grid;grid-template-columns:140px 1fr;gap:8px;padding:6px;content-visibility:auto;contain-intrinsic-size:150px}
img{width:140px;height:140px;border-radius:4px;background:#18242b}h3{font-size:11px;margin:0;color:#536876;font-weight:600;overflow-wrap:anywhere}p{margin:3px 0}.o{font:11px ui-monospace,monospace;color:#637887}
.HOLD b{color:#9c4628}.ACT b{color:#0c6250}small{color:#536876}[hidden]{display:none}</style></head><body><main>
<h1>전체 장면의 첫 관측 (정면 카메라)</h1>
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
    ap.add_argument("stage", choices=["select", "pages"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    select() if args.stage == "select" else pages(args)


if __name__ == "__main__":
    main()
