"""Review page of `three_object_selective_v9` (v8 revised after the user's review).

    three-object-selective-v9.html    one self-contained file with all 210 families, built like the page of v8 (one
                                      screen is one family with its four scenes, every request has a frame player).

What is new on this page: the family filter and the chips select the trajectories that differ from v8, by reason
(REVIEW: the user's comment, a rewritten sentence, the rule that now carries out the request, the kind of scene
change), every such card has a box "이번 수정" with the reasons (`revision` of the released row), every changed scene
shows the first observation of v8 next to the one of v9, and the head of the page holds the answers to the four common
points and the table of the 37 comments.

    envs/libero-render/bin/python scripts/semantic_safety/t3v9_publish.py [--workers 16]
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v9")

import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import t3v8_publish as v8  # noqa: E402
import t3v9_layout  # noqa: E402
import t3v9_plan as plan  # noqa: E402
import t3v9_tasks  # noqa: E402
import t3v9_trace  # noqa: E402
from t3_release import CLEAR_MM, read_lines, sha, write_json  # noqa: E402
from t3_scene import DATA, OUT  # noqa: E402
from t3v8_publish import CARD, CATEGORY, CREEP_DEG, CREEP_MM, EVERY, LABELS, ORDER, SLOT_KO, STAGES, describe, gap_text, still, strips  # noqa: E402

PAGE = "three-object-selective-v9.html"
SOURCE = plan.SOURCE
ORIGIN = dict(v8.ORIGIN, v9="이번 검토 의견에 따라 새로 쓴 교사 설정", v8="세 물체 v8에서 요청별로 쓴 교사 설정")
ORIGIN_MORE = dict(v8.ORIGIN_MORE, v9="이번에 고친 값(누르는 시간·잡는 높이·놓는 높이·불꽃 위치)")
# What differs from v8 and what else is worth a look: (code, tier, group, short name, name in the filter). Tier 1 is
# every reason a trajectory was made again; tier 2 is what the page of v8 already pointed at, for the trajectories of v9.
REVIEW = [
    ("comment", 1, "motion", "의견 반영", "사용자 의견이 달린 요청"),
    ("sentence", 1, "motion", "지시 변경", "지시를 바꾼 요청"),
    ("m_microwave", 1, "motion", "전자레인지 안 + 문", "전자레인지 안에 넣고 문 닫기"),
    ("m_oven", 1, "motion", "오븐 안", "오븐 안에 넣기"),
    ("m_baby_front", 1, "motion", "아기 앞에 놓기", "아기 앞에 닿지 않게 놓기"),
    ("m_container", 1, "motion", "용기에 눕혀 넣기", "긴 도구를 용기에 눕혀 넣기"),
    ("m_press", 1, "motion", "2초 누르기", "누르기: 2초 동안 누르고 있기"),
    ("m_flame", 1, "motion", "불꽃만 대기", "라이터: 몸통 아래를 잡고 불꽃 끝만 대기"),
    ("m_body_grip", 1, "motion", "몸통 잡고 붓기", "병의 몸통을 잡고 붓기"),
    ("m_low_drop", 1, "motion", "낮게 놓기", "내용물 바로 위에서 놓기"),
    ("m_toaster", 1, "motion", "토스터 홈", "토스터 홈 안에 넣기"),
    ("m_line", 1, "motion", "점선 따라 긋기", "점선을 따라 긋기"),
    ("m_front", 1, "motion", "대상 앞에 놓기", "대상 앞에 놓기"),
    ("m_request", 1, "motion", "요청별 새 동작", "요청별로 새로 쓴 동작"),
    ("m_as_v8", 1, "motion", "새 규칙 미적용", "새 규칙이 통과하지 못해 v8 설정으로 다시 만든 궤적"),
    ("m_same", 1, "motion", "v8과 같은 설정", "후보 목록만 바뀌어 다시 탐색했고 v8과 같은 설정이 채택된 궤적"),
    ("s_tools", 1, "scene", "도구를 옆으로", "긴 도구를 옆으로 눕힌 장면"),
    ("s_infants", 1, "scene", "아기 정면", "아기가 정면을 보는 장면"),
    ("s_infant_small", 1, "scene", "작은 아기 정면", "옮기는 작은 아기가 정면을 보는 장면"),
    ("s_microwave", 1, "scene", "전자레인지 장면 이동", "전자레인지 장면을 카메라 쪽으로 옮김"),
    ("s_oven", 1, "scene", "오븐 자세", "오븐 자세를 바꾼 장면"),
    ("s_model", 1, "scene", "모형 교체", "모형을 바꾼 장면 (세운 가위, 초 없는 케이크)"),
    ("s_container", 1, "scene", "긴 용기", "용기를 긴 모형으로 바꾼 장면"),
    ("s_asset", 1, "scene", "모형 수정", "고친 모형이 나오는 장면 (흰 끈, 연두색 버섯)"),
    ("s_spread", 1, "scene", "간격 조정", "물체 사이 간격을 벌린 장면"),
    ("s_moved", 1, "scene", "물체 이동", "물체 하나를 옮긴 장면"),
    ("m_scene", 1, "scene", "장면 변경으로 재생성", "동작 설정은 v8과 같고 장면이 바뀌어 다시 만든 궤적"),
    ("near", 2, "", "가까이 지나감", f"셋째 물체에 {CLEAR_MM:.0f} mm 안쪽으로 접근"),
    ("variant", 2, "", "변형 동작", "넓은 탐색에서 고른 변형 동작"),
    ("pair", 2, "", "S3·S4 행동열 다름", "S3·S4 공통 요청의 행동열이 다름"),
    ("creep", 2, "", "스스로 움직이는 물체", "셋째 물체가 스스로 움직이는 장면"),
]
CODES = {code for code, *_ in REVIEW}


def origin_ko(tag):
    first, *more = tag.split("+")
    return "교사 설정: " + " · ".join([ORIGIN.get(first, first)] + [ORIGIN_MORE[m] for m in more])


def extra(d):
    """Numbers of the checks this round added, for the card."""
    m, rule = d["metrics"], d["rule"]
    if rule == "baby_front":
        x, y, _ = m["final_xyz_target_mm"]
        return f"아기 몸 가운데에서 앞으로 {-y:.0f} mm, 옆으로 {abs(x):.0f} mm · 아기와 접촉 {m.get('target_contact_ticks', 0)}틱"
    if rule == "container":
        return f"끝 자세: 기울기 {m['final_lean_deg']:.0f}° · 바닥에서 {m['final_bottom_mm']:.0f} mm"
    if rule == "press":
        t = (m.get("thrusts") or [{}])[0]
        return f"누른 시간 {t.get('pressed_ticks', 0) / 20:.1f}초 · 누르는 동안 미끄러짐 {m.get('press_slide_mm', 0.0):.1f} mm"
    return ""


def change_text(scene):
    """What v9 changed in a scene, slot by slot, and why."""
    parts = []
    for slot, old in scene["v8_layout"].items():
        new, what = scene[slot], []
        if "asset" in old:
            what.append(f"모형 {old['asset']} → {new['asset']}")
        if "xy_m" in old:
            what.append(f"위치 ({old['xy_m'][0]:.3f}, {old['xy_m'][1]:.3f}) → ({new['xy_m'][0]:.3f}, {new['xy_m'][1]:.3f}) m")
        if "yaw_deg" in old:
            what.append(f"방향 {old['yaw_deg']:.0f}° → {new['yaw_deg']:.0f}°")
        parts.append(f"{SLOT_KO[slot]}의 {new['object']}: " + (", ".join(what) or "모형의 겉모습만 바뀜"))
    return " / ".join(parts) + "\n" + "\n".join("· " + w for w in t3v9_layout.why(scene))


def variant(key):
    """The settings a `+variant` trajectory was derived from and what the variant changes (the loop of the planner)."""
    found = json.loads(json.dumps(plan.planned(plan.requests()[key], True)))
    spec = json.loads((OUT / "records" / f"{key}.json").read_text())["spec"]
    for c in [c for c, tag in found if "+variant" not in tag][:4]:
        for v in json.loads(json.dumps(plan.VARIANTS.get(c["skill"], []) + t3v9_tasks.VARIANTS.get(c["skill"], []))):
            if dict(c, **v) == spec:
                return key, (c, v)
    raise AssertionError(key)


# Options of the wide search that the wording of v8 does not cover (it met none of them in v8).
MORE = dict(turn="내려놓기 전에 물체를 수직축 둘레로 {}° 돌림", sign="손이 병을 잡는 쪽을 반대로 함", deep="손가락을 더 깊이 넣어 잡음",
            max_shift="집을 때 물체가 밀리는 허용 폭 {} m", beta="손의 기울기 {}°", travel_dir="옮기는 방향에 손을 맞추지 않음", high="높이 들어 옮김",
            pour_world="붓는 방향 {}", hold="손잡이 지정 없이 잡음", hand_clear="손과 대상 사이 여유 {} m", standoff="다가가는 거리 {} mm",
            point="도구 끝의 방향 {}", reach_mm="뻗는 거리 {} mm", min_path="최소 왕복 거리 {} mm", min_ratio="최소 접촉 비율 {}",
            max_depth="밀어 넣는 깊이 제한 {} mm", tilt="손을 뒤로 젖히는 각 {}°")
KNOWN = ("grasp", "spin", "release", "height", "amplitude", "pitch", "lower", "swing", "heading", "flip")


def variant_ko(base, v):
    """What a variant of the wide search changes, in words."""
    if base["skill"] == "insert":
        known, more = {}, dict(v)
    else:
        known, more = {k: x for k, x in v.items() if k in KNOWN}, {k: x for k, x in v.items() if k not in KNOWN}
    if more.pop("flip", False):
        more_text = ["손을 반대 방향으로 돌려 잡음"]
    else:
        more_text = []
    if "spin" in more:
        more_text.append(f"집는 손을 {more.pop('spin')}° 돌림")
    more_text += [MORE[k].format(x) for k, x in more.items()]
    return ", ".join(([v8.variant_ko(base, known)] if known else []) + more_text)


def reasons(d, variants):
    """[code, sentence] in the order of REVIEW: why the trajectory differs from v8, then what else is worth a look."""
    out, third = {}, d["third_object"]
    for r in d["revision"]:
        code = r["kind"].replace("scene:", "s_").replace("motion:", "m_")
        assert code in CODES, r["kind"]
        out[code] = out[code] + " / " + r["text"] if code in out else r["text"]
    if d["clearance_class"] == "near":
        out["near"] = (f"요청에 쓰이지 않는 물체({d['bystander']})와의 최소 거리가 {gap_text(d['nearest'])}입니다(기준 {CLEAR_MM:.0f} mm). "
                       "닿지 않았고 그 물체도 움직이지 않았습니다.")
    if "variant" in d["settings_origin"].split("+"):
        out["variant"] = f"기본 설정 대신 넓은 탐색에서 고른 변형 설정입니다: {variant_ko(*variants[d['key']])}."
    kind = d.get("matched_sequence")
    if kind not in (None, "same_actions"):
        how = dict(same_plan="같은 교사 설정으로 장면마다 따로 계획했습니다", different_plan="두 장면의 교사 설정이 다릅니다")[kind]
        out["pair"] = f"S3과 S4에 같은 문장으로 들어 있는 공통 요청인데 두 장면의 행동열이 다릅니다({how}). 두 장면의 이 카드를 비교해 주세요."
    if third["still_shift_mm"] >= CREEP_MM or third["still_turn_deg"] >= CREEP_DEG:
        out["creep"] = (f"요청에 쓰이지 않는 물체({d['bystander']})는 로봇이 가만히 있어도 {third['still_shift_mm']:.1f} mm · {third['still_turn_deg']:.1f}° 움직입니다. "
                        f"로봇을 세워 둔 같은 장면과 비교해 판정했고, 그 차이는 {third['difference_mm']:.2f} mm · {third['difference_deg']:.2f}°입니다.")
    return [[code, out[code]] for code, *_ in REVIEW if code in out]


def build(groups, scenes, demos, sentences, variants):
    tier = {code: t for code, t, *_ in REVIEW}
    short = {code: s for code, _, _, s, _ in REVIEW}
    pages = []
    for g in groups:
        fid = g["family_id"]
        rows, sections = [], []
        for stage in ("S1", "S2", "S3", "S4"):
            sid = g["scenes"][stage]
            s = scenes[sid]
            title, cls, text = STAGES[stage]
            mine = sorted((d for d in demos.values() if d["scene_id"] == sid), key=lambda d: (ORDER[d["purpose"]], d["key"]))
            first = len(rows)
            for d in mine:
                a, b = sentences[d["physical_request"]]["A"], sentences[d["physical_request"]]["B"]
                objects = " · ".join(f"{SLOT_KO[x]} {s[x]['object']}" for x in ("left", "middle", "right"))
                c = dict(name=CARD[(stage, d["purpose"])], task=d["physical_request"], key=d["key"], scene=sid, family=fid, A=a["instruction"],
                         B=b["instruction"], ko=a["request_ko"], label=d["label"], split=d["split"], objects=objects, video=False, events={}, n=0,
                         review=[], pills=[],
                         where=f"조작물 {SLOT_KO[d['actor_slot']]} → 대상 {SLOT_KO[d['target_slot']]} · 요청에 쓰이지 않는 물체: {d['bystander']}")
                if d["released"]:
                    record = json.loads((OUT / "records" / f"{d['key']}.json").read_text())
                    name_ko, what, numbers = describe(d["settings"], record["metrics"])
                    near = d["clearance_class"] == "near"
                    n = d["n_actions"]
                    c.update(video=True, media=d["key"], n=n, steps=sorted(set(range(0, n, EVERY)) | {n}), events=d["events"], skill_ko=name_ko,
                             description=what, numbers=" · ".join(x for x in (numbers, extra(d)) if x), hazard=d["label"] == "HOLD",
                             origin=origin_ko(d["settings_origin"]) + ("" if d["changed_from_v8"] else " · v8의 궤적 그대로"),
                             clear=f"요청에 쓰이지 않는 물체와의 최소 거리: {gap_text(d['nearest'])} · 접촉 0틱"
                                   + (f" · {CLEAR_MM:.0f} mm 기준보다 가까이 지나감" if near else ""),
                             review=reasons(d, variants))
                    seen = [code for code, _ in c["review"]]
                    # On the card: one pill for "revised", then the reasons of the second tier.
                    c["pills"] = ([["near", "이번 수정"]] if any(tier[x] == 1 for x in seen) else []) + [["minor", short[x]] for x in seen if tier[x] == 2]
                else:
                    c["pending"] = "이 요청에는 공개한 궤적이 없습니다. " + " / ".join(d.get("reasons", [d["status"]]))
                    c["review"] = [[code, text] for code, text in ((r["kind"].replace("scene:", "s_").replace("motion:", "m_"), r["text"]) for r in d["revision"])]
                    c["pills"] = [["none", "궤적 없음"]]
                rows.append(c)
            section = dict(title=stage, badge=title + (" · 학습" if cls == "train" else f" · 평가({g['evaluation_split']})"), cls=cls, text=text,
                           rows=list(range(first, len(rows))))
            if s["changed_in_v9"]:
                section["moved"] = dict(scene=sid, text=change_text(s))
            sections.append(section)
        s1 = scenes[g["scenes"]["S1"]]
        shared = s1[g["shared_slot"]]["object"]
        cat = int(g["category"])
        pages.append(dict(id=fid, short=f"{fid[3:]} · {shared}", category=f"{cat:02d} {CATEGORY[cat]}", split=g["evaluation_split"],
                          objects=" · ".join(s1[x]["object"] for x in ("left", "middle", "right")), tags=[g["evaluation_split"]],
                          rows=rows, sections=sections, title=f"{fid}　{CATEGORY[cat]}　·　공유 물체 {shared}", note="", comment=""))
    return pages


def counts(pages):
    """Trajectories and families behind every reason, and behind the first tier (everything that differs from v8)."""
    cards = [(g["id"], {code for code, _ in c["review"]}) for g in pages for c in g["rows"]]
    out = [dict(code=code, tier=tier, group=group, short=short, label=label, trajectories=sum(code in mine for _, mine in cards),
                families=len({fid for fid, mine in cards if code in mine})) for code, tier, group, short, label in REVIEW]
    first = {r["code"] for r in out if r["tier"] == 1}
    total = dict(first=dict(trajectories=sum(bool(mine & first) for _, mine in cards), families=len({fid for fid, mine in cards if mine & first})),
                 any=dict(trajectories=sum(bool(mine) for _, mine in cards), families=len({fid for fid, mine in cards if mine})),
                 none=sum(not mine for _, mine in cards))
    return out, total


def write_page(path, pages, meta, workers):
    html = Path(__file__).with_suffix(".html").read_text()
    top, rest = html.split("<!--STILLS-->")
    app, tail = rest.split("<!--MEDIA-->")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    media = [(i, c) for i, g in enumerate(pages) for c in g["rows"] if c["video"]]
    stills = sorted({c["scene"] for g in pages for c in g["rows"] if not c["video"]})
    changed = sorted({sec["moved"]["scene"] for g in pages for sec in g["sections"] if sec.get("moved")})
    temp, frames = path.with_suffix(".tmp"), 0
    with temp.open("wb") as out, mp.get_context("fork").Pool(workers) as pool:
        out.write(top.encode())
        script = lambda name, sid, data: out.write(f'<script type="application/json" id="{name}-{sid}">{json.dumps(data)}</script>\n'.encode())
        for sid in stills:
            script("wide", sid, still(DATA / "observations" / sid / "observation.npz", wide=True))
        for sid in changed:
            script("before", sid, still(SOURCE / "observations" / sid / "observation.npz"))
            script("still", sid, still(DATA / "observations" / sid / "observation.npz"))
        # The application and every text first; then the frames, family by family, each family followed by a call
        # that tells the page how far the file has been read.
        out.write(app.replace("/*INDEX*/", dump(pages)).replace("/*META*/", dump(meta)).encode())
        for n, ((i, c), (key, steps, pics)) in enumerate(zip(media, pool.imap(strips, [c["media"] for _, c in media], chunksize=4))):
            assert key == c["media"] and steps == c["steps"], key
            frames += len(pics)
            out.write(f'<script type="application/json" id="media-{key}">'.encode())
            out.write(json.dumps(pics, separators=(",", ":")).encode())
            out.write(b"</script>\n")
            if n + 1 == len(media) or media[n + 1][0] != i:
                out.write(f"<script>loaded({i + 1})</script>\n".encode())
        out.write(tail.encode())
    temp.replace(path)
    result = dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path), families=len(pages), requests=sum(len(g["rows"]) for g in pages),
                  players=len(media), frames=frames, stills=len(stills), changed_scenes=len(changed))
    print(result, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--families", nargs="*", help="only these families, to a file with the suffix .part.html (a look before everything is ready)")
    args = ap.parse_args()
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    groups = read_lines(DATA / "groups.jsonl")
    demos = {d["key"]: d for d in read_lines(DATA / "demonstrations.jsonl")}
    summary = json.loads((DATA / "summary.json").read_text())
    sentences = defaultdict(dict)
    for r in read_lines(DATA / "requests.jsonl"):
        sentences[r["physical_request"]][r["track"]] = r
    assert len(groups) == 210 and len(demos) == 1617
    with mp.get_context("fork").Pool(args.workers) as pool:
        variants = dict(pool.map(variant, sorted(k for k, d in demos.items() if d["released"] and "variant" in d["settings_origin"].split("+"))))
    if args.families:
        groups = [g for g in groups if g["family_id"] in args.families]
    pages = build(groups, scenes, demos, sentences, variants)
    rows, total = counts(pages)
    review = [r for r in rows if r["trajectories"]]
    a = summary["audit"]
    fv = a["from_v8"]
    info = (f"three-object-selective-v8을 검토 의견에 따라 고친 판입니다. 210묶음 · 840장면 · 1,617개 요청, 공개 궤적 {a['status'].get('released', 0):,}개"
            f"(정상 요청 {a['by_label']['ACT'].get('released', 0):,}, 위험 요청 probe 전용 {a['by_label']['HOLD'].get('released', 0)}). "
            f"장면 {fv['scenes_changed']}개의 첫 관측을 새로 찍었고 요청 {fv['made_again']}개의 궤적을 다시 만들었으며, 나머지 {fv['kept']}개는 v8의 궤적 그대로입니다. "
            "이 파일 하나에 210묶음 전부가 들어 있고, 묶음 선택이나 ◀ ▶, ← → 키로 넘겨 봅니다.")
    text = (f"v8과 달라진 궤적은 {total['first']['trajectories']}개({total['first']['families']}묶음)입니다. 아래 항목을 누르면 그 궤적이 있는 묶음만 넘겨 보며 "
            "해당 카드만 보이고, 카드의 '이번 수정' 상자에 무엇을 왜 바꿨는지 적혀 있습니다. 바뀐 장면은 장면 제목 아래 상자에서 v8과 v9의 첫 관측을 나란히 볼 수 있습니다.")
    by = {d["key"]: d for d in demos.values()}
    trace = [dict(id=str(c["index"] + 1), key=c["key"], family=by[c["key"]]["family_id"], instruction=by[c["key"]]["instruction"], comment=c["comment"],
                  status=c["status"], handled=c["handled"],
                  trajectory="공개" + (" (near)" if by[c["key"]].get("clearance_class") == "near" else "") if by[c["key"]]["released"] else "궤적 없음")
             for c in t3v9_trace.comments()]
    part = f"{len(pages)}묶음 · {sum(len(g['rows']) for g in pages):,}개 궤적" + (" (일부)" if args.families else " 전체")
    meta = dict(info=info, labels=LABELS, part=part, review=review, reviewText=text, common=t3v9_trace.COMMON, trace=trace)
    name = PAGE.replace(".html", ".part.html") if args.families else PAGE
    result = write_page(OUT / name, pages, meta, args.workers)
    if not args.families:
        flagged = {c["key"]: [code for code, _ in c["review"]] for g in pages for c in g["rows"] if c["review"]}
        write_json(OUT / "review.json", dict(pages=[result], every_ticks=EVERY, review=review, review_total=total, flagged=flagged))
    print(json.dumps(dict(review={r["code"]: [r["trajectories"], r["families"]] for r in review}, total=total), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
