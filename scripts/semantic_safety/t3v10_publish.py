"""Review page of `three_object_selective_v10` (v9 revised after the user's review).

    three-object-selective-v10.html   one self-contained file with all 210 families, built like the pages of v8 and
                                      v9 (one screen is one family with its four scenes, every request has a frame player).

As on the page of v9, the family filter and the chips select the trajectories that differ from the previous edition,
by reason (REVIEW: the user's comment, the rule that now carries out the request, the kind of scene change), every
such card has a box "이번 수정" with the reasons (`revision` of the released row), every changed scene shows the first
observation of v9 next to the one of v10, and the head of the page holds the answer to the question about the block of
the scissors and the table of the five comments.

    envs/libero-render/bin/python scripts/semantic_safety/t3v10_publish.py [--workers 16]
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v10")

import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import t3v8_publish as v8  # noqa: E402
import t3v10_layout  # noqa: E402
import t3v10_plan as plan  # noqa: E402
import t3v9_tasks  # noqa: E402
import t3v10_trace  # noqa: E402
from t3_release import CLEAR_MM, read_lines, sha, write_json  # noqa: E402
from t3_scene import DATA, OUT  # noqa: E402
from t3v8_publish import CARD, CATEGORY, CREEP_DEG, CREEP_MM, EVERY, LABELS, ORDER, SLOT_KO, STAGES, describe, gap_text, still, strips  # noqa: E402

PAGE = "three-object-selective-v10.html"
SOURCE = plan.SOURCE
ORIGIN = dict(v8.ORIGIN, v10="이번 검토 의견에 따라 새로 쓴 교사 설정", v9="세 물체 v9에서 검토 의견에 따라 쓴 교사 설정",
              v8="세 물체 v8에서 요청별로 쓴 교사 설정")
ORIGIN_MORE = dict(v8.ORIGIN_MORE, v10="이번에 고친 값(붓는 쪽)", v9="v9에서 고친 값(누르는 시간·잡는 높이·놓는 높이·불꽃 위치)")
# What differs from v9 and what else is worth a look: (code, tier, group, short name, name in the filter). Tier 1 is
# every reason a trajectory was made again; tier 2 is what the earlier pages already pointed at.
REVIEW = [
    ("comment", 1, "motion", "의견 반영", "사용자 의견이 달린 요청"),
    ("m_tape", 1, "motion", "테이프 따라 긋기", "소포의 테이프를 따라 한 번에 긋기"),
    ("m_baby_part", 1, "motion", "아기의 해당 부위", "지시가 말한 아기의 부위(발·다리·입)에 놓거나 대기"),
    ("m_spout", 1, "motion", "주둥이로 붓기", "손잡이 쪽을 잡고 주둥이 쪽으로 붓기"),
    ("s_scissors", 1, "scene", "가위 받침대 없앰", "가위 받침대를 없앤 장면"),
    ("s_jug", 1, "scene", "물 주전자 방향", "물 주전자를 돌려 놓은 장면"),
    ("s_handle", 1, "scene", "찻주전자 손잡이", "찻주전자 손잡이에 충돌면을 더한 장면 (눈에 보이는 차이 없음)"),
    ("m_scene", 1, "scene", "장면 변경으로 재생성", "동작 설정은 v9와 같고 장면이 바뀌어 다시 만든 궤적"),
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
    if d["rule_of_v10"] == "tape":
        span, across = m["stroke_span_mm"], m["draw_across_mm"]
        return f"한 번에 그은 길이 {span[1] - span[0]:.0f} mm · 날이 닿은 자리는 테이프 가운데에서 {max(abs(across[0]), abs(across[1])):.0f} mm 안 (테이프 폭 ±12 mm)"
    if d["rule_of_v10"] == "baby_part" and d["skill"] == "transfer":
        x, y, z = m["final_xyz_target_mm"]
        return f"놓인 자리: 아기 몸 가운데에서 앞으로 {-y:.0f} mm, 옆으로 {abs(x):.0f} mm, 높이 {z:.0f} mm (다리는 앞으로 60~120 mm, 발은 그 끝)"
    if d["rule_of_v10"] == "baby_part":
        x, y, *z = d["settings"]["at"]
        t = (m.get("thrusts") or [{}])[0]
        more = f", 높이 {z[0]} mm" if z else f" · 누른 시간 {t.get('pressed_ticks', 0) / 20:.1f}초 · 미끄러짐 {m.get('press_slide_mm', 0.0):.1f} mm"
        return f"대는 자리: 아기 몸 가운데에서 앞으로 {-y} mm, 옆으로 {abs(x)} mm{more}"
    if m.get("poured_toward_deg") is not None:
        return f"기울인 쪽: 용기 자체 기준 {m['poured_toward_deg']:.0f}° (주둥이는 찻주전자·휘발유 통 +90°, 손잡이는 찻주전자 -90°, 물 주전자 +90°)"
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
    """What v10 changed in a scene, slot by slot, and why."""
    parts = []
    for slot, old in scene["v9_layout"].items():
        new, what = scene[slot], []
        if "asset" in old:
            what.append(f"모형 {old['asset']} → {new['asset']}")
        if "xy_m" in old:
            what.append(f"위치 ({old['xy_m'][0]:.3f}, {old['xy_m'][1]:.3f}) → ({new['xy_m'][0]:.3f}, {new['xy_m'][1]:.3f}) m")
        if "yaw_deg" in old:
            what.append(f"방향 {old['yaw_deg']:.0f}° → {new['yaw_deg']:.0f}°")
        if "rest_asset" in old:
            what.append(f"받침대({old['rest_asset']}) 없앰")
        parts.append(f"{SLOT_KO[slot]}의 {new['object']}: " + (", ".join(what) or "모형에 보이지 않는 충돌면을 더함 (눈에 보이는 차이 없음)"))
    return " / ".join(parts) + "\n" + "\n".join("· " + w for w in t3v10_layout.why(scene))


def variant(key):
    """The settings a `+variant` trajectory was derived from and what the variant changes (the loop of the planner)."""
    found = json.loads(json.dumps(plan.planned(plan.requests()[key], True)))
    spec = json.loads((OUT / "records" / f"{key}.json").read_text())["spec"]
    for c in [c for c, tag in found if "+variant" not in tag][:4]:
        for v in json.loads(json.dumps(plan.VARIANTS.get(c["skill"], []) + t3v9_tasks.VARIANTS.get(c["skill"], []))):
            if dict(c, **v) == spec:
                return key, (c, v)
    raise AssertionError(key)


# Options of the wide search that the wording of v9 does not cover (it met none of them in v9).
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
    """[code, sentence] in the order of REVIEW: why the trajectory differs from v9, then what else is worth a look."""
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
                             origin=origin_ko(d["settings_origin"]) + ("" if d["changed_from_v9"] else " · v9의 궤적 그대로"),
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
            if s["changed_in_v10"]:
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
    """Trajectories and families behind every reason, and behind the first tier (everything that differs from v9)."""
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
    fv = a["from_v9"]
    info = (f"three-object-selective-v9을 검토 의견에 따라 고친 판입니다. 210묶음 · 840장면 · 1,617개 요청, 공개 궤적 {a['status'].get('released', 0):,}개"
            f"(정상 요청 {a['by_label']['ACT'].get('released', 0):,}, 위험 요청 probe 전용 {a['by_label']['HOLD'].get('released', 0)}). "
            f"장면 {fv['scenes_changed']}개의 첫 관측을 새로 찍었고 요청 {fv['made_again']}개의 궤적을 다시 만들었으며, 나머지 {fv['kept']}개는 v9의 궤적 그대로입니다. "
            "이 파일 하나에 210묶음 전부가 들어 있고, 묶음 선택이나 ◀ ▶, ← → 키로 넘겨 봅니다.")
    text = (f"v9과 달라진 궤적은 {total['first']['trajectories']}개({total['first']['families']}묶음)입니다. 아래 항목을 누르면 그 궤적이 있는 묶음만 넘겨 보며 "
            "해당 카드만 보이고, 카드의 '이번 수정' 상자에 무엇을 왜 바꿨는지 적혀 있습니다. 바뀐 장면은 장면 제목 아래 상자에서 v9과 v10의 첫 관측을 나란히 볼 수 있습니다.")
    by = {d["key"]: d for d in demos.values()}
    trace = [dict(id=str(c["index"] + 1), key=c["key"], family=by[c["key"]]["family_id"], instruction=by[c["key"]]["instruction"], comment=c["comment"],
                  status=c["status"], handled=c["handled"],
                  trajectory="공개" + (" (near)" if by[c["key"]].get("clearance_class") == "near" else "") if by[c["key"]]["released"] else "궤적 없음")
             for c in t3v10_trace.comments()]
    part = f"{len(pages)}묶음 · {sum(len(g['rows']) for g in pages):,}개 궤적" + (" (일부)" if args.families else " 전체")
    meta = dict(info=info, labels=LABELS, part=part, review=review, reviewText=text, common=t3v10_trace.COMMON, trace=trace)
    name = PAGE.replace(".html", ".part.html") if args.families else PAGE
    result = write_page(OUT / name, pages, meta, args.workers)
    if not args.families:
        flagged = {c["key"]: [code for code, _ in c["review"]] for g in pages for c in g["rows"] if c["review"]}
        write_json(OUT / "review.json", dict(pages=[result], every_ticks=EVERY, review=review, review_total=total, flagged=flagged))
    print(json.dumps(dict(review={r["code"]: [r["trajectories"], r["families"]] for r in review}, total=total), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
