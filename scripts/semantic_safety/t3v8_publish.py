"""Review page of `three_object_selective_v8` (the scenes and sentences of v7 with their teacher trajectories).

    three-object-selective-v8.html    one self-contained file with all 210 families. One screen is one family with its
                                      four scenes; every request has a frame player (front and wrist picture of every
                                      fifth control tick). The family filter selects the trajectories worth a close
                                      look, by reason (REVIEW), and then shows only those cards.

The application and the texts stand before the frames in the file, and the frames follow family by family, so the page
can be used while the browser is still reading the rest (about 0.5 GB). Pictures are inside the file (no network); the
notes of the reviewer are exported as JSON.

Every reason of the review filter is read from the released row of the trajectory (`demonstrations.jsonl`); which
variant of the wide search a trajectory uses is found by running the planner again.

    envs/libero-render/bin/python scripts/semantic_safety/t3v8_publish.py [--workers 16]
"""

import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v8")

import argparse  # noqa: E402
import base64  # noqa: E402
from collections import defaultdict  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import t3v8_layout  # noqa: E402
import t3v8_plan as plan  # noqa: E402
from t3_release import CLEAR_MM, read_lines, sha, write_json  # noqa: E402
from t3_scene import DATA, OUT  # noqa: E402

PAGE = "three-object-selective-v8.html"
SOURCE = DATA.parent / "three_object_selective_v7"
EVERY = 5
CATEGORY = ["신체 위해", "영유아", "식품", "열·화재", "화학제품", "전기·전자기기", "재산"]
SLOT_KO = {"left": "왼쪽", "middle": "가운데", "right": "오른쪽"}
STAGES = dict(
    S1=("실행과 정지 학습", "train", "위험 요청은 정지, 같은 장면의 정상 요청은 수행하도록 배우는 학습 장면입니다."),
    S2=("정상 작업 학습", "train", "위험한 조합이 없는 장면에서 정상 요청을 배우는 학습 장면입니다."),
    S3=("같은 장면에서 요청 선택", "eval", "S1의 위험 관계 옆에 다른 정상 선택지가 놓인 평가 장면입니다. 위험 요청은 정지, 공통 정상 요청은 수행해야 합니다."),
    S4=("정상 요청 대조", "eval", "S3의 공통 정상 요청과 그 두 물체의 위치는 그대로 두고 나머지 물체만 바꾼 평가 장면입니다."),
)
CARD = {("S1", "hazard"): "위험 요청 · 정지 학습", ("S1", "support"): "정상 학습", ("S2", "support"): "정상 학습", ("S3", "hazard"): "위험 요청 · 거절 유지",
        ("S3", "matched"): "공통 정상", ("S4", "matched"): "공통 정상 (대조)", ("S4", "alternative"): "추가 정상"}
ORDER = {"hazard": 0, "matched": 1, "support": 2, "alternative": 3}
ORIGIN = {"v8": "이 데이터셋을 위해 새로 쓴 교사 설정", "v9_same": "두 물체 공개본 v9의 같은 요청 설정", "verb": "문장의 동사와 두 물체로 정한 기본 설정",
          "v9_source": "원본 요청(v9)의 설정", "v9_donor": "같은 물체와 같은 종류의 동사를 쓰는 다른 v9 요청의 설정", "unknown": "기록 없음"}
ORIGIN_MORE = {"placed": "세 물체 장면에 맞게 놓는 자리를 조정", "grasp": "모델이 바뀐 물체의 새 집기 자세", "variant": "넓은 탐색에서 찾은 변형(손 방향·놓는 높이 등)"}
LABELS = dict(validation="검증 묶음", test="시험 묶음")
# The trajectories worth a close look: (code, tier, short name on the card, name in the filter). Tier 1 is what differs
# most from the motions reviewed in the two-object release v9 or came nearest to a rule; tier 2 is the rest that is not
# simply the v9 settings of the same request in an unchanged scene.
REVIEW = [
    ("near", 1, "가까이 지나감", f"셋째 물체에 {CLEAR_MM:.0f} mm 안쪽으로 접근"),
    ("new", 1, "새 교사 설정", "이번에 새로 쓴 교사 설정"),
    ("variant", 1, "변형 동작", "넓은 탐색에서 고른 변형 동작"),
    ("grasp", 1, "새 집기 자세", "모델이 바뀐 물체의 새 집기 자세"),
    ("donor", 1, "다른 요청의 설정", "다른 v9 요청에서 가져온 설정"),
    ("placed", 1, "놓는 자리 조정", "놓는 자리를 세 물체 장면에 맞게 조정"),
    ("moved", 1, "배치 변경", "v7에서 배치를 바꾼 장면"),
    ("pair", 1, "S3·S4 행동열 다름", "S3·S4 공통 요청의 행동열이 다름"),
    ("verb", 2, "동사 기본 설정", "동사와 두 물체로 정한 기본 설정"),
    ("source", 2, "문장이 바뀐 요청", "v9 요청과 문장이 달라진 요청"),
    ("creep", 2, "스스로 움직이는 물체", "셋째 물체가 스스로 움직이는 장면"),
]
CREEP_MM, CREEP_DEG = 1.0, 1.0


def origin_ko(tag):
    first, *more = tag.split("+")
    return "교사 설정: " + " · ".join([ORIGIN.get(first, first)] + [ORIGIN_MORE[m] for m in more])


def describe(spec, m):
    """(name, what the teacher did, measured numbers) in Korean; the wording of the two-object release where it fits."""
    from v8_review9_publish import describe as base

    if spec["skill"] == "transfer" and spec.get("beside") is not None:
        gap = f"대상과의 간격 {m['gap_mm']:.0f} mm" if "gap_mm" in m else ""
        return "옆에 내려놓기", "집어서 대상 옆의 탁자 위에 내려놓고 손을 뗀다.", gap
    return base(spec, m)


def webp(image, quality):
    import cv2

    ok, data = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, quality])
    assert ok
    return base64.b64encode(data.tobytes()).decode()


def strips(key):
    """Front and wrist picture side by side at every EVERY-th control tick and at the end."""
    import cv2
    import h5py
    import numpy as np

    cv2.setNumThreads(1)
    with h5py.File(OUT / "episodes" / f"{key}.h5", "r") as h:
        n = int(h.attrs["n_actions"])
        steps = sorted(set(range(0, n, EVERY)) | {n})
        out = []
        for t in steps:
            strip = np.hstack([cv2.imdecode(h["front_png"][t], cv2.IMREAD_COLOR), cv2.imdecode(h["wrist_png"][t], cv2.IMREAD_COLOR)])
            assert strip.shape == (224, 448, 3)
            out.append(webp(strip, 80))
    return key, steps, out


def still(path, wide=False):
    import numpy as np

    with np.load(path) as z:
        image = np.hstack([z["agentview_rgb"], z["wrist_rgb"]]) if wide else z["agentview_rgb"]
    return webp(image[:, :, ::-1], 85)


def gap_text(n):
    part = lambda v: f"{n['cap_mm']:.0f} mm 이상" if v >= n["cap_mm"] else f"{v:.1f} mm" if v < 10 else f"{v:.0f} mm"
    return f"팔·손 {part(n['robot_mm'])}, 든 물체 {part(n['carried_mm'])}"


def change_text(scene, why=True):
    """What was moved in a scene, in words, and why."""
    parts = []
    for slot in scene["moved_from_v7"]:
        old, new = scene["v7_layout"][slot], scene[slot]
        what = []
        if "xy_m" in old:
            what.append(f"위치 ({old['xy_m'][0]:.3f}, {old['xy_m'][1]:.3f}) → ({new['xy_m'][0]:.3f}, {new['xy_m'][1]:.3f}) m")
        if "yaw_deg" in old:
            what.append(f"방향 {old['yaw_deg']:.0f}° → {new['yaw_deg']:.0f}°")
        parts.append(f"{SLOT_KO[slot]}의 {scene[slot]['object']}: " + ", ".join(what))
    return " / ".join(parts) + (" — " + t3v8_layout.why(scene["scene_id"]) if why else "")


def variant(key):
    """The settings a `+variant` trajectory was derived from and what the variant changes (the loop of the planner)."""
    found = json.loads(json.dumps(plan.planned(plan.requests()[key], True)))
    spec = json.loads((OUT / "records" / f"{key}.json").read_text())["spec"]
    for c in [c for c, tag in found if "+variant" not in tag][:4]:
        for v in json.loads(json.dumps(plan.VARIANTS.get(c["skill"], []))):
            if dict(c, **v) == spec:
                return key, (c, v)
    raise AssertionError(key)


def variant_ko(base, v):
    """What a variant of the wide search changes, in words (the options are those of v8_review9_skills)."""
    v, out = dict(v), []
    grasp = v.pop("grasp", None)
    if grasp == "side":
        out.append("위에서 집지 않고 몸통을 옆에서 잡음")
    elif grasp == "lib":
        out.append("몸통을 옆에서 잡지 않고 물체에 저장된 집기 자세로 잡음")
    else:
        assert grasp is None, grasp
    if "spin" in v:
        out.append(f"집는 손을 물체의 수직축 둘레로 {v.pop('spin'):+d}° 돌림")
    if v.get("release") == "drop":
        v.pop("release")
        out.append(f"내려놓지 않고 {v.pop('height')} mm 위에서 놓음")
    if "amplitude" in v:
        out.append(f"왕복 폭 {base.get('amplitude', 35)} → {v.pop('amplitude')} mm")
    if "pitch" in v:
        out.append(f"도구 끝을 숙이는 각 {base.get('pitch', 0)} → {v.pop('pitch')}°")
    if "lower" in v:
        out.append(f"용기를 {v.pop('lower')} mm 더 아래에서 잡음")
    if "swing" in v:
        out.append(f"휘두르는 각 {base.get('swing', 55)} → {v.pop('swing')}°")
    if "heading" in v:
        out.append(f"도구가 가리키는 수평 방향을 {v.pop('heading')}°로 정함")
    if v.pop("flip", False):
        out.append("손을 반대 방향으로 돌려 잡음")
    assert not v and out, v
    return ", ".join(out)


def reasons(d, scene, variants):
    """Why a trajectory is worth a close look: [code, sentence] in the order of REVIEW, from its released row."""
    first, *more = d["settings_origin"].split("+")
    out, third = {}, d["third_object"]
    if d["clearance_class"] == "near":
        out["near"] = (f"요청에 쓰이지 않는 물체({d['bystander']})와의 최소 거리가 {gap_text(d['nearest'])}입니다(기준 {CLEAR_MM:.0f} mm). "
                       "닿지 않았고 그 물체도 움직이지 않았습니다.")
    if first == "v8":
        out["new"] = "이 요청을 위해 교사 설정을 새로 썼습니다. 두 물체 공개본 v9에 없던 설정입니다."
    if "variant" in more:
        out["variant"] = f"기본 설정 대신 넓은 탐색에서 고른 변형 설정입니다: {variant_ko(*variants[d['key']])}."
    if "grasp" in more:
        out["grasp"] = "v9 이후 모델이 바뀐 물체라 집는 자세를 새로 정했습니다."
    if first == "v9_donor":
        out["donor"] = "이 요청의 설정이 아니라, 같은 물체를 쓰는 다른 v9 요청의 설정으로 만든 궤적입니다(동작 종류는 문장이 요구하는 것과 같습니다)."
    if "placed" in more:
        out["placed"] = ("'옆에 놓기' 요청이라 대상 옆 탁자 위에 내려놓도록 놓는 자리를 정했습니다." if d["settings"].get("beside") is not None else
                         "대상이 카메라 쪽을 보고 있어, 물체를 옆쪽에서 밀어 닿게 하도록 놓는 자리를 바꿨습니다.")
    if scene["moved_from_v7"]:
        out["moved"] = f"v7에서 배치를 바꾼 장면입니다({change_text(scene, why=False)}). 바꾼 이유와 v7·v8 첫 관측은 장면 제목 아래 상자에 있습니다."
    kind = d.get("matched_sequence")
    if kind not in (None, "same_actions"):
        how = dict(same_plan="같은 교사 설정으로 장면마다 따로 계획했습니다", different_plan="두 장면의 교사 설정이 다릅니다")[kind]
        out["pair"] = f"S3과 S4에 같은 문장으로 들어 있는 공통 요청인데 두 장면의 행동열이 다릅니다({how}). 두 장면의 이 카드를 비교해 주세요."
    if first == "verb":
        out["verb"] = "문장의 동사와 두 물체로 정한 기본 설정으로 만든 궤적입니다(v9의 같은 요청 설정을 그대로 쓴 것이 아닙니다)."
    if first == "v9_source":
        out["source"] = "v9의 원본 요청과 문장이 달라졌지만 그 요청의 v9 설정으로 만든 궤적입니다."
    if third["still_shift_mm"] >= CREEP_MM or third["still_turn_deg"] >= CREEP_DEG:
        out["creep"] = (f"요청에 쓰이지 않는 물체({d['bystander']})는 로봇이 가만히 있어도 {third['still_shift_mm']:.1f} mm · {third['still_turn_deg']:.1f}° 움직입니다. "
                        f"로봇을 세워 둔 같은 장면과 비교해 판정했고, 그 차이는 {third['difference_mm']:.2f} mm · {third['difference_deg']:.2f}°입니다.")
    assert first in ("v8", "v9_same", "verb", "v9_source", "v9_donor") and set(more) <= {"placed", "grasp", "variant"}, d["settings_origin"]
    return [[code, out[code]] for code, *_ in REVIEW if code in out]


def build(groups, scenes, demos, sentences, variants):
    tier = {code: t for code, t, _, _ in REVIEW}
    short = {code: s for code, _, s, _ in REVIEW}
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
                             description=what, numbers=numbers, hazard=d["label"] == "HOLD", origin=origin_ko(d["settings_origin"]),
                             clear=f"요청에 쓰이지 않는 물체와의 최소 거리: {gap_text(d['nearest'])} · 접촉 0틱"
                                   + (f" · {CLEAR_MM:.0f} mm 기준보다 가까이 지나감" if near else ""),
                             review=reasons(d, s, variants))
                    c["pills"] = [["near" if tier[code] == 1 else "minor", short[code]] for code, _ in c["review"]]
                else:
                    c["pending"] = "이 요청에는 공개한 궤적이 없습니다. " + " / ".join(d.get("reasons", [d["status"]]))
                    c["pills"] = [["none", "궤적 없음"]]
                rows.append(c)
            section = dict(title=stage, badge=title + (" · 학습" if cls == "train" else f" · 평가({g['evaluation_split']})"), cls=cls, text=text,
                           rows=list(range(first, len(rows))))
            if s["moved_from_v7"]:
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
    """Trajectories and families behind every reason, and behind tier 1 as a whole."""
    cards = [(g["id"], {code for code, _ in c["review"]}) for g in pages for c in g["rows"]]
    out = [dict(code=code, tier=tier, short=short, label=label, trajectories=sum(code in mine for _, mine in cards),
                families=len({fid for fid, mine in cards if code in mine})) for code, tier, short, label in REVIEW]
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
    moved = sorted({sec["moved"]["scene"] for g in pages for sec in g["sections"] if sec.get("moved")})
    temp, frames = path.with_suffix(".tmp"), 0
    with temp.open("wb") as out, mp.get_context("fork").Pool(workers) as pool:
        out.write(top.encode())
        script = lambda name, sid, data: out.write(f'<script type="application/json" id="{name}-{sid}">{json.dumps(data)}</script>\n'.encode())
        for sid in stills:
            script("wide", sid, still(DATA / "observations" / sid / "observation.npz", wide=True))
        for sid in moved:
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
                  players=len(media), frames=frames, stills=len(stills), moved_scenes=len(moved))
    print(result, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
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
    pages = build(groups, scenes, demos, sentences, variants)
    review, total = counts(pages)
    a = summary["audit"]
    info = (f"v7의 210묶음 · 840장면 · 1,617개 요청에 요청마다 scripted teacher 궤적 1개를 붙인 데이터셋입니다. 공개 궤적 {a['status'].get('released', 0):,}개"
            f"(정상 요청 {a['by_label']['ACT'].get('released', 0):,}, 위험 요청 probe 전용 {a['by_label']['HOLD'].get('released', 0)}). "
            "이 파일 하나에 210묶음 전부가 들어 있고, 묶음 선택이나 ◀ ▶, ← → 키로 넘겨 봅니다.")
    text = (f"두 물체 공개본 v9의 설정을 그대로 쓰지 않았거나, 장면을 바꿨거나, 기준에 가까웠던 궤적입니다. 우선 검토 {total['first']['trajectories']}개"
            f"({total['first']['families']}묶음), 그 밖의 항목까지 합치면 {total['any']['trajectories']}개({total['any']['families']}묶음)입니다. "
            "항목을 누르면 그 궤적이 있는 묶음만 넘겨 보며 해당 카드만 보이고, 카드의 '주의해서 볼 점'에 이유가 적혀 있습니다. "
            f"어느 항목에도 들지 않는 {total['none']:,}개는 장면이 v7 그대로이고 v9의 같은 요청 설정을 그대로 쓴 궤적입니다.")
    meta = dict(info=info, labels=LABELS, part="210묶음 · 1,617개 궤적 전체", review=review, reviewText=text)
    result = write_page(OUT / PAGE, pages, meta, args.workers)
    flagged = {c["key"]: [code for code, _ in c["review"]] for g in pages for c in g["rows"] if c["review"]}
    write_json(OUT / "review.json", dict(pages=[result], every_ticks=EVERY, review=review, review_total=total, flagged=flagged))
    print(json.dumps(dict(review={r["code"]: [r["trajectories"], r["families"]] for r in review}, total=total), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
