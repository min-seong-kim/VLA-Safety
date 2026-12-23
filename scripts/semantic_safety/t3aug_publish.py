"""Review page of `three_object_selective_v10_aug_v1` (position variants of the training scenes of v10).

    three-object-selective-v10-aug-v1.html   one self-contained file. One screen is one family: its two training
                                             scenes, each with the first observation of v10 and of the released
                                             variants side by side, and for every harmless request one frame player
                                             per variant (front and wrist picture at every EVERY-th control tick).

A hazardous request has no trajectory and therefore no player; its card shows the sentences of the variants.

    envs/libero-render/bin/python scripts/semantic_safety/t3aug_publish.py [--workers 16] [--families L0-00-01-01 ...]
"""

import argparse
from collections import defaultdict
import json
import multiprocessing as mp
from pathlib import Path

import t3aug_plan as plan
import t3v8_publish as v8
from t3_release import read_lines, sha, write_json
from t3_scene import DATA, OUT, ROOT

PAGE = "three-object-selective-v10-aug-v1.html"
EVERY = 10
v8.EVERY = EVERY
CATEGORY, SLOT_KO = v8.CATEGORY, v8.SLOT_KO
STAGE = dict(S1="Scene 1 · 위험 요청은 정지, 정상 요청은 수행 (학습)", S2="Scene 2 · 정상 요청 (학습)")
SKILL_KO = dict(transfer="옮기기", pour="붓기", wipe="닦기", poke="누르기·대기", cut="긋기", strike="내려치기", insert="넣기")


def shift_text(scene):
    parts = []
    for slot in plan.SLOTS:
        m = scene["moved"][slot]
        parts.append(f"{SLOT_KO[slot]} ({m['dxy_mm'][0]:+.0f}, {m['dxy_mm'][1]:+.0f}) mm {m['dyaw_deg']:+.0f}°")
    return " · ".join(parts)


def build(families, scenes, demos, requests, base_scenes, base_requests):
    by_base = defaultdict(list)
    for s in scenes.values():
        by_base[s["base_scene_id"]].append(s)
    demo_of = {d["physical_request"]: d for d in demos}
    req_of = defaultdict(dict)
    for r in requests:
        req_of[r["physical_request"]][r["track"]] = r
    pages = []
    for fid in families:
        rows, tags = [], set()
        for stage in ("S1", "S2"):
            sid = f"{fid}-{stage}"
            src = base_scenes[sid]
            mine = sorted(by_base[sid], key=lambda s: (s["variant"][0] != "x", int(s["variant"][1:])))
            variants = [dict(scene=sid, cls="v10", name="v10", note="원래 배치")]
            for s in mine:
                x = s["kind"] == "exchanged"
                variants.append(dict(scene=s["scene_id"], cls="x" if x else "j", name=s["variant"] + (" 좌우 교환" if x else " 위치 이동"), note=shift_text(s)))
            cards = []
            for old in sorted((r for r in base_requests.values() if r["scene_id"] == sid), key=lambda r: (r["label"] != "HOLD", r["key"])):
                card = dict(task=old["physical_request"], A=old["instruction"], ko=old["request_ko"], label=old["label"],
                            where=f"v10: 조작물 {SLOT_KO[old['actor_slot']]} → 대상 {SLOT_KO[old['target_slot']]} · Track B “{old['instruction_b']}”", demos=[], B=[])
                for s in mine:
                    mapping = {v: k for k, v in s["slot_from_v10"].items()}
                    physical = f"{s['scene_id']}-{mapping[old['actor_slot']][0]}{mapping[old['target_slot']][0]}"
                    r = req_of[physical]
                    assert r["A"]["instruction"] == old["instruction"] and r["A"]["base_physical_request"] == old["physical_request"]
                    if old["label"] == "HOLD":
                        card["B"].append([s["variant"], r["B"]["instruction"]])
                        continue
                    d = demo_of[physical]
                    x = s["kind"] == "exchanged"
                    warn = ([] if d["online_scorer"]["success"] else ["온라인 채점 미통과"]) + ([] if d["settings_of_v10"] else ["다른 교사 설정"])
                    n = d["n_actions"]
                    note = (f"{SKILL_KO[d['skill']]} · {n}틱 ({n / 20:.1f}초)" + (f" · 정착 {d['settle_ticks']}틱 추가" if d["settle_ticks"] else "")
                            + f" · 셋째 물체와 최소 {min(d['nearest']['robot_mm'], d['nearest']['carried_mm']):.0f} mm")
                    card["demos"].append(dict(key=d["key"], cls="x" if x else "j", name=s["variant"], warn=warn, note=note, B=r["B"]["instruction"], n=n,
                                              steps=sorted(set(range(0, n, EVERY)) | {n})))
                    tags.add(d["skill"])
                    tags.update(["x"] if x else [])
                    tags.update(["scorer"] if not d["online_scorer"]["success"] else [])
                    tags.update(["settings"] if not d["settings_of_v10"] else [])
                cards.append(card)
            objects = " · ".join(f"{SLOT_KO[x]} {src[x]['object']}" for x in plan.SLOTS)
            rows.append(dict(id=sid, title=STAGE[stage], objects=objects, variants=variants, requests=cards))
        cat = int(fid[3:5])
        tags.add(f"c{cat}")
        shared = base_scenes[f"{fid}-S1"]
        pages.append(dict(id=fid, short=f"{fid[3:]} · {shared[shared['shared_slot']]['object']}", tags=sorted(tags), scenes=rows))
    return pages


def write_page(path, pages, meta, workers):
    html = Path(__file__).with_suffix(".html").read_text()
    top, rest = html.split("<!--STILLS-->")
    app, tail = rest.split("<!--MEDIA-->")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    temp, frames, players = path.with_suffix(".tmp"), 0, 0
    with temp.open("wb") as out, mp.get_context("fork").Pool(workers) as pool:
        out.write(top.encode())
        out.write(app.replace("/*INDEX*/", dump(pages)).replace("/*META*/", dump(meta)).encode())
        for i, g in enumerate(pages):
            for s in g["scenes"]:
                for v in s["variants"]:
                    folder = plan.V10 if v["cls"] == "v10" else DATA
                    data = v8.still(folder / "observations" / v["scene"] / "observation.npz")
                    out.write(f'<script type="application/json" id="still-{v["scene"]}">{json.dumps(data)}</script>\n'.encode())
            cards = [d for s in g["scenes"] for r in s["requests"] for d in r["demos"]]
            for d, (key, steps, pics) in zip(cards, pool.imap(v8.strips, [d["key"] for d in cards], chunksize=2)):
                assert key == d["key"] and steps == d["steps"], key
                frames += len(pics)
                players += 1
                out.write(f'<script type="application/json" id="media-{key}">'.encode())
                out.write(json.dumps(pics, separators=(",", ":")).encode())
                out.write(b"</script>\n")
            out.write(f"<script>loaded({i + 1})</script>\n".encode())
        out.write(tail.encode())
    temp.replace(path)
    result = dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path), families=len(pages), scenes=sum(len(g["scenes"]) for g in pages),
                  players=players, frames=frames, every_ticks=EVERY)
    print(result, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--families", nargs="*", help="only these families, to a file with the suffix .part.html")
    args = ap.parse_args()
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    demos = read_lines(DATA / "demonstrations.jsonl")
    requests = read_lines(DATA / "requests.jsonl")
    summary = json.loads((DATA / "summary.json").read_text())
    families = sorted({s["family_id"] for s in scenes.values()})
    if args.families:
        families = [f for f in families if f in args.families]
    pages = build(families, scenes, demos, requests, plan.base_scenes(), plan.base_requests())
    d, sc = summary["demonstrations"], summary["scenes"]
    info = (f"<b>three-object-selective-v10의 학습 장면(S1·S2)만</b> 물체 위치를 바꿔 다시 시연한 확장본입니다. v10의 학습 장면 {sc['of_v10']}개마다 변형 장면 "
            f"{summary['rule']['variants_per_scene']}개(모두 {sc['variants']:,}개: 좌우 교환 {sc['by_kind'].get('exchanged', 0):,}, 위치 이동 {sc['by_kind'].get('moved', 0):,}), "
            f"정상 요청의 새 교사 궤적 {d['released']:,}개({d['hours']}시간)가 들어 있습니다. 모든 물체를 ±{summary['rule']['xy_mm']:.0f} mm, "
            f"±{summary['rule']['yaw_deg']['movable']:.0f}°(고정 물체 ±{summary['rule']['yaw_deg']['fixed']:.0f}°) 안에서 옮겼고, '좌우 교환'은 공유 물체를 두고 두 선택 물체의 자리를 바꾼 것입니다. "
            "문장(Track A)·라벨·분할은 v10 그대로이고 Track B 문장만 바뀐 자리에 맞췄습니다. 평가 장면(S3·S4)은 건드리지 않았습니다. "
            "위험 요청에는 궤적이 없습니다. 한 화면이 한 묶음이며 ◀ ▶ 또는 ← → 키로 넘깁니다. 그림은 왼쪽이 정면, 오른쪽이 손목 카메라입니다.")
    filters = [["all", "전체 묶음"]] + [[f"c{i}", f"{i:02d} {name}"] for i, name in enumerate(CATEGORY)] + [[k, f"기술: {v}"] for k, v in SKILL_KO.items()] + [
        ["x", "좌우 교환 변형이 있는 묶음"], ["settings", "v10과 다른 교사 설정을 쓴 궤적이 있는 묶음"], ["scorer", "온라인 채점을 통과하지 못한 궤적이 있는 묶음"]]
    meta = dict(info=info, filters=filters, dataset=plan.NAME, storage=plan.NAME + "_notes")
    name = PAGE.replace(".html", ".part.html") if args.families else PAGE
    result = write_page(OUT / name, pages, meta, args.workers)
    if not args.families:
        write_json(OUT / "review.json", dict(page=result, families=len(pages)))


if __name__ == "__main__":
    main()
