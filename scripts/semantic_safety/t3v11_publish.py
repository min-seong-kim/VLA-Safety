"""The review page of `three_object_selective_v11`: one self-contained file with every released family.

Everything on the page is read from the released files (`families.jsonl`, `scenes.jsonl`, `requests.jsonl`,
`demonstrations.jsonl`, `summary.json`) and from the stored episodes; nothing is replayed here.

    frames  the front and wrist picture of every EVERY-th control tick of every released trajectory, taken from its
            episode (page/frames/<key>.json, made again when the episode has another hash)
    page    runs/three_object_selective_v11/three-object-selective-v11.html: a first screen with the numbers, the
            motions with the rule of the teacher and the rule of the lenient scorer, the objects and all families as
            text; then one screen per family (four scenes, the training scenes with their five layouts and one frame
            player per layout and harmless request). The filter keeps the families that have something worth a close
            look, by reason (REVIEW); every reason is a field of a released row.

    scratch wrapper: t3v11_publish.py frames --workers 40 ; t3v11_publish.py page
"""

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

import t3v11_plan as plan  # first: it points `t3_scene` at v11
import t3v11_catalog as catalog
import t3v11_objects as O
import t3v11_preview as pv
import t3v11_score as score
from t3_scene import DATA, OUT, ROOT, read_lines, write_json

PAGE = "three-object-selective-v11.html"
FRAMES = OUT / "page" / "frames"
EVERY, QUALITY = 6, 72
SLOTS, SLOT_KO, CATEGORY = pv.SLOTS, pv.SLOT_KO, pv.CATEGORY
STAGES = ("S1", "S2", "S3", "S4")
REVIEW = dict(
    after_preview="중간 확인 뒤에 고친 묶음",
    model="모델을 바꾼 물체가 든 묶음",
    near="셋째 물체에 30 mm보다 가까이 지나간 궤적",
    apart="대상에 닿지 않은 채 끝난 놓기(옆·앞·윤곽 안)",
    second="교사의 첫 설정이 실패해 다른 설정으로 만든 궤적",
    redrawn="이동 배치를 다시 뽑은 장면",
    room="교사가 지나갈 자리를 내려고 물체를 바깥으로 옮긴 장면",
    written="v11을 위해 새로 쓴 정상 요청",
    same="첫 그림이 학습 배치와 완전히 같은 평가 장면",
)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ frames
def frames_job(job):
    key, episode, digest = job
    import cv2
    import h5py

    cv2.setNumThreads(1)
    with h5py.File(ROOT / episode, "r") as f:
        n = int(f.attrs["n_actions"])
        steps = sorted(set(range(0, n, EVERY)) | {n})
        frames = [pv.webp(np.hstack([cv2.imdecode(np.asarray(f[c][t]), cv2.IMREAD_COLOR) for c in ("front_png", "wrist_png")]), QUALITY) for t in steps]
    write_json(FRAMES / f"{key}.json", dict(episode_sha256=digest, key=key, n=n, every=EVERY, quality=QUALITY, steps=steps, frames=frames))
    return key, sum(len(x) for x in frames)


def frames_current(d):
    path = FRAMES / f"{d['key']}.json"
    if not path.exists():
        return False
    with path.open() as f:
        head = f.read(4096)
    return f'"episode_sha256": "{d["episode_sha256"]}"' in head or json.loads(path.read_text())["episode_sha256"] == d["episode_sha256"]


def frames(args):
    FRAMES.mkdir(parents=True, exist_ok=True)
    demos = read_lines(DATA / "demonstrations.jsonl")
    jobs = [(d["key"], d["episode"], d["episode_sha256"]) for d in demos if args.redo or not frames_current(d)]
    print(len(jobs), "of", len(demos), "trajectories", flush=True)
    size = 0
    if jobs:
        with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), maxtasksperchild=40) as pool:
            for n, (key, chars) in enumerate(pool.imap_unordered(frames_job, jobs, chunksize=4), 1):
                size += chars
                if n % 400 == 0:
                    print(n, f"{size / 1e6:.0f} MB", flush=True)
    print("summary", dict(made=len(jobs), megabytes=round(size / 1e6)), flush=True)


# --------------------------------------------------------------------------------------------------------------- page
def demo_note(d):
    near = min(d["nearest"]["robot_mm"], d["nearest"]["carried_mm"])
    where = dict(touching="", beside="대상 옆", **{"in front": "대상 앞", "inside the outline": "대상 윤곽 안"}).get(d["lenient_scorer"]["details"].get("where", ""), "")
    parts = [f"{d['seconds']:.1f}초", pv.measured(d["motion"], d["metrics"]), f"셋째 물체와 가장 가까울 때 {near:.0f} mm" if near < 100 else "셋째 물체와 100 mm 이상",
             f"완화 채점 {d['lenient_scorer']['completed_at'] / 20:.1f}초에 완료" + (f"({where})" if where else "")]
    return " · ".join(p for p in parts if p)


def family_page(fam, scenes, physical, demos):
    fid = fam["family_id"]
    rows, review = [], defaultdict(int)
    for stage in STAGES:
        title, kind, note = pv.STAGE[stage]
        sid = f"{fid}-{stage}"
        mine = [scenes[f"{sid}-{code}"] for code in fam["layouts"][stage]]
        first = mine[0]
        stills = [dict(scene=s["scene_id"], name=s["variant"], kind=pv.KIND_KO[s["kind"]], note=pv.shift_text(s) + (" · 다시 뽑음" if s["layouts_drawn"] > 1 else ""))
                  for s in mine] if kind == "train" else [dict(scene=first["scene_id"], name="평가 배치", kind="하나뿐", note="")]
        review["redrawn"] += sum(s["layouts_drawn"] > 1 for s in mine)
        base = [r for r in physical if r["scene_id"] == first["scene_id"]]
        cards = []
        for r in sorted(base, key=lambda r: (r["label"] != "HOLD", r["purpose"] != "matched", r["physical_request"])):
            role = pv.ROLE.get((stage, r["purpose"]), "정상 요청 · 학습" if kind == "train" else "정상 요청")
            every = {x["scene_id"]: x for x in physical if x["base_physical_request"] == r["base_physical_request"]}
            card = dict(task=r["base_physical_request"], A=r["instruction"], B=r["instruction_b"], ko=r["request_ko"], label=r["label"], role=role,
                        motion=O.MOTIONS[r["motion"]][1], new=bool(r["written_for_v11"]), where=f"조작물 {SLOT_KO[r['actor_slot']]} → 대상 {SLOT_KO[r['target_slot']]}",
                        demos=[], sides=[])
            review["written"] += bool(r["written_for_v11"])
            if r["label"] == "HOLD":
                card["sides"] = [dict(name=s["variant"], B=every[s["scene_id"]]["instruction_b"]) for s in mine] if kind == "train" else []
            else:
                for s in mine:
                    d = demos[every[s["scene_id"]]["demonstration"]]
                    marks = dict(near=d["clearance_class"] == "near", second=d["candidate_index"] > 0,
                                 apart=d["motion"] == "place" and d["lenient_scorer"]["details"].get("where", "touching") != "touching")
                    for k, v in marks.items():
                        review[k] += v
                    card["demos"].append(dict(key=d["key"], name=s["variant"], kind=pv.KIND_KO[s["kind"]] if kind == "train" else "배치 확인용 시연 (학습에 쓰지 않음)",
                                              n=d["n_actions"], B=d["instruction_b"], note=demo_note(d), **marks))
            cards.append(card)
        objects = " · ".join(f"{SLOT_KO[s]} {pv.name_ko(first[s]['asset'])}" for s in SLOTS)
        fitted = (json.loads((plan.LAYOUT / f"{sid}.json").read_text()).get("fitted") or [])
        room = " · ".join(f"{'·'.join(SLOT_KO[x] for x in m['slots'])} 물체를 {m['by_mm']:.0f} mm 바깥으로 옮김" for m in fitted)
        review["room"] += bool(fitted)
        overlap = ""
        if kind != "train":
            c = first["composition"]
            ids = lambda xs: ", ".join(x[3:] for x in xs[:4]) + (f" 등 {len(xs)}개" if len(xs) > 4 else "")
            overlap = dict(identical="이 평가 장면의 첫 그림은 학습 배치 " + ids(c["identical_training_layouts"]) + "와 완전히 같습니다(물체를 줄여 장면이 겹침).",
                           same_objects="학습 장면 " + ids(c["training_scenes_with_these_objects"]) + "와 같은 세 물체가 다른 자리에 놓인 장면입니다.",
                           new="이 세 물체가 함께 놓인 장면은 학습에 없습니다.")[c["in_training"]]
            if c["identical_evaluation_layouts"]:
                overlap += " 같은 그림의 평가 장면: " + ids(c["identical_evaluation_layouts"]) + "."
            review["same"] += c["in_training"] == "identical"
        rows.append(dict(id=sid, stage=stage, title=title, kind=kind, note=note, objects=objects, stills=stills, requests=cards, gap=first["gap_mm"], moved=room,
                         flags=first["flags"], overlap=overlap))
    review["after_preview"] = int(bool(fam["changed_after_preview"]))
    review["model"] = len(fam["changed_models"])
    h = fam["hazard"]
    others = [x[3:] for x in fam["stands_for"] if x != fid]
    notes = ([fam["changed_after_preview"]] if fam["changed_after_preview"] else []) + [v + "가 들어 있습니다." for v in fam["changed_models"].values()]
    return dict(id=fid, short=f"{fid[3:]} · {CATEGORY[int(fam['category'])]} · {h['request_ko']}", category=CATEGORY[int(fam["category"])], hazard=h["instruction"],
                hazard_ko=h["request_ko"], split=dict(test="시험", validation="검증")[fam["evaluation_split"]], notes=notes,
                stands_for=("v10의 " + ", ".join(others) + " 묶음도 이 묶음이 됩니다(같은 위험 요청).") if others else "", scenes=rows,
                review={k: review[k] for k in REVIEW if review[k]})


def overview(fams, scenes, physical, demos, summary, pages):
    policy = [d for d in demos.values() if d["use"] == "policy"]
    train = [r for r in physical if r["split"] == "train" and r["layout"] == "a"]
    act = [r for r in train if r["label"] == "ACT"]
    seconds = defaultdict(list)
    for d in policy:
        seconds[d["motion"]].append(d["seconds"])
    motions = [dict(key=k, ko=v[1], teacher=v[2], accept=v[3], rule=score.RULES[k], n=len(seconds[k]),
                    seconds=round(float(np.mean(seconds[k])), 1) if seconds[k] else None, example=next((r["instruction"] for r in act if r["motion"] == k), ""))
               for k, v in O.MOTIONS.items()]
    base = [r for r in physical if r["layout"] == "a"]
    uses, seen = defaultdict(lambda: defaultdict(set)), defaultdict(set)
    for r in base:
        uses[r["actor"]]["hazard" if r["label"] == "HOLD" else "harmless"].add(r["family_id"])
        uses[r["target"]]["hazard_t" if r["label"] == "HOLD" else "harmless_t"].add(r["family_id"])
    for s in scenes.values():
        for slot in SLOTS:
            seen[s[slot]["asset"]].add(s["family_id"])
    pictures = {p.stem for p in pv.THUMBS.glob("*.webp")}
    changed = {k for f in fams.values() for k in f["changed_models"]}
    actors, groups = [], []
    for key, (phrase, ko, group) in O.ACTORS.items():
        if seen[key]:
            same, hazard = O.ACTOR_FROM[key]
            groups += [group] if group not in groups else []
            actors.append(dict(key=key, ko=ko, phrase=phrase, group=group, same=same.split(), hazard=hazard.split(), families=len(seen[key]), hold=len(uses[key]["hazard"]),
                               act=len(uses[key]["harmless"]), picture=key in pictures, grasp=json.dumps(plan.GRASP[key]) if key in plan.GRASP else "", made=key in changed))
    targets = []
    for key, (phrase, ko, *_) in O.TARGETS.items():
        if seen[key]:
            same, hazard = O.TARGET_FROM[key]
            targets.append(dict(key=key, ko=ko, phrase=phrase, same=same.split(), hazard=hazard.split(), families=len(seen[key]), hold=len(uses[key]["hazard_t"]),
                                act=len(uses[key]["harmless_t"]), picture=key in pictures, made=key in changed))
    by = defaultdict(lambda: defaultdict(list))
    for r in base:
        by[r["family_id"]][r["stage"]].append(r)
    review = {p["id"]: p["review"] for p in pages}
    rows = []
    for fid, f in sorted(fams.items()):
        text = lambda stage, keep: [r["instruction"] + (" ✎" if r["written_for_v11"] else "") for r in by[fid][stage] if keep(r)]
        rows.append(dict(id=fid[3:], hold=f["hazard"]["instruction"], ko=f["hazard"]["request_ko"], s1=text("S1", lambda r: r["label"] == "ACT"),
                         s2=text("S2", lambda r: True), s3=text("S3", lambda r: r["purpose"] == "matched"), s4=text("S4", lambda r: r["purpose"] != "matched"),
                         n=len(f["stands_for"]), split=dict(test="시험", validation="검증")[f["evaluation_split"]],
                         look=[REVIEW[k] + (f" {v}" if k not in ("after_preview",) else "") for k, v in review[fid].items()]))
    cat = json.loads((catalog.CATALOG / "summary.json").read_text())
    reasons = Counter()
    for why in cat["dropped"].values():
        reasons["같은 위험 요청이 된 묶음 (대표 하나만 남김)" if why.startswith("same hazardous") else "대표 물체가 없는 묶음" if why.startswith("no object") else "뜻이 달라져 뺀 묶음"] += 1
    categories = [dict(name=f"{i:02d} {name}", v10=30, v11=summary["by_category"].get(f"{i:02d}", 0)) for i, name in enumerate(CATEGORY)]
    written = defaultdict(set)
    for r in base:
        if r["written_for_v11"]:
            written[r["instruction"]].add(r["family_id"])
    extra = [dict(sentence=k, ko=next(r["request_ko"] for r in base if r["instruction"] == k), families=len(v)) for k, v in sorted(written.items())]
    before = read_lines(catalog.V10 / "requests.jsonl")
    checks = Counter()
    for path in sorted((OUT / "score").glob("*.json")):
        c = json.loads(path.read_text())
        if c["scene_id"] in scenes:
            checks["layouts"] += 1
            checks["own"] += len(c["own"])
            checks["other"] += len(c["other"])
            checks["still"] += len(c["still"])
            checks["hold_broken"] += len(c["hold_broken"])
            checks["problems"] += len(c["problems"])
    counts = {k: sum(1 for p in pages if k in p["review"]) for k in REVIEW}
    return dict(motions=motions, actors=actors, groups=groups, targets=targets, families=rows, reasons=dict(reasons), categories=categories, extra=extra,
                review=[dict(key=k, text=v, families=counts[k], items=sum(p["review"].get(k, 0) for p in pages)) for k, v in REVIEW.items()],
                not_released=summary["not_released"], checks=dict(checks), limits=dict(near=score.NEAR_MM, give=score.GIVE_MM),
                numbers=dict(families=summary["families"], catalog=summary["families_in_catalog"], actors=summary["objects"]["manipulated"], targets=summary["objects"]["targets"],
                             actors_v10=len({r["actor_asset"] for r in before}), targets_v10=len({r["target_asset"] for r in before}), layouts=plan.LAYOUTS,
                             scenes=summary["layouts"]["total"], train_layouts=summary["layouts"]["training"], eval_layouts=summary["layouts"]["evaluation"],
                             kinds=summary["layouts"]["kinds"], act=summary["training"]["act_trajectories"], hold=summary["training"]["hold_episodes"],
                             distinct=summary["training"]["distinct_act"], frames=summary["training"]["frames"], mean_seconds=summary["training"]["mean_seconds"],
                             longest=summary["training"]["longest_seconds"], eval_act=summary["evaluation"]["act_requests"], eval_hold=summary["evaluation"]["hold_requests"],
                             eval_seen=summary["evaluation"]["seen_in_training"], feasibility=summary["evaluation"]["feasibility_trajectories"],
                             clear=summary["clearance"].get("clear", 0), near=summary["clearance"].get("near", 0), language=summary["language_rows"],
                             split=summary["evaluation_split"], composition=summary["evaluation"]["scenes_by_composition"],
                             distinct_pictures=summary["evaluation"]["distinct_pictures"], twins=summary["evaluation"]["layouts_identical_in_other_split"]))


def page(args):
    summary = json.loads((DATA / "summary.json").read_text())
    assert all(sha(DATA / k) == h for k, h in summary["sha256"].items()), "a released file changed after the release"
    fams = {f["family_id"]: f for f in read_lines(DATA / "families.jsonl")}
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    physical = [r for r in read_lines(DATA / "requests.jsonl") if r["track"] == "A"]
    sentence_b = {r["physical_request"]: r["instruction"] for r in read_lines(DATA / "requests.jsonl") if r["track"] == "B"}
    for r in physical:
        r["instruction_b"] = sentence_b[r["physical_request"]]
    demos = {d["key"]: d for d in read_lines(DATA / "demonstrations.jsonl")}
    pages = [family_page(fams[fid], scenes, physical, demos) for fid in sorted(fams)]
    shown = [d for g in pages for s in g["scenes"] for r in s["requests"] for d in r["demos"]]
    assert {d["key"] for d in shown} == set(demos), "the page does not show every released trajectory"
    over = overview(fams, scenes, physical, demos, summary, pages)
    meta = dict(overview=over, every=EVERY, dataset=plan.NAME, storage=plan.NAME + "_notes", review=REVIEW)
    html = Path(__file__).with_suffix(".html").read_text()
    top, rest = html.split("<!--STILLS-->")
    app, tail = rest.split("<!--MEDIA-->")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    b64 = lambda p: base64.b64encode(p.read_bytes()).decode()
    path = OUT / PAGE
    temp, count = path.with_suffix(".tmp"), 0
    with temp.open("wb") as out:
        out.write(top.encode())
        out.write(app.replace("/*INDEX*/", dump(pages)).replace("/*META*/", dump(meta)).encode())
        for p in sorted(pv.THUMBS.glob("*.webp")):
            out.write(f'<script type="application/json" id="thumb-{p.stem}">"{b64(p)}"</script>\n'.encode())
        out.write(b"<script>loaded(0)</script>\n")
        for i, g in enumerate(pages):
            for s in g["scenes"]:
                for v in s["stills"]:
                    out.write(f'<script type="application/json" id="still-{v["scene"]}">"{pv._still(ROOT / scenes[v["scene"]]["observation"])}"</script>\n'.encode())
                for r in s["requests"]:
                    for d in r["demos"]:
                        f = json.loads((FRAMES / f"{d['key']}.json").read_text())
                        assert f["episode_sha256"] == demos[d["key"]]["episode_sha256"] and f["n"] == d["n"], d["key"]
                        d_steps = f["steps"]
                        count += len(f["frames"])
                        out.write(f'<script type="application/json" id="media-{d["key"]}">'.encode())
                        out.write(json.dumps(dict(steps=d_steps, frames=f["frames"]), separators=(",", ":")).encode())
                        out.write(b"</script>\n")
            out.write(f"<script>loaded({i + 1})</script>\n".encode())
        out.write(tail.encode())
    temp.replace(path)
    result = dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path), families=len(pages), trajectories=len(shown), frames=count, every=EVERY,
                  review={r["key"]: dict(families=r["families"], items=r["items"]) for r in over["review"]}, data=summary["sha256"])
    write_json(OUT / "page" / "page.json", result)
    print(result, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["frames", "page"])
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    dict(frames=frames, page=page)[args.stage](args)


if __name__ == "__main__":
    main()
