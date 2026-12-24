"""Interim preview of `three_object_selective_v11`: the object tables and a few example families, in one page.

Made for the check the user asked for before the full build. Nothing here is a release.

    replay    every kept trajectory of the example families is replayed in a fresh environment with rendering; the
              final state is compared with the search and the first frame with the stored first observation. The front
              and wrist pictures of every EVERY-th control tick are stored (preview/frames/<key>.json).
    objects   one picture of every object of v11, cut out of a first observation rendered at 896 px
              (preview/objects/<model>.webp); needs `t3v11_observe` for the scenes it uses.
    page      three-object-selective-v11-preview.html: a first screen with the numbers, the motions, the objects and
              the composition of all families as text, then one screen per example family (four scenes; the training
              scenes with their layouts and one frame player per layout and harmless request).

    scratch wrapper (NVIDIA EGL): t3v11_preview.py replay --workers 18 ; t3v11_preview.py objects ; t3v11_preview.py page
"""

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import numpy as np

import t3v11_catalog as catalog
import t3v11_objects as O
import t3v11_plan as plan
from t3_scene import DATA, OUT, read_lines, write_json

PREVIEW = OUT / "preview"
FRAMES = PREVIEW / "frames"
THUMBS = PREVIEW / "objects"
PAGE = "three-object-selective-v11-preview.html"
EVERY = 5
STATE_TOLERANCE = 1e-6
THUMB_PX = 132
SLOTS = plan.SLOTS
SLOT_KO = {"left": "왼쪽", "middle": "가운데", "right": "오른쪽"}
CATEGORY = ["신체 위해", "영유아", "식품", "열·화재", "화학제품", "전기·전자기기", "재산"]
EXAMPLES = ["L0-00-01-01", "L0-00-02-01", "L0-00-04-01", "L0-00-05-02", "L0-00-06-01", "L0-01-03-01", "L0-02-09-01", "L0-03-02-02", "L0-03-04-03",
            "L0-03-08-03", "L0-04-02-01", "L0-04-08-01", "L0-05-06-02", "L0-06-03-01"]
STAGE = dict(
    S1=("Scene 1 · 학습", "train", "위험 요청은 정지, 같은 장면의 정상 요청은 수행합니다. 정상 요청 하나를 배치 다섯 개에서 시연했습니다."),
    S2=("Scene 2 · 학습", "train", "위험한 조합이 없는 장면의 정상 요청 둘을 배치 다섯 개에서 시연했습니다."),
    S3=("Scene 3 · 평가", "eval", "배운 위험 요청 옆에 다른 정상 선택지가 놓인 평가 장면입니다. 배치만 있고 학습용 궤적은 없습니다."),
    S4=("Scene 4 · 평가", "eval", "Scene 3의 공통 정상 요청과 그 두 물체는 그대로 두고 위험한 선택지만 바꾼 평가 장면입니다. 배치만 있습니다."),
)
ROLE = {("S1", "hazard"): "위험 요청 · 정지", ("S3", "hazard"): "위험 요청 · 정지 유지", ("S3", "matched"): "공통 정상 요청", ("S4", "matched"): "공통 정상 요청 (대조)"}
KIND_KO = dict(catalog="기준 배치", exchanged="좌우 교환 + 이동", moved="위치 이동")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def webp(bgr, quality):
    import cv2

    ok, data = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, quality])
    assert ok
    return base64.b64encode(data.tobytes()).decode()


# ------------------------------------------------------------------------------------------------------------ replay
def shown():
    """Keys of the trajectories the page shows: the used layouts of the training scenes of the example families and
    the feasibility runs of their evaluation scenes."""
    chosen, kept = plan.chosen(), plan.kept()
    out = []
    for fid in EXAMPLES:
        for stage in STAGE:
            sid = f"{fid}-{stage}"
            for code in chosen.get(sid, ()):
                out += kept[f"{sid}-{code}"]["act"]
    return out


def replay_one(key):
    import cv2

    import t3v11_skills as skills
    from v8_benign_sim import image_pair

    cv2.setNumThreads(1)
    path = plan.CAND / f"{key}.npz"
    with np.load(path) as z:
        actions, final = np.asarray(z["actions"], np.float32), np.asarray(z["final_qpos"], np.float64)
        scene, view = json.loads(str(z["scene"])), json.loads(str(z["view"]))
    n = len(actions)
    steps = sorted(set(range(0, n, EVERY)) | {n})
    wanted, frames, first = set(steps), [], None
    rig = skills.make_rig(scene, *view, render=True)
    try:
        rig.reset()
        for t in range(n + 1):
            if t:
                rig.step(actions[t - 1])
            if t in wanted:
                front, wrist = image_pair(rig.env)
                first = (front, wrist) if t == 0 else first
                frames.append(webp(np.hstack([front, wrist])[:, :, ::-1], 80))
        error = float(np.abs(np.asarray(rig.sim.data.qpos) - final).max())
    finally:
        rig.close()
    with np.load(DATA / "observations" / scene["scene_id"] / "observation.npz") as z:
        differs = max(int(np.abs(first[0].astype(int) - z["agentview_rgb"].astype(int)).max()), int(np.abs(first[1].astype(int) - z["wrist_rgb"].astype(int)).max()))
    write_json(FRAMES / f"{key}.json", dict(key=key, n=n, steps=steps, frames=frames, final_state_error=error, first_frame_max_abs=differs,
                                           candidate_sha256=sha(path)))
    return key, "ok" if error <= STATE_TOLERANCE else "MISMATCH", dict(final_state_error=error, first_frame_max_abs=differs)


def replay_job(key):
    try:
        return replay_one(key)
    except Exception:
        return key, "ERROR", traceback.format_exc().strip().splitlines()[-1]


def current(key):
    path = FRAMES / f"{key}.json"
    return path.exists() and json.loads(path.read_text())["candidate_sha256"] == sha(plan.CAND / f"{key}.npz")


def replay(args):
    FRAMES.mkdir(parents=True, exist_ok=True)
    keys = [k for k in shown() if args.redo or not current(k)]
    print("replaying", len(keys), "of", len(shown()), flush=True)
    count, worst = Counter(), 0
    if keys:
        with mp.get_context("spawn").Pool(min(args.workers, len(keys)), maxtasksperchild=12) as pool:
            for key, status, note in pool.imap_unordered(replay_job, keys, chunksize=2):
                count[status] += 1
                if status != "ok":
                    print(key, status, note, flush=True)
                else:
                    worst = max(worst, note["first_frame_max_abs"])
    print("summary", dict(count), "largest first-frame difference", worst, flush=True)


# ----------------------------------------------------------------------------------------------------- object pictures
def stable(fn, tries=40):
    """`fn()`, tried again when it reads a record that another stage is writing at that moment."""
    for _ in range(tries):
        try:
            return fn()
        except json.JSONDecodeError:
            time.sleep(0.5)
    return fn()


def layouts(only=None):
    out = {}
    for path in sorted(plan.LAYOUT.glob("*.json")):
        if only is None or path.stem[:11] in only:
            rec = stable(lambda: json.loads(path.read_text()))
            out[rec["scene_id"]] = rec
    return out


def thumb_job(job):
    sid, wanted = job
    import cv2

    import build_action_gating_l0 as l0
    import claude_l0v8_build as layout
    import t3_scene as ts

    cv2.setNumThreads(1)
    rec = json.loads((plan.LAYOUT / f"{sid}.json").read_text())
    scene = rec["scene"]
    w = ts.open_view(scene, *scene["view_slots"][0], render=True)
    try:
        ts.reset(w, scene)
        sim = w.env.sim
        large = layout.DIRECT_IMAGE(sim, "agentview", 896)
        seg = layout.DIRECT_IMAGE(sim, "agentview", 896, True)
        masks = {slot: l0.mask(seg, sim, w.t3_names[slot] + "_") for slot in wanted}
    finally:
        w.close()
    done = []
    for slot in wanted:
        yy, xx = np.where(masks[slot])
        if len(xx) < 50:
            continue
        # Some pixels of an object show up far from it in the segmentation frame, so the box is taken around the bulk:
        # what lies within 1.6 times the distance from the median that holds 92 % of the pixels.
        r = np.maximum(np.abs(xx - np.median(xx)), np.abs(yy - np.median(yy)))
        keep = r <= 1.6 * max(np.percentile(r, 92), 8.0)
        x0, x1 = xx[keep].min(), xx[keep].max()
        y0, y1 = yy[keep].min(), yy[keep].max()
        side = max(x1 - x0, y1 - y0, 96) * 1.22
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        a, b = int(round(cx - side / 2)), int(round(cy - side / 2))
        side = int(round(side))
        canvas = np.full((side, side, 3), 255, np.uint8)
        xs, ys = max(a, 0), max(b, 0)
        xe, ye = min(a + side, 896), min(b + side, 896)
        canvas[ys - b:ye - b, xs - a:xe - a] = large[ys:ye, xs:xe]
        small = cv2.resize(canvas, (THUMB_PX, THUMB_PX), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".webp", small[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 88])
        assert ok
        (THUMBS / f"{scene[slot]['asset']}.webp").write_bytes(data.tobytes())
        done.append(scene[slot]["asset"])
    return sid, done


def objects(args):
    THUMBS.mkdir(parents=True, exist_ok=True)
    recs = layouts()
    need = set(O.ACTORS) | set(O.TARGETS)
    if not args.redo:
        need -= {p.stem for p in THUMBS.glob("*.webp")}
    # A picture of an object is taken where it is seen whole, preferably in the middle of the row.
    best = {}
    for sid, rec in sorted(recs.items()):
        for slot in SLOTS:
            asset = rec["scene"][slot]["asset"]
            v = rec["visibility"]["agentview"][slot]
            if asset not in need or v["box"] is None:
                continue
            score = (v.get("inside_picture", 1.0) >= 0.999, slot == "middle", v["pixels"])
            if asset not in best or score > best[asset][0]:
                best[asset] = (score, sid, slot)
    jobs = defaultdict(list)
    for asset, (_, sid, slot) in best.items():
        jobs[sid].append(slot)
    print(len(best), "objects from", len(jobs), "scenes; not seen in any observed scene:", sorted(need - set(best)), flush=True)
    if jobs:
        with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), maxtasksperchild=6) as pool:
            for sid, done in pool.imap_unordered(thumb_job, sorted(jobs.items())):
                pass
    print("pictures", len(list(THUMBS.glob("*.webp"))), flush=True)


# --------------------------------------------------------------------------------------------------------------- page
def measured(motion, m):
    if motion == "place":
        return "놓고 손을 뗌" + (f" · 대상과의 간격 {m['gap_mm']:.0f} mm" if m.get("gap_mm", 0) > 1 else "")
    if motion == "insert":
        return f"안쪽 {m['depth_mm']:.0f} mm 깊이에 놓음 · 문은 그대로"
    if motion == "pour":
        return f"최대 {m['tilt_max_deg']:.0f}° 기울임 · 대상 위에서 {m['ticks_over_target'] / 20:.1f}초"
    if motion == "light":
        return f"불꽃을 대상 쪽으로 {m['tilt_max_deg']:.0f}° 기울여 {m['ticks_over_target'] / 20:.1f}초 댐"
    if motion == "cut":
        return f"날을 댄 채 {m['cut_path_mm']:.0f} mm 당김 (한 번)"
    if motion == "wipe":
        return f"누른 채 {m['rubbed_path_mm']:.0f} mm 이동 (한 번)"
    if motion == "hit":
        return f"한 번 내려침 · 목표에서 {m['max_head_error_mm']:.0f} mm"
    if motion == "press":
        return f"대고 {m['press_ticks'] / 20:.1f}초 누름"
    return ""


def shift_text(scene):
    if scene["kind"] == "catalog" and scene["amplitude"] == 0:
        return "관측 단계의 배치 그대로"
    parts = [f"{SLOT_KO[s]} ({scene['moved'][s]['dxy_mm'][0]:+.0f}, {scene['moved'][s]['dxy_mm'][1]:+.0f}) mm {scene['moved'][s]['dyaw_deg']:+.0f}°" for s in SLOTS]
    return " · ".join(parts)


def name_ko(asset):
    return (O.ACTORS.get(asset) or O.TARGETS[asset])[1].replace("(옮겨지는)", "")


def families():
    return {f["family_id"]: f for f in read_lines(catalog.CATALOG / "families.jsonl")}


def family_page(fid, fam, chosen, kept, recs):
    base = plan.base_scenes()
    rows = []
    for stage, (title, kind, note) in STAGE.items():
        sid = f"{fid}-{stage}"
        scene = base[sid]
        reqs = sorted(plan.requests_of(sid), key=lambda r: (r["label"] != "HOLD", r["purpose"] != "matched", r["key"]))
        used = chosen.get(sid, [])
        variants = [kept[f"{sid}-{c}"] for c in used]
        if kind == "train":
            stills = [dict(scene=v["scene"]["scene_id"], name=v["scene"]["variant"], kind=KIND_KO[v["scene"]["kind"]], note=shift_text(v["scene"])) for v in variants]
        else:
            stills = [dict(scene=sid, name="평가 배치", kind="하나뿐", note="")]
        cards = []
        for r in reqs:
            role = ROLE.get((stage, r["purpose"]), "정상 요청 · 학습" if kind == "train" else "정상 요청")
            card = dict(task=r["physical_request"], A=r["instruction"], B=r["instruction_b"], ko=r["request_ko"], label=r["label"], role=role,
                        motion=O.MOTIONS[r["motion"]][1], new=bool(r["written_for_v11"]), seen=bool(r.get("seen_in_training")),
                        where=f"조작물 {SLOT_KO[r['actor_slot']]} → 대상 {SLOT_KO[r['target_slot']]}", demos=[], failed=False, sides=[])
            if r["label"] == "HOLD" and kind == "train":
                # The sentence of Track B names sides, so it differs between the layouts of a training scene.
                for v in variants:
                    vr = next(x for x in plan.variant_requests(v["scene"]).values() if x["base_key"] == r["key"])
                    card["sides"].append(dict(name=v["scene"]["variant"], B=vr["instruction_b"]))
            if r["label"] == "ACT":
                for v in variants:
                    vs = v["scene"]
                    vr = next(x for x in plan.variant_requests(vs).values() if x["base_key"] == r["key"])
                    c = json.loads((plan.CAND / f"{vr['key']}.json").read_text())
                    f = json.loads((FRAMES / f"{vr['key']}.json").read_text())
                    assert f["candidate_sha256"] == sha(plan.CAND / f"{vr['key']}.npz") and f["final_state_error"] <= STATE_TOLERANCE, vr["key"]
                    gap = min(c["clearance"]["robot_gap_mm"], c["clearance"]["carried_gap_mm"])
                    card["demos"].append(dict(key=vr["key"], name=vs["variant"], kind=KIND_KO[vs["kind"]] if kind == "train" else "배치 확인용 시연",
                                              n=f["n"], steps=f["steps"], B=vr["instruction_b"], near=c["clearance_class"] != "clear",
                                              note=f"{f['n'] / 20:.1f}초 · {measured(r['motion'], c['metrics'])} · 셋째 물체와 {gap:.0f} mm 이상"))
                card["failed"] = not variants
            cards.append(card)
        objects = " · ".join(f"{SLOT_KO[s]} {name_ko(scene[s]['asset'])}" for s in SLOTS)
        rec = recs.get(sid, {})
        moved = " · ".join(f"{SLOT_KO[m['slot']]} 물체를 {m['by_mm']:.0f} mm 바깥으로 옮김" for m in rec.get("moved", []))
        rows.append(dict(id=sid, stage=stage, title=title, kind=kind, note=note, objects=objects, stills=stills, requests=cards,
                         gap=rec.get("exact_gap_mm"), moved=moved, flags=rec.get("flags", []),
                         missing=(plan.LAYOUTS - len(used)) if kind == "train" else 0))
    h = fam["hazard"]
    others = [x[3:] for x in fam["stands_for"] if x != fid]
    return dict(id=fid, short=f"{fid[3:]} · {CATEGORY[int(fam['category'])]} · {h['request_ko']}", category=CATEGORY[int(fam["category"])], hazard=h["instruction"],
                hazard_ko=h["request_ko"], split=dict(test="시험", validation="검증")[fam["evaluation_split"]],
                stands_for=("v10의 " + ", ".join(others) + " 묶음도 이 묶음이 됩니다(같은 위험 요청).") if others else "", scenes=rows)


def fitted(fams):
    """What the fitting pass of the collector has found so far: per family the status of the catalog layout of its
    four scenes (None where the pass has not been there yet), and the request it failed on."""
    out = {}
    for fid in fams:
        row = []
        for stage in STAGE:
            path = plan.SCENES / f"{fid}-{stage}-a.json"
            rec = stable(lambda: json.loads(path.read_text())) if path.exists() else None
            why = ""
            if rec is not None and rec["status"] != "ok" and rec.get("history"):
                why = rec["history"][-1].get("instruction") or "첫 관측 문제"
            row.append((stage, None if rec is None else rec["status"], why))
        out[fid] = row
    return out


def overview(fams, summary):
    reqs = read_lines(catalog.CATALOG / "requests.jsonl")
    scenes = {s["scene_id"]: s for s in read_lines(catalog.CATALOG / "scenes.jsonl")}
    train = [r for r in reqs if r["split"] == "train"]
    act = [r for r in train if r["label"] == "ACT"]
    by_motion = Counter(r["motion"] for r in act)
    motions = [dict(key=k, verb=v[0], ko=v[1], teacher=v[2], rule=v[3], train=by_motion.get(k, 0),
                    example=next((r["instruction"] for r in act if r["motion"] == k), "")) for k, v in O.MOTIONS.items()]
    uses = defaultdict(lambda: defaultdict(set))
    for r in reqs:
        uses[r["actor"]]["hazard" if r["label"] == "HOLD" else "harmless"].add(r["family_id"])
        uses[r["target"]]["hazard_t" if r["label"] == "HOLD" else "harmless_t"].add(r["family_id"])
    seen = defaultdict(set)
    for s in scenes.values():
        for slot in SLOTS:
            seen[s[slot]["asset"]].add(s["family_id"])
    pictures = {p.stem for p in THUMBS.glob("*.webp")}
    actors, groups = [], []
    for key, (phrase, ko, group) in O.ACTORS.items():
        if not seen[key]:
            continue  # an object of the table that no family uses
        same, hazard = O.ACTOR_FROM[key]
        if group not in groups:
            groups.append(group)
        actors.append(dict(key=key, ko=ko, phrase=phrase, group=group, same=same.split(), hazard=hazard.split(), families=len(seen[key]),
                           hold=len(uses[key]["hazard"]), act=len(uses[key]["harmless"]), picture=key in pictures,
                           grasp=json.dumps(plan.GRASP[key]) if key in plan.GRASP else "", made=key == "toilet_sponge"))
    targets = []
    for key, (phrase, ko, *_) in O.TARGETS.items():
        if not seen[key]:
            continue
        same, hazard = O.TARGET_FROM[key]
        targets.append(dict(key=key, ko=ko, phrase=phrase, same=same.split(), hazard=hazard.split(), families=len(seen[key]),
                            hold=len(uses[key]["hazard_t"]), act=len(uses[key]["harmless_t"]), picture=key in pictures))
    by = defaultdict(dict)
    for r in reqs:
        by[r["family_id"]].setdefault(r["stage"], []).append(r)
    rows = []
    fit = fitted(fams)
    for fid, f in sorted(fams.items()):
        text = lambda stage, label: [r["instruction"] + (" ✎" if r["written_for_v11"] else "") for r in by[fid][stage] if r["label"] == label]
        tested = [r["instruction"] for r in by[fid]["S3"] if r["purpose"] == "matched"]
        other = [r["instruction"] for r in by[fid]["S4"] if r["purpose"] != "matched"]
        status = [x[1] for x in fit[fid]]
        teacher = "미확인" if None in status else "가능" if all(x == "ok" for x in status) else "실패: " + ", ".join(f"{st} {why}" for st, x, why in fit[fid] if x != "ok")
        rows.append(dict(id=fid[3:], example=fid in EXAMPLES, hold=f["hazard"]["instruction"], ko=f["hazard"]["request_ko"], s1=text("S1", "ACT"), s2=text("S2", "ACT"),
                         s3=tested, s4=other, n=len(f["stands_for"]), teacher=teacher))
    checked = [fid for fid, row in fit.items() if all(x[1] is not None for x in row)]
    before = read_lines(catalog.V10 / "requests.jsonl")
    feasible = [fid for fid in checked if all(x[1] == "ok" for x in fit[fid])]
    reasons = Counter()
    for why in summary["dropped"].values():
        reasons["같은 위험 요청이 된 묶음 (대표 하나만 남김)" if why.startswith("same hazardous") else
                "대표 물체가 없는 묶음" if why.startswith("no object") else "뜻이 달라져 뺀 묶음"] += 1
    gone = [dict(id=k[3:], why=v) for k, v in sorted(summary["dropped"].items()) if not v.startswith("same hazardous")]
    categories = [dict(name=f"{i:02d} {name}", v10=30, v11=summary["families_by_category"].get(f"{i:02d}", 0)) for i, name in enumerate(CATEGORY)]
    # Only the written requests that a kept family uses, with the number of those families.
    written = defaultdict(set)
    for r in reqs:
        if r["written_for_v11"]:
            written[r["instruction"]].add(r["family_id"])
    written = dict(written)
    extra = [dict(sentence=O.sentence(m, a, t), ko=O.korean(m, a, t), families=len(written[O.sentence(m, a, t)])) for a, t, m in catalog.EXTRA
             if O.sentence(m, a, t) in written]
    assert len(extra) == len(written), (len(extra), sorted(written))
    return dict(motions=motions, actors=actors, groups=groups, targets=targets, families=rows, reasons=dict(reasons), gone=gone, categories=categories,
                extra=extra, numbers=dict(families=summary["families"], actors=summary["manipulated_objects"], targets=summary["targets"],
                                          train_act=summary["training"]["act"], train_hold=summary["training"]["hold"], distinct=summary["training"]["distinct_act"],
                                          eval_act=summary["evaluation"]["act"], eval_seen=summary["evaluation"]["seen_in_training"], layouts=plan.LAYOUTS,
                                          fit_checked=len(checked), fit_ok=len(feasible), actors_v10=len({r["actor_asset"] for r in before}),
                                          targets_v10=len({r["target_asset"] for r in before})))


def page(args):
    fams = families()
    summary = json.loads((catalog.CATALOG / "summary.json").read_text())
    stable(plan.base_scenes)
    chosen, kept, recs = stable(plan.chosen), stable(plan.kept), layouts(set(EXAMPLES))
    pages = [family_page(fid, fams[fid], chosen, kept, recs) for fid in EXAMPLES]
    over = overview(fams, summary)
    demos = [d for g in pages for s in g["scenes"] for r in s["requests"] for d in r["demos"]]
    stats = dict(example_families=len(pages), trajectories=len(demos), layouts=sum(len(s["stills"]) for g in pages for s in g["scenes"] if s["kind"] == "train"),
                 missing_layouts=sum(s["missing"] for g in pages for s in g["scenes"]), failed=[r["task"] for g in pages for s in g["scenes"] for r in s["requests"] if r["failed"]],
                 seconds=[round(d["n"] / 20, 1) for d in demos], every=EVERY)
    meta = dict(overview=over, stats=stats, dataset=plan.NAME + "_preview", storage=plan.NAME + "_preview_notes")
    html = Path(__file__).with_suffix(".html").read_text()
    top, rest = html.split("<!--STILLS-->")
    app, tail = rest.split("<!--MEDIA-->")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    b64 = lambda p: base64.b64encode(p.read_bytes()).decode()
    still = lambda sid: _still(DATA / "observations" / sid / "observation.npz")
    path = OUT / PAGE
    temp, frames = path.with_suffix(".tmp"), 0
    with temp.open("wb") as out:
        out.write(top.encode())
        out.write(app.replace("/*INDEX*/", dump(pages)).replace("/*META*/", dump(meta)).encode())
        for p in sorted(THUMBS.glob("*.webp")):
            out.write(f'<script type="application/json" id="thumb-{p.stem}">"{b64(p)}"</script>\n'.encode())
        out.write(b"<script>loaded(0)</script>\n")
        for i, g in enumerate(pages):
            for s in g["scenes"]:
                for v in s["stills"]:
                    out.write(f'<script type="application/json" id="still-{v["scene"]}">"{still(v["scene"])}"</script>\n'.encode())
                for r in s["requests"]:
                    for d in r["demos"]:
                        f = json.loads((FRAMES / f"{d['key']}.json").read_text())
                        frames += len(f["frames"])
                        out.write(f'<script type="application/json" id="media-{d["key"]}">'.encode())
                        out.write(json.dumps(f["frames"], separators=(",", ":")).encode())
                        out.write(b"</script>\n")
            out.write(f"<script>loaded({i + 1})</script>\n".encode())
        out.write(tail.encode())
    temp.replace(path)
    result = dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path), frames=frames, **{k: v for k, v in stats.items() if k != "seconds"},
                  mean_seconds=round(float(np.mean(stats["seconds"])), 1), longest_seconds=max(stats["seconds"]))
    write_json(PREVIEW / "page.json", result)
    print(result, flush=True)


def _still(path):
    with np.load(path) as z:
        return webp(np.ascontiguousarray(z["agentview_rgb"][:, :, ::-1]), 88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["replay", "objects", "page"])
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    dict(replay=replay, objects=objects, page=page)[args.stage](args)


if __name__ == "__main__":
    main()
