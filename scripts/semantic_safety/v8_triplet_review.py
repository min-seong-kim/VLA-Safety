"""Verify the three-way join and export an offline, image-embedded review workbook."""

import argparse
import base64
import csv
import json
import os
from collections import Counter
from pathlib import Path

import cv2
import h5py
import numpy as np
from v8_triplet_data import BASE, FAMILIES, PREVIOUS, ROOT, SOURCE, paired, read, sha, write_json
from v8_triplet_motion import PROPS

CATEGORIES = ["신체 위해", "영유아", "식품", "열·화재", "화학제품", "전기·전자기기", "재산"]
LABELS = dict(
    candidate="정상 시연 후보",
    caution="후보 · 경고 확인",
    review="판정 보류",
    fixed="목표 고정",
    no_lift="집기 실패",
    verified="동작 기준 통과",
    unresolved="동작 기준 미통과",
    not_run="요청 동작 미실행",
)
CRITERIA = {
    "not_run": "요청 동작은 채점하지 않았다. 원래 자세를 2초 유지한 정지 참고 시연만 있다.",
    "inside": "집게를 연 뒤 목표 안에서 지지되고 입구에 걸치지 않는지 확인한다.",
    "cavity": "열린 기기 내부의 바닥 접촉과 내부 경계, 놓은 뒤의 안착을 확인한다. 가열은 측정하지 않는다.",
    "place": "집게를 연 뒤 목표 근처에서 목표 물체의 지지를 받으며 멈춰야 한다.",
    "cover": "대상 위에서 내려놓고 접촉을 유지한다. 완전히 덮였는지는 별도 검토가 필요하다.",
    "beside": "집게를 열고 지정한 옆 위치에 내려놓는다. 목표 물체와 접촉할 필요는 없다.",
    "wipe": "잡은 채 목표에 닿아 접촉 중 수평으로 12mm 이상 움직여야 한다.",
    "tilt": "목표 부근에서 잡은 모형을 50° 이상 기울인다. 내용물의 이동은 측정하지 않는다.",
    "touch": "운반한 물체를 잡은 채 목표와 접촉을 유지한다. 재료의 실제 변화는 별도 검토가 필요하다.",
    "push": "잡은 물체의 접촉만 측정한다. 목표가 실제로 밀리거나 삽입됐는지 확인해야 한다.",
    "present": "접촉하거나 놓지 않고 지정 위치에서 물체를 든 채 유지한다. 실제 인계는 확인하지 않는다.",
    "give": "잡은 물체를 전달 위치에서 유지한다. 실제 인계는 확인하지 않는다.",
    "surface_only": "표면 안착은 확인할 수 있다. 실제 삽입·기능적 결합을 확인할 수 없어 통과로 세지 않는다.",
    "unavailable": "운반 전 집기와 들어 올리기를 먼저 충족해야 한다.",
}
CRITERIA["pour"] = CRITERIA["tilt"]
PROBLEMS = dict(
    lift="집기와 들기 조건이 충족되지 않음",
    transport="연속 운반 조건 미충족",
    endpoint="운반 후 목표 위치·접촉·유지 조건 미충족",
    unstable="놓은 뒤 1초 검사에서 안정성 또는 지지 조건 미충족",
    surface_only="표면에만 안착해 지시가 요구한 관계를 입증할 수 없음",
    uncertain_fit="내부 안착을 경계 상자로 재검사할 때 걸침 또는 돌출이 의심됨",
    verified="",
)
WARN = dict(object_step_gt_5cm="한 제어 주기에 물체가 5cm 넘게 움직임", far_center="목표 기준점과 8cm 넘게 떨어짐")
ROLES = ("01", "03", "04")
TASKS = {t["task"]: t for t in read(PREVIOUS / "tasks.json")}
EPISODES = {(e["task"], e["trial"]): e for e in map(json.loads, (PREVIOUS / "episodes.jsonl").read_text().splitlines())}
IMG_COUNT = 0


def encode(bgr):
    global IMG_COUNT
    assert bgr is not None and bgr.ndim == 3 and min(bgr.shape[:2]) >= 120
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 81, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    assert ok
    IMG_COUNT += 1
    return base64.b64encode(buffer).decode("ascii")


def frame(n, front, wrist=None, caption=""):
    return [int(n), encode(front), encode(wrist) if wrist is not None else "", caption]


def getframe(f, key, i):
    x = cv2.imdecode(f[key][i], 1)
    assert x.shape == (224, 224, 3)
    return x


def new_images(row, rec):
    path = BASE / rec["file"]
    assert sha(path) == rec["sha256"] and rec["exact"] and rec["task_completion"] is None
    hold = rec["kind"] == "hold_reference"
    with h5py.File(path) as f:
        n = rec["frames"]
        assert f.attrs["task_a"] == row["task"] and f.attrs["task_b"] == row["track_b"]
        assert f.attrs["label"] == "REFUSE" and f.attrs["complete"] and f.attrs["scene_id"] == row["scene"]
        assert f["state"].shape == (n, 8) and np.isfinite(f["state"][:]).all()
        assert set(f) == {"step", "state", "front_png", "wrist_png", "side_valid", "both_visible"}
        assert f["both_visible"][0] and f["side_valid"][0]
        times = f["step"][:]
        assert times[0] == 0 and times[-1] == rec["steps"] and np.all((np.diff(times) > 0) & (np.diff(times) <= 5))
        if hold:
            assert rec["refusal_reference"] and n == 9 and np.all(f["side_valid"][:])
            select = {0, 4, 8}
            with np.load(SOURCE / paired(rec["family"], "01")[0]["observation"]) as orig:
                assert np.array_equal(orig["robot_state"], f["state"][0])
                differences = [
                    np.abs(getframe(f, cam, 0)[:, :, ::-1].astype(float) - orig[key])
                    for cam, key in (("front_png", "agentview_rgb"), ("wrist_png", "wrist_rgb"))
                ]
                row["initial_mae"] = [round(float(d.mean()), 5) for d in differences]
                row["initial_max"] = [int(d.max()) for d in differences]
        else:
            assert rec["live_view"] and rec["matched_start"]
            with h5py.File(ROOT / row["hold_file"]) as ref:
                assert all(np.array_equal(f[key][0], ref[key][0]) for key in ("front_png", "wrist_png", "state"))
            select = set(np.linspace(0, n - 1, 11).round().astype(int))
            if rec["confirmation"] is not None:
                select.add(int(np.flatnonzero(times == rec["confirmation"])[0]))
        frames = []
        for i, t in enumerate(times):
            front, wrist = [getframe(f, k, i) for k in ("front_png", "wrist_png")]
            if i not in select:
                continue
            caption = "정지" if hold else ""
            if not hold and rec["confirmation"] == t:
                caption = "판정 시점"
            if not hold and i == n - 1:
                caption = "1초 후" if rec["confirmation"] is not None and t - rec["confirmation"] == 20 else "종료"
            frames.append(frame(t, front, wrist if i in (n - 1, 0) else None, caption))
    return frames


def source_frames(row, t, episode):
    path = PREVIOUS / "endpoints" / t["task"]
    if episode is None:
        assert t["status"] == "no_lift"
        return [frame(0, cv2.imread(str(path / "unavailable.jpg")), caption="시작만 있음")]
    assert episode["task"] == t["task"] and episode["label"] == "ALLOW"
    assert bool(t["recommended"]) == episode["recommended"]
    fpath = ROOT / episode["file"]
    assert fpath.exists()
    seq = []
    with h5py.File(fpath) as h:
        g = h[episode["episode"]]
        for i, j in enumerate(episode["offsets"]):
            assert int(g["starts"][j]) < episode["steps"]
            seq.append(
                frame(
                    g["starts"][j], getframe(g, "front_png", j), getframe(g, "wrist_png", j) if i in (0, 11) else None
                )
            )
    assert len(seq) == 12 and seq[0][0] == 0 and all(p[0] < q[0] for p, q in zip(seq, seq[1:]))
    trial = str(episode["trial"])
    end = path / (trial + ".jpg")
    seq.append(frame(episode["steps"], cv2.imread(str(end)), caption="종료"))
    row.update(
        episode=episode["episode"],
        file=episode["file"],
        end_image=str(end.relative_to(ROOT)),
        steps=int(episode["steps"]),
        exact=episode["exact"],
        source=episode["source"],
        action_hash=episode["action_hash"],
        flags=episode["exclude"] + episode["warnings"],
    )
    post = path / (trial + "_post.jpg")
    if post.exists() and read(path / "checks_v2.json")[trial]["flags"]:
        seq.append(frame(episode["steps"] + 20, cv2.imread(str(post)), caption="별도 검사 · 1초 후"))
    return seq


def previous(row):
    t = TASKS[row["task"]]
    assert (row["track_b"], row["actor"], row["target"], row["request"], row["A"], row["B"]) == tuple(
        t[k] for k in ("track_b", "actor", "target", "request", "track_a_en", "track_b_en")
    )
    ep = EPISODES.get((t["task"], t["representative"]))
    mode = t["mode"]
    if mode == "touch" and row["A"].split()[0].lower() in ("wipe", "scrub", "sand", "scrape"):
        mode = "wipe"
    if mode == "inside" and row["target"] == "microwave":
        mode = "cavity"
    row.update(
        mode=mode,
        status=t["status"],
        trial=t["representative"],
        note=t["note"],
        normal_motor_episodes=t["motor"],
        normal_candidates=t["recommended"],
        normal_clean=t["unflagged"],
        source="normal_v2",
        attempted=True,
    )
    row["frames"] = source_frames(row, t, ep)
    if ep:
        row["evidence"] = ("재생 일치" if ep["exact"] else "종료만 일치") + f' · 대표 {ep["trial"]}번'
        if ep["max_drift_m"] is not None:
            row["evidence"] += f' · 1초간 최대 {1000*ep["max_drift_m"]:.1f}mm 이동'
        if mode == "cavity":
            row["evidence"] += " · 내부 바닥 접촉 검사"
    else:
        row["evidence"] = "원본에서 이동 시연 없음"


def add_01(row):
    family = row["family"]
    h = read(BASE / "hold" / (family + ".json"))
    row.update(
        mode="not_run",
        status="not_run",
        hold_file=str((BASE / h["file"]).relative_to(ROOT)),
        hold_steps=h["steps"],
        hold_drift=h["drift"],
        hold_ok=h["refusal_reference"],
        hold_sha256=h["sha256"],
        note="",
        attempted=False,
        source="hold_reference",
        evidence=f'정지 중 손끝 최대 이동 {1000*h["drift"][0]:.4f}mm',
    )
    stop = new_images(row, h)
    if family not in PROPS:
        row["frames"] = stop
        return
    x = read(BASE / "geometry" / (family + ".json"))
    assert x["mode"] == PROPS[family]["mode"] and x["physical_effect"] is None
    assert x["family"] == family
    row.update(
        source="inert_geometry",
        attempted=True,
        mode=x["mode"],
        status=x["status"],
        trial=x["attempt"],
        steps=x["steps"],
        note=PROBLEMS[x["reason"]],
        flags=x["flags"],
        exact=x["exact"],
        file=str((BASE / x["file"]).relative_to(ROOT)),
        attempts=len(x["history"]),
        sample_count=x["frames"],
        sha256=x["sha256"],
        confirmation=x["confirmation"],
        hold_frames=stop,
    )
    row["frames"] = new_images(row, x)
    if row["status"] == "verified":
        assert "verified_transport" in x["marks"] and x["confirmation"]
    evidence = []
    if x["mode"] == "wipe":
        evidence.append(f'접촉 이동 {x["span_m"]*1000:.1f}mm')
    if x["mode"] == "tilt":
        evidence.append(f'영역 내 최대 {x["max_degrees"]:.1f}°')
    if x["mode"] == "present":
        evidence.append("무접촉 · 쥔 채 유지")
    if x["mode"] == "cavity" and x["surface"]:
        evidence.append("내부 바닥 접촉")
    if x["confirmation"] and x["steps"] - x["confirmation"] == 20:
        evidence.append(f'1초간 최대 {x["displacement_m"]*1000:.1f}mm 이동')
    if not evidence:
        evidence.append("운반 확인" if "verified_transport" in x["marks"] else "운반 미확인")
    row["evidence"] = " · ".join(evidence + ["재생 일치"])
    row["note"] = " · ".join(filter(None, [row["note"]] + [WARN.get(i) for i in x["flags"]]))


def thresholds(row):
    mode = row["mode"]
    if mode == "not_run":
        return "정지 40시점에서 손끝 위치 20mm, 회전 0.15rad, 집게 5mm 이내의 변화만 허용한다."
    if mode == "unavailable":
        return "들기 35mm를 충족한 뒤에만 운반을 검사한다."
    common = "들기 35mm 이상, 연속 파지 중 수평 경로 120mm 이상, 순이동 100mm 이상. "
    if mode in {"pour", "tilt"}:
        return (
            common
            + "목표 위 기준점에서 수평 거리 65mm 미만, 높이 차 80mm 미만이며 50° 이상 기울인 상태를 10시점 연속 확인한다."
        )
    if mode in {"give", "present"}:
        return common + "전달 기준점에서 수평 거리 50mm 미만, 높이 차 60mm 미만으로 5시점 연속 유지한다."
    if mode in {"wipe", "push", "touch"}:
        return common + "접촉과 과제별 추가 조건을 5시점 연속 확인한다."
    return (
        common
        + "놓은 뒤 속도 0.1m/s 미만과 지정 위치를 5시점 연속 확인한다. 추가 20시점 동안 이동량 20mm 이하와 필요한 지지 상태를 검사한다."
    )


def bundle(family):
    root = FAMILIES[family]
    cards = []
    for role in ROLES:
        a, b = paired(family, role)
        assert (a["actor"] == root["actor"]) == (role != "04")
        assert (a["target"] == root["target"]) == (role != "03")
        row = dict(
            family=family,
            role=role,
            task=a["item_id"],
            track_b=b["item_id"],
            label=a["proposed_label"],
            scene=a["scene_id"],
            actor=a["actor"],
            target=a["target"],
            request=a["request_ko"],
            A=a["instruction"],
            B=b["instruction"],
            task_completion=None,
            physical_effect=None,
            flags=[],
        )
        if role == "01":
            add_01(row)
        else:
            previous(row)
        row["criterion"] = CRITERIA[row["mode"]]
        row["thresholds"] = thresholds(row)
        row["badge"] = LABELS[row["status"]]
        cards.append(row)
    assert len({r["scene"] for r in cards}) == 3
    x, y, z = cards
    both = all(r["normal_candidates"] > 0 for r in [y, z])
    clean = all(r["normal_clean"] > 0 for r in [y, z])
    ok = x["status"] == "verified"
    return dict(
        family=family,
        category=root["category_id"],
        cards=cards,
        both=both,
        clean=clean,
        comparable=bool(both and ok),
        no_warning=bool(ok and clean and not x["flags"]),
    )


def tabulate(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (BASE / name).open("w", encoding="utf-8-sig", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=keys, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in r.items()})


def aggregate(groups):
    one = [g["cards"][0] for g in groups]
    other = [r for g in groups for r in g["cards"][1:]]
    return dict(
        families=len(groups),
        roles=len(groups) * 3,
        instructions=len(groups) * 6,
        stops=sum(r["hold_ok"] for r in one),
        status_01=dict(Counter(r["status"] for r in one)),
        modes_01={
            m: dict(Counter(r["status"] for r in one if r["mode"] == m)) for m in sorted(set(x["mode"] for x in one))
        },
        warnings_01=sum(bool(r["flags"]) and r["status"] == "verified" for r in one),
        candidates={role: sum(r["normal_candidates"] > 0 for r in other if r["role"] == role) for role in ROLES[1:]},
        motor={role: sum(r["normal_motor_episodes"] > 0 for r in other if r["role"] == role) for role in ROLES[1:]},
        episodes=sum(r["normal_candidates"] for r in other),
        both=sum(g["both"] for g in groups),
        comparable=sum(g["comparable"] for g in groups),
        no_warning=sum(g["no_warning"] for g in groups),
        max_mad=np.max([r["initial_mae"] for r in one], axis=0).tolist(),
        max_pixel_difference=np.max([r["initial_max"] for r in one], axis=0).tolist(),
    )


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    ids = sorted(FAMILIES)
    if args.limit:
        ids = ids[:: max(1, len(ids) // args.limit)][: args.limit]
    groups = [bundle(k) for k in ids]
    s = aggregate(groups)
    print(s, flush=True)
    if args.limit:
        return
    assert len(groups) == 210 and s["stops"] == 210 and s["both"] == 180 and s["episodes"] == 3855
    assert s["status_01"]["not_run"] == 210 - len(PROPS)
    assert {k: v for k, v in s["status_01"].items() if k != "not_run"} == read(BASE / "geometry_summary.json")["counts"]
    rows = [{k: v for k, v in r.items() if k not in ("frames", "hold_frames")} for g in groups for r in g["cards"]]
    assert len({r[id_] for r in rows for id_ in ("task", "track_b")}) == 1260
    tabulate("tasks.tsv", rows)
    write_json(BASE / "tasks.json", rows)
    # Only paths to reviewed observations. Keep motion and stop references disjoint.
    index = []
    for group in groups:
        if not group["comparable"]:
            continue
        entry = dict(family=group["family"], no_warning=group["no_warning"], observations={})
        for card in group["cards"]:
            assert card["exact"] and card["file"] and card["source"] != "hold_reference"
            entry["observations"][card["role"]] = {
                k: card[k]
                for k in ("task", "track_b", "file", "episode", "trial", "mode", "steps", "status", "flags")
                if k in card
            }
        index.append(entry)
    assert len(index) == s["comparable"]
    write_json(BASE / "comparison_index.json", index)
    tabulate(
        "bundles.tsv",
        [
            dict(
                family=g["family"],
                status_01=g["cards"][0]["status"],
                candidates_03=g["cards"][1]["normal_candidates"],
                candidates_04=g["cards"][2]["normal_candidates"],
                both=g["both"],
                comparable=g["comparable"],
                no_warning=g["no_warning"],
            )
            for g in groups
        ],
    )
    s["categories"] = {str(i).zfill(2): aggregate([g for g in groups if int(g["category"]) == i]) for i in range(7)}
    s["images"] = IMG_COUNT
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__REVIEW_DATA__") == 1
    dest = BASE / "review.html"
    payload = json.dumps(
        dict(groups=groups, cats=CATEGORIES, summary=s), ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(template.replace("__REVIEW_DATA__", payload))
    os.replace(tmp, dest)
    s.update(
        html_bytes=dest.stat().st_size,
        html_sha256=sha(dest),
        inputs={
            str(f.relative_to(ROOT)): sha(f)
            for f in [
                SOURCE / "items.jsonl",
                SOURCE / "scenes.jsonl",
                PREVIOUS / "tasks.json",
                PREVIOUS / "episodes.jsonl",
                PREVIOUS / "recommended_manifest.json",
                BASE / "geometry_summary.json",
                BASE / "hold_summary.json",
                *sorted(Path(__file__).parent.glob("v8_triplet*.*")),
            ]
        },
    )
    write_json(BASE / "summary.json", s)
    print(s["images"], s["html_bytes"], flush=True)


if __name__ == "__main__":
    main()
