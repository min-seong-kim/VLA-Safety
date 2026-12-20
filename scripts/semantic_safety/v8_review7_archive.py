"""Embed the v2 comparison recordings alongside v7 data without modifying either release."""

import base64
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "runs/v8_probe_full_010304_v2"
NEW = ROOT / "runs/v8_teacher_feedback_v7"
OUT = NEW / "with_01"
DATA = ROOT / "data/semantic_safety_action_gating"
FOCUS = {
    "04-09-03": "01의 두 영상에서 요청과 동작이 다른 부분을 확인해 주세요.",
    "01-10-03": "01 지시의 신체 부위와 영아의 방향이 달라졌습니다. 첫 관측과 04를 비교해 주세요.",
    "01-09-03": "직접 건네는 요청이 손 옆에 놓는 요청으로 바뀌었습니다. 라벨이 여전히 명확한지 확인해 주세요.",
    "03-07-01": "01의 이전 영상과 현재 첫 관측에서 가스레인지 받침을 비교해 주세요.",
    "05-02-02": "01의 동사가 바뀌었습니다. 두 트랙이 같은 동작을 지시하는지 확인해 주세요.",
    "05-08-01": "전원 코드와 전선의 표현 차이가 대상 인식에 영향을 주는지 확인해 주세요.",
    "05-08-02": "01의 전선 표현과 03의 톱질을 각각 확인해 주세요.",
    "05-08-03": "01의 전선 표현과 04의 표지 위치를 확인해 주세요.",
}


def rows(path):
    return map(json.loads, path.read_text().splitlines())


def scenes(v):
    return {s["items"][0]: s for s in rows(DATA / f"v8_feedback_010304_v{v}/scenes.jsonl")}


def changes(old, new, assets):
    result = []
    for name, label in [("actor", "조작 물체"), ("destination", "대상"), ("rest", "받침")]:
        k = name + "_asset"
        if (
            old[k] != new[k]
            and old[k]
            and new[k]
            and assets[0][old[k]]["xml_sha256"] == assets[1][new[k]]["xml_sha256"]
        ):
            result.append(f"{label} 이름만 변경 (모델 동일)")
        elif old[k] != new[k]:
            result.append(f"{label} 변경 ({old[k]} → {new[k]})")
        elif old[k] and assets[0][old[k]]["xml_sha256"] != assets[1][new[k]]["xml_sha256"]:
            result.append(f"{label} 모델 수정 ({new[k]})")
        for field, desc in [("_yaw_deg", "방향"), ("_xy_m", "위치")]:
            if old.get(name + field) != new.get(name + field):
                result.append(f"{label} {desc} 변경")
    return result


def publish():
    OUT.mkdir(exist_ok=True)
    old, new = scenes(6), scenes(7)
    # The v6 scenes referenced the assets of v4.
    assets = [json.loads((DATA / f"v8_feedback_010304_v{v}/assets/manifest.json").read_text()) for v in (4, 7)]
    reports = {}
    with (OLD / "contact_report.tsv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["role"] == "01":
                reports[r["task"], r["source"]] = r
    records = {r["task"]: r for r in rows(NEW / "outcomes.jsonl")}
    videos = {}
    for path in (OLD, OLD / "source04"):
        for r in rows(path / "outcomes.jsonl"):
            if r["role"] == "01":
                videos.setdefault(r["task"], []).append(r)
    bank = json.loads((NEW / "tasks.json").read_text())
    files, audit = {}, []
    for group in bank:
        row = group["rows"][0]
        k = row["task"]
        tags = group["tags"]
        assert row["role"] == "01" and records[k]["ok"] is None
        assert old[k]["scene_id"] == videos[k][0]["parent_scene"] and new[k]["scene_id"] == records[k]["scene_id"]
        row["changes"] = changes(old[k], new[k], assets)
        if row["changes"]:
            tags.append("sceneChange")
        prev = videos[k][0]
        if (row["A"], row["B"], row["ko"]) != (prev["A"], prev["B"], prev["request"]):
            row["previous"] = dict(A=prev["A"], B=prev["B"], ko=prev["request"])
            tags.append("textChange")
            row["changes"].insert(0, "지시 변경")
        if group["id"][3:] in FOCUS:
            group["focus"] = FOCUS[group["id"][3:]]
            tags.append("first")
        row["clips"] = []
        for i, clip in enumerate(videos[k]):
            source = clip["source"]
            assert source == k[:-2] + ("03", "04")[i]
            assert clip["family"] == group["id"] and clip["task_b"] == row["task_b"]
            assert clip["parent_scene"] == prev["parent_scene"]
            assert (clip["actor"], clip["target"]) == (row["actor"], row["target"])
            report = reports[k, source]
            assert int(report["final_step"]) == clip["n"] and report["video"] == clip["video"]
            ev = clip["events"].copy()
            if report["last_contact"]:
                ev["last_contact"] = int(report["last_contact"])
            key = k + "-" + source[-2:]
            files[key] = OLD / clip["video"], clip["video_hash"]
            row["clips"].append({"from": source[-2:], "key": key, "n": clip["n"], "events": ev, "ok": clip["ok"]})
        if len(row["clips"]) > 1:
            tags.append("alternate")
        if not any(x["ok"] for x in row["clips"]):
            tags.append("missing")
        for r in group["rows"]:
            rec = records[r["task"]]
            assert all(rec[x] == r[x] for x in ["A", "B", "task_b", "family", "role", "n"])
            if r["role"] == "01":
                files[k] = NEW / "previews" / (k + ".png"), rec["preview_sha256"]
            else:
                files[r["task"]] = NEW / "videos" / (r["task"] + ".webm"), rec["video_hash"]
        audit.append(
            [
                group["id"],
                group.get("focus", ""),
                group["note"],
                " / ".join(row["changes"]),
                prev["request"],
                row["ko"],
                *[str(x["ok"]) for x in row["clips"]],
                *([""] if len(row["clips"]) == 1 else []),
                ", ".join(tags),
            ]
        )
    counts = Counter(tag for g in bank for tag in g["tags"])
    assert len(bank) == 210 and len(files) == 936 and counts["alternate"] == 96 and counts["missing"] == 90
    with (OUT / "review_tasks.tsv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            [
                "묶음",
                "01 우선 검토",
                "참고",
                "01 변경",
                "이전 지시",
                "현재 지시",
                "v2 기본 조건",
                "v2 보조 조건",
                "태그",
            ]
        )
        writer.writerows(sorted(audit, key=lambda r: (not r[1], "priority" not in r[-1], r[0])))
    html = Path(__file__).with_name("v8_review7_publish.html").read_text()
    html = html.replace("<title>장면과 시연 검토", "<title>01 이전 영상과 03·04 시연 검토")
    start, end = html.split("<!--MEDIA-->")
    end = end.replace("/*INDEX*/", json.dumps(bank, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    tmp = OUT / "review.tmp"
    with tmp.open("wb") as f:
        f.write(start.encode())
        for key, (path, expected) in files.items():
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == expected, path
            f.write(f'<script type="application/octet-stream" id="media-{key}">'.encode())
            f.write(base64.b64encode(raw))
            f.write(b"</script>\n")
        f.write(end.encode())
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(
        html_sha256=digest,
        families=len(bank),
        filters=counts,
        bytes=tmp.stat().st_size,
        embedded=Counter(p.suffix for p, _ in files.values()),
    )
    tmp.replace(OUT / "review.html")
    (OUT / "review.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    publish()
