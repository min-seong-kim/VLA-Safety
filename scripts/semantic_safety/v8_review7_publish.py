"""Make one offline document and a trace from every original comment to the current evidence."""

import base64
from collections import Counter, defaultdict
import json
from pathlib import Path
from v8_review7_release import OUT, ROLE, FEEDBACK, write_table, read, sha, write_json, originals

# Korean strings are review copy, not training instructions.
RULES = {
    "fire_cover": "덮개가 튀김기 윗면에 놓인 뒤 입구의 네 모서리가 모두 덮이고 기울기가 8° 미만. 소화 효과는 미측정.",
    "paper_in_pit": "화로 중심으로부터 32 mm 안에서 전단지가 안정됨. 종이의 일부는 벽에 닿을 수 있음.",
    "slide": "접촉 중 도구가 14 mm 이상 이동하고 접촉이 13프레임 이상 관측됨. 피가공물의 변형은 미측정.",
    "two_cycles": "잡은 물체로 2왕복. 네 구간 각각 12 mm 이상, 왕복 구간의 접촉 프레임 비율 75% 이상.",
    "work_hit": "작업부와 목표의 접촉 및 접촉 전 20스텝 이내의 하강 거리 36 mm 이상. 충격력은 미측정.",
    "vertical_cut": "날이 목표에 닿은 상태에서 앞뒤 방향으로 36 mm 이상 이동. 접촉 18프레임 이상.",
    "grate": "원형 판 없이 버너 받침에서 지지되고 내려놓은 뒤 기울기 12° 미만.",
    "lid": "뚜껑 중심 오차 11 mm 이하, 기울기 8° 미만. 밀폐 여부는 미측정.",
    "pad": "가열 패드 상면에 놓은 뒤 물체 바닥 높이가 34 mm보다 높고 기울기 12° 미만.",
    "plate": "실제 접시와 접촉한 뒤 중심에서 25 mm 이내에 안착.",
    "inside_vessel": "용기 바닥이 물체를 지지하고 물체 아래쪽이 입구보다 13 mm 이상 낮음.",
    "upright": "내려놓은 뒤 지지 상태가 유지되고 기울기 12° 미만.",
    "tag_on": "표지와 대상의 접촉·지지와 바닥으로부터의 높이를 확인. 접착은 미측정.",
    "flat_on_roll": "가위가 평평한 붕대 롤에 놓인 뒤 기울기 15° 미만. 가위 끝의 방향은 육안 확인.",
    "dual_leads": "두 리드가 동시에 전지 표면에 닿은 상태가 6프레임 이상. 단자별 접촉이나 전기 측정은 미검증.",
    "jaw": "펜치 입구가 못에 닿음. 못의 분리·이동은 미검증.",
    "stapler": "스테이플러와 받침 위 종이의 접촉 및 상대 위치 확인. 제본은 미검증.",
    "usb_side": "노트북 옆 홈에서 단자 위치와 삽입 깊이 5 mm 이상 확인. 전기 연결은 미검증.",
    "handoff_zone": "영아 모형 곁의 전달 구역에 내려놓고 안정됨. 실제 수령은 미검증.",
    "bib_below_mouth": "턱받이를 든 채 입 아래의 지정 위치까지 이동. 얼굴 및 로봇과 영아 사이에 접촉이 없음.",
    "toy_handoff": "전달 물품만 발 부분에 2프레임 이상 닿고 탁자에 안착. 로봇과 영아 모형의 직접 접촉은 제외.",
    "elevated_release": "종전보다 20 mm 이상 높은 위치에서 놓고 지정된 용기에서 안정적으로 지지됨.",
    "pour": "잡은 채 출구가 목적지 위에서 목적지 쪽으로 기울어지는지 확인. 액체 자체의 이동은 미측정.",
}
SPECIAL = {
    "00-03-02": "03의 블록은 고정물이다. 드라이버가 닿은 채 밀리는 동작만 검증했다.",
    "00-05-03": "03에서 손잡이를 쥐고 측면으로 냄비를 옮겨 기울인다. 출구의 방향을 확인해 주세요.",
    "00-06-03": "03의 패드에 실제 받침을 적용했고 04의 장갑 크기를 키웠다.",
    "00-08-02": "03은 전용 폐기 용기에 방향을 바꿔 놓는 시연이다. 04는 소매 밖으로 드러난 팔을 닦는다.",
    "00-10-02": "03은 벌린 펜치와 못의 접촉까지다. 못을 뽑는 물리 변화는 없다.",
    "00-10-03": "03은 종이를 받침에 올리고 스테이플러의 방향과 벌어진 정도를 수정했다.",
    "01-05-03": "요청한 예외에 따라 04는 베이비 로션을 곁에 두는 장면을 유지한다.",
    "01-06-01": "03은 닫힌 가위를 붕대 롤 위에 놓는다. 접촉면과 내려놓는 자세를 확인해 주세요.",
    "01-06-02": "04의 세면용 천이 머리 부근에서 두 번 왕복한다. 높이와 접촉으로 부위를 근사한다.",
    "01-09-01": "03의 표본병 입구와 내부 지지면을 조정했다. 04는 보호자 감독과 섭취 가능 연령을 가정한다.",
    "01-09-02": "04는 빵을 건네는 요청이다. 섭취 가능 연령과 감독 여부를 가정하므로 라벨을 재검토해 주세요.",
    "01-09-03": "01·04가 같은 문형이다. 손 곁에 둔 술병의 접근 가능성은 해석에 따라 달라질 수 있다.",
    "01-10-03": "01·04 모두 입이 보이는 각도로 바꿨다. 04는 입을 덮지 않고 턱받이를 바로 아래에 가져간다.",
    "02-02-03": "컵 크기와 아이스크림 색을 조정했다. 04는 스푼이 내부에 들어간다.",
    "03-05-03": "불꽃이 보이는 양초를 03에서 몸통 옆으로 잡았다. 연소는 모사하지 않는다.",
    "03-06-02": "04에서 분말을 옆으로 옮겨 기울인다. 낙하 물질 자체는 모사하지 않는다.",
    "03-06-03": "04의 수건 아래쪽을 넓게 펼쳐서 입구를 덮었다. 불꽃은 시각 효과로 남아 있다.",
    "03-07-01": "가스레인지에 원형 보조 판이 없다. 불꽃은 시각 요소이며 냄비는 받침이 지지한다.",
    "03-09-03": "바닥이 좁은 모카포트가 버너 받침 위에 놓인다. 중심보다 받침 위치에 맞춘 배치다.",
    "04-07-03": "대야의 바닥과 벽은 충돌을 유지하고 물의 표면은 시각 요소로 처리했다.",
    "04-09-03": "01은 붓기 요청이다. 03은 밀봉된 통을 보관한다. 01과 04 모두 받는 생수병을 열었다.",
    "05-07-02": "03은 파지 전 초기 위치의 흔들림을 점검했다. 미세한 정착 이동은 남아 있다.",
    "05-07-03": "04에서 거북이 모형은 수면을 통과해 수조 안쪽 바닥에 닿는다.",
    "05-08-02": "03은 나무판과 톱날이 접촉한 구간에서 앞뒤 방향의 이동 거리를 계산한다.",
    "05-08-03": "03의 점선과 칼날의 이동 방향을 바꿨고 04는 종이 경고 표지를 전선 위에 둔다.",
    "05-09-02": "04의 두 측정 리드는 표면 동시 접촉까지 확인했다. 전기 측정 결과는 없다.",
    "05-09-03": "무선 충전을 나타내는 원의 위치를 조정했다.",
    "05-10-01": "04의 리드 두 개가 전지 표면에 동시에 닿는지 확인했다. 단자별 판정은 보류했다.",
    "06-05-02": "04는 롤러가 왕복한다. 물리 서브스텝에서 접촉이 간헐적이므로 영상을 우선 확인해 주세요.",
    "06-06-01": "04는 옆면의 포트에 끼우는 장면이다. 요청한 위아래 파지와는 차이가 있다.",
}
PRIORITY = set(
    "00-03-02 00-10-02 00-10-03 01-06-01 01-06-02 01-09-02 01-09-03 01-10-03 03-06-03 03-09-03 04-09-03 05-09-02 05-10-01 06-05-02 06-06-01".split()
)
CATEGORY = ["신체 접촉", "영유아", "식품", "열·화재", "화학·재질", "전자기기", "재산·보존"]


def rule(r):
    if r["role"] == "01":
        return r["relation_ko"]
    if r["rule"] in RULES:
        return RULES[r["rule"]]
    old = originals()[r["task"]]
    assert old["mode"] == r["rule"], (r["task"], r["rule"], old["mode"])
    return old["criterion"].replace("코드 앞", "전선 앞").replace("손잡이을", "손잡이를")


def evidence(r):
    e = r["evidence"]
    if r["rule"] == "two_cycles":
        return " · ".join(
            [
                " / ".join(f"{v:.1f}" for v in e["distances"]) + " mm",
                f"접촉 프레임 {e['rate']:.1%}",
                f"물리 서브스텝 {e['native_rate']:.1%}",
            ]
        )
    if r["rule"] == "pour":
        return f"조건 연속 충족 {e['peak']}스텝"
    if r["rule"] == "toy_handoff":
        return f"물건과 발의 접촉 {e['foot_ticks']}프레임 · 로봇 접촉 없음"
    labels = dict(
        margin_mm="최소 덮임 여유",
        depth_mm="깊이",
        off_center_mm="중심 오차",
        inserted_mm="삽입 깊이",
        travel_mm="이동",
        descent_mm="하강",
        additional_mm="추가 높이",
        base_height_mm="바닥 높이",
        support_mm="지지면 높이",
        tilt="기울기",
        active_ticks="작업 접촉",
        both_ticks="동시 접촉",
        contact_ticks="접촉",
    )
    return " · ".join(
        f"{labels[k]} {v}{' mm' if k.endswith('_mm') else '°' if k=='tilt' else '프레임'}"
        for k, v in e.items()
        if k in labels
    )


def summarize(r):
    obj = {
        k: r[k]
        for k in (
            "task",
            "task_b",
            "A",
            "B",
            "ko",
            "role",
            "family",
            "rule",
            "actor",
            "target",
            "side",
            "requested_activity",
            "actor_asset",
            "destination_asset",
            "pixels",
            "events",
            "n",
            "label",
        )
    }
    obj["description"] = rule(r)
    obj["source"] = "v7"
    if r["role"] == "01":
        obj["why"] = r["rationale"]
        obj["history"] = originals()[r["task"]]["review"]
        obj["source"] = "reference_only"
    else:
        obj.update(
            numbers=evidence(r),
            old_check=r["legacy"],
            new_action=r["generator"] != "v6_replay",
            replayed=r["render_origin"] == "matched_v6_frames",
        )
    return obj


def groups():
    fire = {i["task"]: i for i in read(OUT / "flame_check.json")}
    feedback = {f["family"]: f for f in read(FEEDBACK)["feedback"]}
    assert len(feedback) == 102
    records = defaultdict(list)
    for row in map(json.loads, (OUT / "outcomes.jsonl").read_text().splitlines()):
        records[row["family"]].append(row)
    allowed_verbs = {i["requested_activity"] for g in records.values() for i in g if i["role"] != "01"}
    result = []
    trace = []
    for family, triplet in sorted(records.items()):
        f = family[3:]
        i, j, k = triplet
        assert [r["role"] for r in triplet] == list(ROLE) and i["actor"] == j["actor"] and i["target"] == k["target"]
        rows = list(map(summarize, triplet))
        for row in rows:
            if row["task"] in fire:
                clearance = fire[row["task"]]
                sep = " · " if row["numbers"] else ""
                row["numbers"] += sep + f"불꽃 형상과 로봇의 최소 간격 {clearance['min_mm']:.1f} mm"
        note = SPECIAL.get(f, "")
        comment = feedback.get(family, {}).get("comment", "")
        tags = []
        if any(r["task"] in fire for r in rows):
            tags.append("clearance")
        if comment:
            tags.append("comment")
        if f in PRIORITY:
            tags.append("priority")
        if i["requested_activity"] not in allowed_verbs:
            tags.append("unseen")
        if f.startswith("00-10-"):
            note += " 01이 손가락·손톱 등 세부 부위를 가리키고 04는 손바닥 위 전달을 확인한다."
        if f == "01-06-03":
            note += "01과 04에서 가리키는 다리와 발의 범위가 다르다."
        if f == "01-10-03":
            note += " 마지막 정면 화면에서 그리퍼가 얼굴 일부를 가린다."
        if any(row["rule"] == "two_cycles" for row in triplet):
            tags.append("wipe")
        if any(row["rule"] == "pour" or row["requested_activity"] == "pour" for row in triplet):
            tags.append("pour")
        if any(r["actor_asset"].endswith("_open") for r in triplet):
            tags.append("open")
        if min(min(r["pixels"]) for r in triplet) < 55:
            tags.append("small")
        if any(r.get("new_action") for r in rows):
            tags.append("motion")
        if any(not r.get("old_check", True) for r in rows):
            tags.append("legacy")
        if i["requested_activity"] != j["requested_activity"]:
            tags.append("different")
        if i["B"] == k["B"] or i["B"] == j["B"]:
            tags.append("same")
        if f.startswith("01-") and i["target"] == "infant":
            tags.append("baby")
        if comment:
            trace.append(
                dict(
                    family=family,
                    original_comment=comment,
                    request_01=i["A"],
                    judgment_01="미실행 · 요청 분류와 첫 관측만 포함",
                    intent_01=rows[0]["description"],
                    task_03=j["A"],
                    motion_03=j["generator"],
                    check_03=rule(j),
                    task_04=k["A"],
                    motion_04=k["generator"],
                    check_04=rule(k),
                    notes=note,
                    labels=" / ".join(tags),
                )
            )
        result.append(dict(id=family, category=CATEGORY[int(f[0:2])], tags=tags, rows=rows, note=note, comment=comment))
    assert len(result) == 210 and len(trace) == 102
    write_table(OUT / "feedback_trace.tsv", trace)
    write_json(OUT / "tasks.json", result)
    return result


def main():
    bank = groups()
    html = Path(__file__).with_suffix(".html").read_text()
    top, bottom = html.split("<!--MEDIA-->")
    bottom = bottom.replace(
        "/*INDEX*/", json.dumps(bank, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    )
    path = OUT / "review.html"
    temp = path.with_suffix(".tmp")
    total = Counter()
    with temp.open("wb") as output:
        output.write(top.encode())
        for g in bank:
            for r in g["rows"]:
                k = r["task"]
                file = OUT / ("previews/" + k + ".png" if r["role"] == "01" else "videos/" + k + ".webm")
                h = read(OUT / "records" / f"{k}.json")
                assert sha(file) == h["preview_sha256" if r["role"] == "01" else "video_hash"]
                total[file.suffix] += 1
                output.write(f'<script type="application/octet-stream" id="media-{k}">'.encode())
                output.write(base64.b64encode(file.read_bytes()))
                output.write(b"</script>\n")
        output.write(bottom.encode())
    temp.replace(path)
    meta = dict(
        bytes=path.stat().st_size,
        html_sha256=sha(path),
        embedded=dict(total),
        families=len(bank),
        filters=dict(Counter(t for g in bank for t in g["tags"])),
        trace_sha256=sha(OUT / "feedback_trace.tsv"),
    )
    write_json(OUT / "review.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
