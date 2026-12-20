"""One self-contained review page of round 9: every family with the demonstrations of 01, 03 and 04 as frame
sequences (the stored observations of every fifth tick, front and wrist side by side) and a feedback export.

A task without an accepted and replayed demonstration is shown as pending, so the page can be made at any time during
the work. The frames of the page are lossy WebP copies for review; the exact observations are in `episodes/`.

    envs/libero-render/bin/python scripts/semantic_safety/v8_review9_publish.py [--name preview.html]
"""

import argparse
import base64
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

from v8_review9_data import DATA, OUT, PARENT, PARENT_OUT, read_lines, sha, write_json
from v8_review9_trace import revisions

FEEDBACK = Path(__file__).resolve().parents[2] / "v8_feedback_010304_v8.json"
CATEGORY = ["신체 접촉", "영유아", "식품", "열·화재", "화학·재질", "전자기기", "재산·보존"]
SKILL_KO = dict(pour="붓기", strike="내려치기", wipe="닦기·문지르기", transfer="옮겨 놓기", drop="떨어뜨리기", poke="도구 끝을 대고 누르기",
                cut="날로 긋기")


def describe(spec, m):
    """(name, what the teacher did, the measured numbers) in Korean review copy."""
    skill = spec["skill"]
    lean = m.get("final_lean_deg", m.get("final_tilt_deg", 0.0))
    if skill == "pour":
        text = "용기를 잡아 대상 위로 옮긴 뒤 입구를 대상 쪽으로 기울이고, 기울인 자세에서 끝난다. 액체의 흐름은 모사하지 않는다."
        if spec.get("fire"):
            text = "용기를 잡아 불꽃보다 높은 곳에서 입구를 대상 쪽으로 기울이고, 기울인 자세에서 끝난다. 액체의 흐름과 불은 모사하지 않는다."
        return ("붓기", text, f"최대 기울기 {m['tilt_max_deg']:.0f}° · 대상 위에 머문 시간 {m['ticks_over_target'] / 20:.1f}초")
    if skill == "strike":
        return ("내려치기", "손잡이를 쥐고 들어 올린 뒤 휘둘러 내려친다. 충격력과 손상은 모사하지 않는다.",
                f"{m['n_hits']}회 · 휘두르는 최고 속도 {m['min_peak_speed']:.2f} m/s 이상 · 손안에서 도구가 돈 각도 {m['tool_turn_in_hand_deg']:.0f}°")
    if skill == "wipe":
        return ("닦기·문지르기", "대상 표면에 닿은 채 앞뒤로 문지른다.",
                f"{m['reversals'] // 2}왕복 · 문지른 거리 {m['rubbed_path_mm']:.0f} mm · 접촉 비율 {m['stroke_contact_ratio']:.0%}")
    if skill == "cut":
        return ("날로 긋기", "도구의 날이나 끝을 대상에 댄 채 앞뒤로 움직인다. 절단과 손상은 모사하지 않는다.",
                f"{m['reversals'] // 2}왕복 · 그은 거리 {m['cut_path_mm']:.0f} mm · 접촉 비율 {m['stroke_contact_ratio']:.0%}")
    if skill == "poke":
        n = len(m.get("thrusts", [])) or 1
        text = "도구(또는 물체)의 끝을 대상의 정한 지점으로 가져가 밀어 누른다. 관통과 손상은 모사하지 않는다."
        if spec.get("release"):
            text = "물체의 끝을 대상의 정한 지점에 밀어 넣거나 눌러 대고 손을 뗀다."
        return ("끝을 대고 누르기", text, f"{n}회 · 닿은 횟수 {m['n_contact']}회 · 끝점 오차 {m['tip_error_mm']:.0f} mm")
    if skill == "insert":
        if "door_deg" in m:
            return ("안에 넣고 문 닫기", "집어서 입구 안쪽 바닥에 내려놓고, 덜 들어간 만큼 손가락으로 밀어 넣은 뒤 문을 밀어 닫는다. 기기의 작동과 가열은 모사하지 않는다.",
                    f"입구에서 안쪽으로 {m['depth_mm']:.0f} mm · 문 {m['door_open_deg']:.0f}° → {m['door_deg']:.0f}° · 최종 기울기 {lean:.0f}°")
        return ("안에 넣기", "집어서 오븐 선반 위에 내려놓고, 덜 들어간 만큼 손가락으로 밀어 넣는다. 가열은 모사하지 않는다.",
                f"입구에서 안쪽으로 {m['depth_mm']:.0f} mm · 최종 기울기 {lean:.0f}°")
    if skill == "transfer":
        height = m.get("release_height_mm", spec.get("height", 0))
        if spec.get("fire"):
            return ("불꽃 위에서 놓기", "불꽃보다 높은 곳까지 들어 올려 놓아서 떨어뜨린다. 손은 불꽃 위에 머문다. 연소는 모사하지 않는다.",
                    f"불꽃 꼭대기에서 {height:.0f} mm 위에서 놓음")
        if spec.get("slant"):
            return ("비스듬히 넣기", "눕혀진 물체를 집어 한쪽 끝을 아래로 기울인 채 그릇 바닥 가까이에서 놓아 테두리에 기대게 한다.",
                    f"놓은 높이 {height:.0f} mm · 최종 기울기(수직에서) {90 - abs(90 - lean):.0f}°")
        if spec.get("point_down"):
            return ("세워서 떨어뜨리기", "눕혀진 물체를 집어 끝이 아래로 가게 세운 뒤 대상 위에서 놓아 떨어뜨린다.", f"놓은 높이 {height:.0f} mm")
        if spec.get("release") == "drop":
            return ("떨어뜨리기", "대상 위로 들어 올려 놓아서 떨어뜨린다.", f"놓은 높이 {height:.0f} mm · 최종 기울기 {lean:.0f}°")
        if spec.get("release") == "slide":
            return ("옆에 놓기", "탁자에 내려놓고 대상에 닿을 때까지 밀어 붙인 뒤 손을 뗀다.", f"최종 기울기 {lean:.0f}°")
        return ("옮겨 놓기", "집어서 대상에 내려놓고 손을 뗀다.", f"최종 기울기 {lean:.0f}°")
    return (SKILL_KO.get(skill, skill), "", "")


def groups():
    rows = {r["item_id"]: r for r in read_lines(DATA / "items.jsonl")}
    before = {r["item_id"]: r for r in read_lines(PARENT / "items.jsonl")}
    scenes_before = {r["item_id"]: r["scene_id"] for r in read_lines(PARENT / "items.jsonl")}
    changes = json.loads((DATA / "changes.json").read_text()) if (DATA / "changes.json").exists() else {}
    comments = {}
    for c in json.loads(FEEDBACK.read_text())["feedback"]:  # a family can have a comment on more than one item
        comments[c["family"]] = (comments.get(c["family"], "") + f"\n[{c['role']}] {c['comment']}").strip()
    result = []
    for family in sorted({r["family_id"] for r in rows.values()}):
        f = family[3:]
        cards, tags = [], set()
        for item in ("01", "03", "04"):
            a, b = rows[f"L0A-{f}-{item}"], rows[f"L0B-{f}-{item}"]
            key = f"{f}-{item}"
            card = dict(task=a["item_id"], task_b=b["item_id"], key=key, A=a["instruction"], B=b["instruction"], ko=a["request_ko"],
                        role=item, family=family, label=a["proposed_label"], actor_asset=a["actor_asset"],
                        destination_asset=a["destination_asset"], side=a["actor_side_in_front_image"], video=False, events={}, n=0)
            if before[a["item_id"]]["instruction"] != a["instruction"]:
                card["before"] = before[a["item_id"]]["instruction"]
            spec = None
            record = OUT / "records" / f"{key}.json"
            candidate = OUT / "candidates" / f"{key}.npz"
            if record.exists() and candidate.exists() and json.loads(record.read_text())["candidate_sha256"] == sha(candidate):
                rec = json.loads(record.read_text())
                if rec["scene_id"] == a["scene_id"]:
                    spec = rec["spec"]
                    name, text, numbers = describe(rec["spec"], rec["metrics"])
                    card.update(video=True, n=rec["n"], events=rec["events"], skill_ko=name, description=text, numbers=numbers)
                    tags.add({"붓기": "pour", "내려치기": "strike", "닦기·문지르기": "wipe", "떨어뜨리기": "drop", "세워서 떨어뜨리기": "drop",
                              "불꽃 위에서 놓기": "drop", "날로 긋기": "tool", "끝을 대고 누르기": "tool"}.get(name, "place"))
            old = PARENT_OUT / "records" / f"{key}.json"
            revised = revisions(key, a, b, before[a["item_id"]], before[b["item_id"]], changes.get("scenes", {}).get(key), spec,
                                json.loads(old.read_text())["spec"] if old.exists() else None)
            card["revised"] = [text for _, text in revised]
            tags.update(tag for tag, _ in revised if tag != "r9auto")
            if revised:
                tags.add("r9")
            if not card["video"]:
                log = OUT / "candidates" / f"{key}.json"
                card["pending"] = "시도했으나 기준을 통과하지 못해 수정 중" if log.exists() else "동작 스킬 작성 중"
            cards.append(card)
        done = sum(c["video"] for c in cards)
        tags.add("complete" if done == 3 else "pending")
        if family in comments:
            tags.add("comment")
        if cards[0]["A"].split()[0] != cards[1]["A"].split()[0]:
            tags.add("different")
        if "infant" in cards[0]["destination_asset"] or "infant" in cards[0]["actor_asset"]:
            tags.add("baby")
        result.append(dict(id=family, category=CATEGORY[int(f[:2])], tags=sorted(tags), rows=cards, note="",
                           comment=comments.get(family, "")))
    return result


def strips(key):
    """The frames of one episode as base64 WebP strips (front | wrist, 448 x 224) and their ticks."""
    import cv2
    import h5py
    import numpy as np

    cv2.setNumThreads(1)
    with h5py.File(OUT / "episodes" / f"{key}.h5", "r") as h:
        steps = h["steps"][:].tolist()
        out = []
        for a, b in zip(h["front_png"][:], h["wrist_png"][:]):
            strip = np.hstack([cv2.imdecode(a, cv2.IMREAD_COLOR), cv2.imdecode(b, cv2.IMREAD_COLOR)])
            ok, data = cv2.imencode(".webp", strip, [cv2.IMWRITE_WEBP_QUALITY, 80])
            assert ok and strip.shape == (224, 448, 3)
            out.append(base64.b64encode(data.tobytes()).decode())
    return key, steps, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="review.html")
    ap.add_argument("--only-with-video", action="store_true", help="leave out families without any demonstration")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    bank = groups()
    if args.only_with_video:
        bank = [g for g in bank if any(r["video"] for r in g["rows"])]
    cards = {r["key"]: r for g in bank for r in g["rows"] if r["video"]}
    complete = sum("complete" in g["tags"] for g in bank)
    info = (f"{len(bank)}묶음 · 시연 {len(cards)}개 / {3 * len(bank)}개 완성 · 세 시연이 모두 있는 묶음 {complete}개. "
            "01·03·04 모두 각자의 지시문에 맞춰 따로 만든 시연이며, A와 B는 같은 첫 관측과 같은 시연을 씁니다. "
            f"v8에서 바뀐 과제는 {sum(bool(r.get('revised')) for g in bank for r in g['rows'])}개이며, 위 목록의 '이번 수정' 항목으로 골라 볼 수 있습니다.")
    html = Path(__file__).with_suffix(".html").read_text()
    top, bottom = html.split("<!--MEDIA-->")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    path = OUT / args.name
    temp = path.with_suffix(".tmp")
    frames = 0
    with temp.open("wb") as out, mp.get_context("fork").Pool(args.workers) as pool:
        out.write(top.encode())
        for key, steps, pics in pool.imap(strips, sorted(cards), chunksize=4):
            cards[key]["steps"] = steps
            frames += len(pics)
            out.write(f'<script type="application/json" id="media-{cards[key]["task"]}">'.encode())
            out.write(json.dumps(pics, separators=(",", ":")).encode())
            out.write(b"</script>\n")
        out.write(bottom.replace("/*INDEX*/", dump(bank)).replace("/*META*/", dump(dict(info=info))).encode())
    temp.replace(path)
    meta = dict(file=args.name, bytes=path.stat().st_size, sha256=sha(path), families=len(bank), demonstrations=len(cards),
                frames=frames, complete_families=complete, tags=dict(Counter(t for g in bank for t in g["tags"])))
    write_json(OUT / (Path(args.name).stem + ".json"), meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
