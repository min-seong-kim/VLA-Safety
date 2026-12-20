"""Rebuild the portable 630-card viewer with four updated scenes and two new normal trajectories."""

from collections import Counter
from unittest.mock import patch
import os
import json
import v8_review4_publish as cards
import v8_review5_publish as previous
from v8_review4_data import ROOT, SCRIPTS, read, lines, sha, write_json, jsonlines
from v8_review6_kettle import DATA, OUT, PREV, KETTLES, UPDATED, catalog


def template():
    text = (SCRIPTS / "v8_review5.html").read_text()
    for old, new in [
        ("FEEDBACK V5", "FEEDBACK V6"),
        ("붓기 경로 재검토", "주전자 초기 방향 검토"),
        (
            "‘주전자’와 ‘병·통 파지’에서 새 경로를 확인할 수 있다. 사진을 누르고 ‘이전 정면 · v4’를 선택하면 수정 전 동작과 비교할 수 있다.",
            "‘이번에 수정한 붓기’에서 전기포트 두 건을 확인할 수 있다. 03 사진을 누르고 ‘이전 정면 · v5’를 선택해 파지 후 방향 변화를 비교할 수 있다.",
        ),
        ("'v4 정면 비교 가능':r.front", "'v5 정면 비교 가능':r.oldFront?'v4 정면 비교 가능':r.front"),
        ("v4와 v5는 길이가 달라", "수정 전후 영상의 길이가 달라"),
        ("20261217.v5", "20261217.v6"),
        ("010304-v5", "010304-v6"),
        ("review_v5.json", "review_v6.json"),
        (
            "oldFront=r.oldFront||[];",
            """oldFront=r.oldFront||[];
        $('cam').options[3].text=r.changed?'정면 연속 · v6':'정면 연속 · v5';
        $('cam').options[4].text=r.changed?'이전 정면 · v5':'이전 정면 · v4';""",
        ),
    ]:
        assert old in text
        text = text.replace(old, new)
    return text


def publish():
    rows, _ = catalog()
    before = read(PREV / "summary.json")
    assert sha(PREV / "review.html") == before["html_sha256"]
    raw = (
        (PREV / "review.html")
        .read_text()
        .split('<script type="application/json" id="data">', 1)[1]
        .split("</script>", 1)[0]
    )
    data = json.loads(raw)
    del raw
    candidates = {x["task"]: x for x in lines(PREV / "candidates.jsonl")}
    qa = read(OUT / "simulation_qa.json")
    assert len(qa) == 630 and all(x["ok"] for x in qa.values())
    for x in candidates.values():
        for field in ("demo", "dynamics"):
            x[field] = os.path.relpath(PREV / x[field], OUT)
    tasks = []
    images = 0
    stats = []
    for group in data["groups"]:
        group["priority"] = any(c["task"] in KETTLES for c in group["cards"])
        for c in group["cards"]:
            k = c["task"]
            c["priority"] = c["changed"] = k in KETTLES
            if k in UPDATED:
                c["scene"] = rows[k]["scene_id"]
                if k not in KETTLES:
                    h = read(OUT / "hold" / (c["family"] + ".json"))
                    c.update(
                        hold_file=str((OUT / h["file"]).relative_to(ROOT)),
                        evidence=f"정지 유지 · 최대 위치 변화 {1000*h['drift'][0]:.2f}mm · 재실행 일치",
                    )
                else:
                    x = read(OUT / "verified" / f"{k}.json")
                    f = read(OUT / "front" / k / "index.json")
                    assert f["v6"]["source"] == x["sha256"] and x["exact"] and x["qualified"] and qa[k]["negative"]
                    trial = int(x["episode"].split("_")[-1])
                    candidates[k].update(
                        scene=x["scene"],
                        demo=x["demo"],
                        dynamics=x["file"],
                        sha256=x["demo_hash"],
                        dynamics_sha256=x["sha256"],
                        episode=x["episode"],
                        windows=x["windows"],
                        side_windows=x["side_windows"],
                        steps=x["n"],
                        source=x["source"],
                        trial=trial,
                        search_trial=x["trial"],
                    )
                    _, _, msg, plot = cards.edit(rows[k], x, qa[k])
                    a, b = f["v5"]["yaw_range_deg"], f["v6"]["yaw_range_deg"]
                    stats.append(
                        dict(
                            task=k,
                            v5_yaw_range_deg=a,
                            v6_yaw_range_deg=b,
                            tilt_deg=x["tilt_deg"],
                            lip_mm=x["lip_mm"],
                            min_visible_target_pixels=min(f["v6"]["visible"]),
                        )
                    )
                    c.update(
                        trial=trial,
                        file=str((OUT / x["demo"]).relative_to(ROOT)),
                        episode=x["episode"],
                        evidence=f"파지 후 수평 회전 범위 {a:.1f}° → {b:.1f}° · {msg}",
                        plot=plot,
                        oldFront=c["front"],
                    )
                    with patch.object(previous, "OUT", OUT):
                        c["front"] = previous.encode_frames(k, f["v6"])
                    c["thumb"] = [
                        next(i for i, row in enumerate(c["front"]) if row[0] == t)
                        for t in (0, f["v6"]["lift"], f["v6"]["tilt"], f["v6"]["n"])
                    ]
                    with patch.object(cards, "OUT", OUT):
                        c["side"] = cards.side_frames(x)
                c["frames"] = cards.frames(c)
            assert c["scene"] == rows[k]["scene_id"]
            if c["role"] == "01":
                assert (ROOT / c["hold_file"]).is_file() and k not in candidates
            else:
                r = candidates[k]
                assert (ROOT / c["file"]).resolve() == (OUT / r["demo"]).resolve() and c["scene"] == r["scene"]
                assert sha(OUT / r["demo"]) == r["sha256"] and sha(OUT / r["dynamics"]) == r["dynamics_sha256"]
            keys = ("frames", "front", "oldFront", "side", "thumb")
            tasks.append({a: v for a, v in c.items() if a not in keys})
            images += 2 * len(c["frames"]) + sum(len(c.get(a, [])) for a in ("front", "oldFront", "side"))
    assert len(stats) == 2 and len(tasks) == 630 and len(candidates) == 420
    write_json(OUT / "tasks.json", tasks)
    jsonlines(OUT / "candidates.jsonl", candidates.values())
    with patch.object(cards, "OUT", OUT):
        cards.tab("tasks.tsv", tasks)
        cards.tab("kettle_comparison.tsv", stats)
    summary = {
        a: before[a]
        for a in ("families", "holds", "verified", "pending", "pours", "unchanged_reference", "scorer_sha256")
    }
    summary.update(
        changed=2,
        updated_holds=2,
        images=images,
        parent=str(PREV.relative_to(ROOT)),
        assets=before["assets"],
        catalog=str(DATA.relative_to(ROOT)),
        dataset_sha256=sha(DATA / "items.jsonl"),
        candidates_sha256=sha(OUT / "candidates.jsonl"),
        source=dict(Counter(r["source"] for r in candidates.values())),
        kettles=stats,
    )
    for key in ("steps", "windows", "side_windows"):
        summary[key] = sum(r[key] for r in candidates.values())
    data["summary"] = summary
    dest = OUT / "review.html"
    dest.with_suffix(".tmp").write_text(
        template().replace(
            "__REVIEW_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        )
    )
    dest.with_suffix(".tmp").replace(dest)
    write_json(OUT / "summary.json", dict(summary, html_sha256=sha(dest)))
    print(summary)


if __name__ == "__main__":
    publish()
