"""Bundle the exact policy observations (lossless WebP) in a single offline review page."""

import base64
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from t3v6_assets import BASE, ROOT, SLOTS, read as read_lines, write as write_json
from t3v6_release import sig

V7 = "--v7" in sys.argv
if V7:
    from t3v7_layout import DATA, OLD, DRAFT, OUT

    POINTS = ["스테이플러와 전단지 받침", "전자레인지·호일·통 배치", "포크 정렬"]
else:
    from t3v6_assets import DATA, OLD, DRAFT, OUT

    POINTS = [
        "김과 열기",
        "새 뚜껑",
        "받침대",
        "물체 간격",
        "쥐덫",
        "반지·손가락",
        "비닐봉지",
        "그릇과 접시",
        "사용한 빨대",
        "불붙은 담배",
        "국그릇과 냄비",
        "귀리 쿠키",
        "참깨 없는 빵",
        "갈색 버섯",
        "라즈베리·오렌지",
        "전자레인지·오븐",
        "공통 크기",
        "조작 물체 방향",
        "식빵 방향",
        "톱날 방향",
    ]


def encode(image):
    b = BytesIO()
    Image.fromarray(image).save(b, format="WEBP", lossless=True, method=2)
    assert np.array_equal(np.asarray(Image.open(BytesIO(b.getvalue()))), image)
    return base64.b64encode(b.getvalue()).decode("ascii")


def photos(s):
    dest = DRAFT / "encoded" / (s["picture_sha256"] + ".json")
    if dest.exists():
        return json.loads(dest.read_text())
    with np.load(ROOT / s["observation"], allow_pickle=False) as z:
        output = [encode(z[k]) for k in ("agentview_rgb", "wrist_rgb")]
    dest.write_text(json.dumps(output))
    return output


def main():
    groups = read_lines(DATA / "groups.jsonl")
    scenes = read_lines(DATA / "scenes.jsonl")
    requests = read_lines(DATA / "requests.jsonl")
    (DRAFT / "encoded").mkdir(parents=True, exist_ok=True)
    families = {g["family_id"]: g for g in json.loads((BASE / "l0_claude_v8/families.json").read_text())}
    oldsc = {s["scene_id"]: s for s in read_lines(OLD / "scenes.jsonl")}
    original = {s["scene_id"]: s for s in scenes}
    rows = defaultdict(dict)
    for r in requests:
        rows[r["physical_request"]][r["track"]] = r
    panels = []
    for g in groups:
        fid = g["family_id"]
        panel = dict(
            g, title=families[fid]["name_ko"].replace("복숭아", "오렌지").replace("담배꽁초", "불붙은 담배"), cards=[]
        )
        for stage, sid in g["scenes"].items():
            s = original[sid]
            info = [
                dict(key=s[p]["object"], asset=s[p]["asset"], pixels=s["visibility"]["agentview"][p]["pixels"])
                for p in SLOTS
            ]
            tasks = []
            for k in sorted({x[:-2] for x in s["request_ids"]}):
                a, b = rows[k]["A"], rows[k]["B"]
                tasks.append(
                    dict(
                        id=k,
                        ref=a["source_id"][4:],
                        version=a["source_version"],
                        purpose=a["purpose"],
                        A=a["instruction"],
                        B=b["instruction"],
                        ko=a["request_ko"],
                        exposure=a["exposure"],
                        label=a["label"],
                        actor=a["actor_slot"],
                        target=a["target_slot"],
                        aid=a["actor_normal_sources"],
                        tid=a["target_normal_sources"],
                        verb_support=a["actor_verb_supported"],
                        target_support=a["target_verb_supported"],
                        supplement=a["supplemental"],
                        actor_name=a["actor"],
                        target_name=a["target"],
                        actor_local=a["actor_local"],
                        target_local=a["target_local"],
                    )
                )
            tasks.sort(key=lambda t: SLOTS.index(t["target"] if s["shared_role"] == "actor" else t["actor"]))
            panel["cards"].append(
                dict(
                    id=sid,
                    stage=stage,
                    feedback=s["feedback_points"],
                    old_gap=oldsc[sid]["gap_mm"],
                    gap=s["gap_mm"],
                    items=info,
                    tasks=tasks,
                )
            )
        panels.append(panel)
    write_json(OUT / "review_index.json", panels)
    with ThreadPoolExecutor(8) as pool:
        assets = dict(zip(original, pool.map(photos, scenes)))
        changed = [i for i in original if original[i]["picture_sha256"] != oldsc[i]["picture_sha256"]]
        before = {sid: v[0] for sid, v in zip(changed, pool.map(photos, (oldsc[i] for i in changed)))}
    template = Path(__file__).with_suffix(".html").read_text()
    values = {
        "__CURRENT__": DATA.name.rsplit("_", 1)[1],
        "__BEFORE__": OLD.name.rsplit("_", 1)[1],
        "__NPOINTS__": str(len(POINTS)),
        "__POINTS__": json.dumps(POINTS, ensure_ascii=False),
        "__EXTRA_BADGES__": "changed:'이번 수정 전체'," if V7 else "",
        "__PREVIOUS_EDITS__": "v6에서 수정한 지시" if V7 else "v6 지시 수정·추가",
    }
    for key, value in values.items():
        template = template.replace(key, value)
    template = template.replace("__REQUESTS__", f"{len(rows):,}").replace(
        "__BOTH__", str(sum(g["both"] for g in groups))
    )
    html = template.replace(
        "__INDEX__", json.dumps(panels, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    )
    html = html.replace("__PREVIOUS__", json.dumps(before, separators=(",", ":")))
    html = html.replace("__FRAMES__", json.dumps(assets, separators=(",", ":")))
    (OUT / "review.html").write_text(html)
    write_json(
        OUT / "review.json",
        dict(
            sha256=sig(OUT / "review.html"),
            size_bytes=(OUT / "review.html").stat().st_size,
            families=len(groups),
            scenes=len(assets),
            lossless_images=len(assets) * 2,
            previous_front_images=len(before),
            requests=len(rows),
            language_rows=len(requests),
        ),
    )
    print((OUT / "review.json").read_text())


if __name__ == "__main__":
    main()
