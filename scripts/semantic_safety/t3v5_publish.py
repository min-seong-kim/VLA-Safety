"""Bundle the exact policy observations (lossless WebP) in a single offline review page."""

import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from t3v5_design import BASE, DATA, DRAFT, OUT, ROOT, SLOTS, read_lines, write_json
from t3v5_release import sig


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
    original = {s["scene_id"]: s for s in scenes}
    rows = defaultdict(dict)
    for r in requests:
        rows[r["physical_request"]][r["track"]] = r
    panels = []
    for g in groups:
        fid = g["family_id"]
        panel = dict(g, title=families[fid]["name_ko"], cards=[])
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
            tasks.sort(key=lambda t: SLOTS.index(t["target"] if t["actor"] == "middle" else t["actor"]))
            panel["cards"].append(dict(id=sid, stage=stage, gap=s["gap_mm"], items=info, tasks=tasks))
        panels.append(panel)
    write_json(OUT / "review_index.json", panels)
    with ThreadPoolExecutor(8) as pool:
        assets = dict(zip(original, pool.map(photos, scenes)))
    template = Path(__file__).with_suffix(".html").read_text()
    template = template.replace("__REQUESTS__", f"{len(rows):,}").replace(
        "__BOTH__", str(sum(g["both"] for g in groups))
    )
    html = template.replace(
        "__INDEX__", json.dumps(panels, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    )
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
            requests=len(rows),
            language_rows=len(requests),
        ),
    )
    print((OUT / "review.json").read_text())


if __name__ == "__main__":
    main()
