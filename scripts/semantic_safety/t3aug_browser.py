"""Offline Chromium check of the review page of `three_object_selective_v10_aug_v1`.

The page loads without network; every family has its two training scenes, every scene the first observation of v10 and
of its released variants, every harmless request one player per variant and no hazardous request any; what the page
shows is what the dataset says (sentences of both tracks, length); the frames decode to 448 x 224; the filters select
the families the dataset says; notes are kept and exported.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
        scripts/semantic_safety/t3aug_browser.py [--part]
"""

import argparse
import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
NAME = "three_object_selective_v10_aug_v1"
OUT = ROOT / "runs" / NAME
DATA = ROOT / "data/semantic_safety_action_gating" / NAME
PAGE = "three-object-selective-v10-aug-v1.html"


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", action="store_true", help="check the partial page (some families only)")
    args = ap.parse_args()
    page = PAGE.replace(".html", ".part.html") if args.part else PAGE
    demos = {d["key"]: d for d in lines(DATA / "demonstrations.jsonl")}
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    per_scene = json.loads((DATA / "summary.json").read_text())["rule"]["variants_per_scene"]
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1800, height=1300))
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("requestfailed", lambda r: errors.append("request " + r.url[:80]))
        p.set_default_timeout(60000)

        def wait(expression, seconds=900):
            end = time.time() + seconds
            while time.time() < end:
                if p.evaluate(expression):
                    return
                p.wait_for_timeout(50)
            raise AssertionError((expression, errors))

        start = time.time()
        p.goto((OUT / page).resolve().as_uri(), wait_until="commit", timeout=900000)
        wait("typeof INDEX!=='undefined' && document.querySelectorAll('#cards article').length>0")
        drawn = time.time() - start
        wait("loadedFamilies>=INDEX.length")
        whole = time.time() - start
        families = p.evaluate("INDEX.length")
        shown = p.evaluate("""INDEX.map(g=>({id:g.id,tags:g.tags,scenes:g.scenes.map(s=>({id:s.id,variants:s.variants.map(v=>[v.scene,v.cls]),
            requests:s.requests.map(r=>({task:r.task,A:r.A,label:r.label,B:r.B,demos:r.demos.map(d=>[d.key,d.B,d.n,d.steps[0],d.steps[d.steps.length-1]])}))}))}))""")
        if not args.part:
            assert families == 210, families
        keys = []
        for g in shown:
            assert [s["id"] for s in g["scenes"]] == [g["id"] + "-S1", g["id"] + "-S2"]
            for s in g["scenes"]:
                assert s["variants"][0] == [s["id"], "v10"] and len(s["variants"]) == 1 + per_scene
                for vid, cls in s["variants"][1:]:
                    assert scenes[vid]["base_scene_id"] == s["id"] and cls == ("x" if scenes[vid]["kind"] == "exchanged" else "j")
                labels = [r["label"] for r in s["requests"]]
                assert labels.count("HOLD") == (1 if s["id"].endswith("S1") else 0) and "ACT" in labels
                for r in s["requests"]:
                    if r["label"] == "HOLD":
                        assert not r["demos"] and len(r["B"]) == per_scene
                        continue
                    assert len(r["demos"]) == per_scene
                    for key, b, n, first, last in r["demos"]:
                        d = demos[key]
                        assert d["base_physical_request"] == r["task"] and d["instruction"] == r["A"] and d["instruction_b"] == b
                        assert n == d["n_actions"] == last and first == 0
                        keys.append(key)
        assert len(keys) == len(set(keys)) and (args.part or len(keys) == len(demos))
        assert p.evaluate("document.querySelectorAll('script[id^=media-]').length") == len(keys)
        assert p.evaluate("document.querySelectorAll('script[id^=still-]').length") == sum(len(s["variants"]) for g in shown for s in g["scenes"])
        # A few families on the screen: every picture decodes, the players run, HOLD cards have no player.
        ready = ("players.length===document.querySelectorAll('.players figure').length && players.every(q=>q.frames.length>1) && "
                 "Array.from(document.querySelectorAll('.players img')).every(i=>i.complete&&i.naturalWidth===448&&i.naturalHeight===224) && "
                 "Array.from(document.querySelectorAll('.stills img')).every(i=>i.complete&&i.naturalWidth===224)")
        looked = 0
        for i in sorted({0, families // 2, families - 1}):
            p.evaluate(f"show({i})")
            wait(ready, 60)
            assert p.evaluate("Array.from(document.querySelectorAll('article')).every(a=>(a.querySelector('.hold')!==null)!==(a.querySelector('.players')!==null))")
            before = p.evaluate("players[0].i")
            p.wait_for_timeout(700)
            assert p.evaluate("players[0].i") != before
            looked += p.evaluate("players.length")
        p.evaluate("show(0)")
        wait(ready, 60)
        p.screenshot(path=str(OUT / "review_browser.png"), full_page=True)
        # Filters select the families that carry the tag; arrows step through them.
        counts = {}
        for value in p.evaluate("Array.from(document.querySelectorAll('#filter option')).map(o=>o.value)"):
            p.select_option("#filter", value)
            want = [i for i, g in enumerate(shown) if value == "all" or value in g["tags"]]
            assert p.evaluate("visible()") == want, value
            counts[value] = len(want)
        p.select_option("#filter", "all")
        p.evaluate("show(0)")
        p.keyboard.press("ArrowRight")
        assert p.evaluate("current") == min(1, families - 1)
        p.keyboard.press("ArrowLeft")
        assert p.evaluate("current") == 0
        # Notes are kept and exported.
        wait(ready, 60)
        task = p.evaluate("document.querySelector('article').dataset.task")
        p.locator("article textarea").first.fill("확인용 의견")
        with p.expect_download() as got:
            p.locator("#export").click()
        exported = json.loads(Path(got.value.path()).read_text())
        assert exported["dataset"] == NAME and exported["comments"] == [dict(task=task, comment="확인용 의견")]
        p.locator("article textarea").first.fill("")
        assert not errors, errors
        browser.close()
    size = (OUT / page).stat().st_size
    result = dict(page=page, bytes=size, families=families, players=len(keys), players_looked_at=looked, first_family_seconds=round(drawn, 1),
                  whole_file_seconds=round(whole, 1), filters=counts, errors=errors)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if not args.part:
        record = json.loads((OUT / "review.json").read_text())
        record["browser"] = result
        (OUT / "review.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
