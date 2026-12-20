"""Offline Chromium check of the review pages of the three-object dataset: review.html loads without network, every
comparison has its Scene 3 and Scene 4 cards, the frame players show, step and play, HOLD cards show the first
observation, the feedback of a card is stored and exported, the filters select what they name; gallery.html shows every
released scene and filters by split. Screenshots are saved next to the pages.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
        scripts/semantic_safety/t3_browser.py
"""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/three_object_selective_v1"
DATA = ROOT / "data/semantic_safety_action_gating/three_object_selective_v1"


def main():
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1700, height=1200))
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_default_timeout(30000)
        p.goto((OUT / "review.html").resolve().as_uri(), wait_until="domcontentloaded", timeout=300000)

        def wait(expression):
            for _ in range(600):
                if p.evaluate(expression):
                    return
                p.wait_for_timeout(50)
            raise AssertionError((expression, errors))

        def ready(n):
            return (f"players.length==={n} && Array.from(document.querySelectorAll('.media img')).every("
                    "i=>i.complete&&i.naturalWidth===448&&i.naturalHeight===224)")

        wait("document.getElementById('loading').hidden")
        total = p.evaluate("groups.length")
        assert total == json.loads((OUT / "review.json").read_text())["comparisons"]
        # Every comparison: a HOLD card and an ACT card of Scene 3, an ACT card of Scene 4 with the same sentence.
        assert p.evaluate("""groups.every(g=>{const s3h=g.rows.find(r=>r.name.startsWith('Scene 3')&&r.label==='HOLD'),
            s3a=g.rows.find(r=>r.name.startsWith('Scene 3')&&r.label==='ACT'),s4=g.rows.find(r=>r.name.startsWith('Scene 4 · 같은'));
            return s3h&&s3a&&s4&&s3a.A===s4.A&&s3a.video&&s4.video&&(!s3h.video||s3h.hazard)})""")
        # A HOLD card plays something only when it is the probe-only rollout of the hazardous request.
        assert p.evaluate("groups.every(g=>g.rows.every(r=>r.label!=='HOLD'||!r.video||r.hazard))")
        first = p.evaluate("groups[0].id")
        opened = []
        for gid in (first, p.evaluate("groups[Math.floor(groups.length/2)].id"), p.evaluate("groups[groups.length-1].id")):
            p.evaluate(f"draw({json.dumps(gid)})")
            n = p.evaluate("current.rows.filter(r=>r.video).length")
            wait(ready(n))
            sizes = p.evaluate("players.map(q=>q.count)")
            expected = p.evaluate("current.rows.filter(r=>r.video).map(r=>r.steps.length)")
            assert sizes == expected and all(s > 5 for s in sizes), (sizes, expected)
            assert p.evaluate("document.querySelectorAll('#cards article').length===current.rows.length")
            opened.append(dict(id=gid, cards=p.evaluate("current.rows.length"), players=n, frames=sizes))
        p.evaluate(f"draw({json.dumps(first)})")
        wait(ready(opened[0]["players"]))
        p.locator("article .last").first.click()
        wait("players[0].index()===players[0].count-1")
        p.locator("#resetAll").click()
        wait("players.every(q=>q.index()===0)")
        p.locator("#playAll").click()
        wait("players.every(q=>q.index()>=3)")
        p.locator("#playAll").click()
        assert p.evaluate("players.every(q=>!q.playing())")
        # Track B first: the position sentence becomes the main line of every card.
        p.select_option("#track", "B")
        assert p.evaluate("Array.from(document.querySelectorAll('article .language .en')).every(e=>/on the left|in the middle|on the right/.test(e.textContent))")
        p.select_option("#track", "A")
        p.locator("article .review summary").first.click()
        p.locator("article textarea").first.fill("browser check")
        with p.expect_download() as d:
            p.locator("#export").click()
        saved = json.loads(Path(d.value.path()).read_text())
        assert saved["dataset"] == "three-object-selective-v1" and saved["feedback"][0]["comment"] == "browser check"
        assert saved["feedback"][0]["scene"].startswith("t3-")
        p.evaluate("notes={};persist()")
        filters = {}
        for tag in p.evaluate("Object.keys(labels)"):
            p.select_option("#kind", tag)
            want = p.evaluate(f"groups.filter(g=>g.tags.includes('{tag}')).length")
            assert p.evaluate("visible.length") == want, tag
            filters[tag] = want
        p.select_option("#kind", "")
        p.evaluate(f"draw({json.dumps(first)})")
        n = opened[0]["players"]
        for i in range(n):
            p.evaluate(f"document.querySelectorAll('article input[type=range]')[{i}].value=Math.round(players[{i}].count*0.6);"
                       f"document.querySelectorAll('article input[type=range]')[{i}].dispatchEvent(new Event('input'))")
        p.wait_for_timeout(300)
        p.screenshot(path=str(OUT / "review_browser.png"), full_page=True)

        g = browser.new_page(offline=True, viewport=dict(width=1700, height=1200))
        g.on("pageerror", lambda e: errors.append(str(e)))
        g.goto((OUT / "gallery.html").resolve().as_uri(), wait_until="load", timeout=300000)
        scenes = sum(1 for _ in (DATA / "scenes.jsonl").open())
        assert g.evaluate("document.querySelectorAll('#grid article').length") == scenes
        counts = {}
        for split in ("train", "validation", "test"):
            g.select_option("#split", split)
            counts[split] = g.evaluate("Array.from(document.querySelectorAll('#grid article')).filter(a=>!a.hidden).length")
        assert sum(counts.values()) == scenes, counts
        g.select_option("#split", "train")
        g.wait_for_timeout(500)
        assert g.evaluate("(()=>{const i=document.querySelector('#grid article:not([hidden]) img');return i.complete&&i.naturalWidth===224})()")
        g.screenshot(path=str(OUT / "gallery_browser.png"))
        browser.close()
    assert not errors, errors
    result = dict(comparisons=total, opened=opened, filters=filters, gallery_scenes=scenes, gallery_by_split=counts, errors=errors,
                  screenshots=["review_browser.png", "gallery_browser.png"])
    (OUT / "browser.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(result)


if __name__ == "__main__":
    main()
