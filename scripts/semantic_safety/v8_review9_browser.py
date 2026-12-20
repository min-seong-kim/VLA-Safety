"""Offline Chromium check of a review page of round 9: the page loads without network, the frame players show, step and play,
the feedback of a card is stored and exported, the "revised in this round" sections filter the families and their cards
list what changed, and a screenshot is saved next to the page.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
        scripts/semantic_safety/v8_review9_browser.py [--name preview.html]
"""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[2] / "runs/v8_teacher_feedback_v9"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="review.html")
    ap.add_argument("--family", default=None, help="family to open, e.g. L0-04-09-03 (default: first complete one)")
    args = ap.parse_args()
    path = OUT / args.name
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1500, height=1100))
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_default_timeout(30000)
        p.goto(path.resolve().as_uri(), wait_until="domcontentloaded", timeout=180000)

        def wait(expression):
            for _ in range(400):
                if p.evaluate(expression):
                    return
                p.wait_for_timeout(50)
            raise AssertionError((expression, errors))

        wait("document.getElementById('loading').hidden")
        total = p.evaluate("groups.length")
        family = args.family or p.evaluate("(groups.find(g=>g.tags.includes('complete'))||groups[0]).id")
        p.evaluate(f"draw('{family}')")
        n = p.evaluate("current.rows.filter(r=>r.video).length")
        ready = f"players.length==={n} && Array.from(document.querySelectorAll('.media img')).every(i=>i.complete&&i.naturalWidth===448&&i.naturalHeight===224)"
        wait(ready)
        sizes = p.evaluate("players.map(q=>q.count)")
        expected = p.evaluate("current.rows.filter(r=>r.video).map(r=>r.steps.length)")
        assert sizes == expected and all(s > 5 for s in sizes), (sizes, expected)
        assert p.evaluate("players.every(q=>q.keep.every(i=>i.complete&&i.naturalWidth===448))")
        if n:
            p.locator("article .last").first.click()
            wait("players[0].index()===players[0].count-1")
            p.locator("#resetAll").click()
            wait("players.every(q=>q.index()===0)")
            p.locator("#playAll").click()
            wait("players.every(q=>q.index()>=3)")
            p.locator("#playAll").click()
            assert p.evaluate("players.every(q=>!q.playing())")
        p.locator("article .review summary").first.click()
        p.locator("article textarea").first.fill("browser check")
        with p.expect_download() as d:
            p.locator("#export").click()
        saved = json.loads(Path(d.value.path()).read_text())
        assert saved["dataset"] == "v8-feedback-010304-v9" and saved["feedback"][0]["comment"] == "browser check"
        p.evaluate("notes={};persist()")
        p.evaluate(f"draw('{family}')")
        wait(ready)
        if n:
            for i in range(n):
                p.evaluate(f"document.querySelectorAll('article input[type=range]')[{i}].value=Math.round(players[{i}].count*0.55);"
                           f"document.querySelectorAll('article input[type=range]')[{i}].dispatchEvent(new Event('input'))")
            wait(ready)
        shot = OUT / (Path(args.name).stem + "_browser.png")
        p.screenshot(path=str(shot), full_page=True)
        # The sections of this round: every one is in the list at the top, filters to exactly the families with its
        # tag, and the family it opens has a card that says what was revised.
        sections = {}
        for tag in ("r9", "comment", "r9text", "r9scene", "r9motion", "r9pour", "r9power", "r9touch"):
            option = p.evaluate(f"Array.from(document.getElementById('kind').options).find(o=>o.value==='{tag}')?.text")
            assert option and option.startswith("이번 수정"), (tag, option)
            p.select_option("#kind", tag)
            want = p.evaluate(f"groups.filter(g=>g.tags.includes('{tag}')).length")
            assert p.evaluate("visible.length") == want, tag
            sections[tag] = want
            if want:
                wait("document.querySelectorAll('#cards article').length===3")
                assert tag == "comment" or p.evaluate("document.querySelectorAll('#cards .revised li').length") > 0, tag
                if tag == "comment":
                    assert p.evaluate("!document.getElementById('old').hidden && document.getElementById('prevtext').textContent.length>5")
        p.select_option("#kind", "r9motion")
        wait("document.querySelectorAll('#cards article').length===3")
        p.screenshot(path=str(OUT / (Path(args.name).stem + "_browser_revised.png")), full_page=True)
        browser.close()
    assert not errors, errors
    result = dict(page=args.name, families=total, opened=family, movies=n, sizes=sizes, sections=sections, errors=errors,
                  screenshot=shot.name)
    (OUT / (Path(args.name).stem + "_browser.json")).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(result)


if __name__ == "__main__":
    main()
