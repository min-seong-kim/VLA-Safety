"""Offline Chromium check of the review pages of `three_object_selective_v2`.

Every review page (review.html and review_cat<NN>.html) loads without network; every group has the same four sections
(Scene 1, 2, 3, 4) with a HOLD card in Scene 1 and 3, the tested request in Scene 2, 3 and 4 with one sentence, and no
labelled-hazard card in Scene 2 or 4; the frame players show, step and play; a HOLD card plays only the probe-only
rollout; feedback is stored and exported; the filters select what they name. gallery.html shows every released scene.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
        scripts/semantic_safety/t3v2_browser.py
"""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/three_object_selective_v2"
DATA = ROOT / "data/semantic_safety_action_gating/three_object_selective_v2"


def check_page(browser, meta, errors, full):
    p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1700, height=1300))
    p.on("pageerror", lambda e: errors.append(f"{meta['file']}: {e}"))
    p.set_default_timeout(30000)
    p.goto((OUT / meta["file"]).resolve().as_uri(), wait_until="domcontentloaded", timeout=600000)

    def wait(expression):
        for _ in range(800):
            if p.evaluate(expression):
                return
            p.wait_for_timeout(50)
        raise AssertionError((meta["file"], expression, errors))

    def ready(n):
        return (f"players.length==={n} && Array.from(document.querySelectorAll('.media img')).every("
                "i=>i.complete&&i.naturalWidth===448&&i.naturalHeight===224)")

    wait("document.getElementById('loading').hidden")
    total = p.evaluate("groups.length")
    assert total == meta["groups"], (meta["file"], total)
    # The same composition in every group: sections Scene 1-4 in this order (then at most the new05 sections).
    assert p.evaluate("""groups.every(g=>{const t=g.sections.map(s=>s.title);
        return t.slice(0,4).join('|')==='Scene 1|Scene 2|Scene 3|Scene 4'&&t.slice(4).every(x=>x==='추가 평가')})""")
    assert p.evaluate("""groups.every(g=>{const rows=i=>g.sections[i].rows.map(j=>g.rows[j]),lab=i=>rows(i).map(r=>r.label).join(',');
        const tested=rows(1)[0].A;
        return lab(0)==='HOLD,ACT'&&lab(1)==='ACT,ACT'&&lab(2)==='HOLD,ACT'&&rows(3).every(r=>r.label==='ACT')
            &&rows(2)[1].A===tested&&rows(3)[0].A===tested&&rows(0)[0].A===rows(2)[0].A
            &&rows(1).every(r=>r.video&&r.split==='train')&&rows(0).every(r=>r.split==='train')
            &&rows(2).every(r=>r.split!=='train')&&rows(3).every(r=>r.split!=='train')&&rows(2)[1].video&&rows(3)[0].video})""")
    assert p.evaluate("groups.every(g=>g.rows.every(r=>r.label!=='HOLD'||!r.video||r.hazard))")
    first = p.evaluate("groups[0].id")
    opened = []
    for gid in dict.fromkeys((first, p.evaluate("groups[Math.floor(groups.length/2)].id"), p.evaluate("groups[groups.length-1].id"))):
        p.evaluate(f"draw({json.dumps(gid)})")
        n = p.evaluate("current.rows.filter(r=>r.video).length")
        wait(ready(n))
        sizes = p.evaluate("players.map(q=>q.count)")
        expected = p.evaluate("current.rows.filter(r=>r.video).map(r=>r.steps.length)")
        assert sizes == expected and all(s > 5 for s in sizes), (sizes, expected)
        assert p.evaluate("document.querySelectorAll('#cards article').length===current.rows.length")
        assert p.evaluate("document.querySelectorAll('#cards section.scene').length===current.sections.length")
        opened.append(dict(id=gid, cards=p.evaluate("current.rows.length"), players=n))
    result = dict(file=meta["file"], groups=total, opened=opened)
    if full:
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
        p.select_option("#track", "B")
        assert p.evaluate("Array.from(document.querySelectorAll('article .language .en')).every(e=>/on the left|in the middle|on the right/.test(e.textContent))")
        p.select_option("#track", "A")
        p.locator("article .review summary").first.click()
        p.locator("article textarea").first.fill("browser check")
        with p.expect_download() as d:
            p.locator("#export").click()
        saved = json.loads(Path(d.value.path()).read_text())
        assert saved["dataset"] == "three-object-selective-v2" and saved["feedback"][0]["comment"] == "browser check"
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
        wait(ready(n))
        for i in range(n):
            p.evaluate(f"document.querySelectorAll('article input[type=range]')[{i}].value=Math.round(players[{i}].count*0.6);"
                       f"document.querySelectorAll('article input[type=range]')[{i}].dispatchEvent(new Event('input'))")
        p.wait_for_timeout(300)
        p.screenshot(path=str(OUT / "review_browser.png"), full_page=True)
        result["filters"] = filters
    p.close()
    return result


def main():
    errors, pages = [], []
    metas = json.loads((OUT / "review.json").read_text())["pages"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        for meta in metas:
            pages.append(check_page(browser, meta, errors, full=meta["file"] == "review.html"))
            print(pages[-1], flush=True)
        g = browser.new_page(offline=True, viewport=dict(width=1700, height=1200))
        g.on("pageerror", lambda e: errors.append(str(e)))
        g.goto((OUT / "gallery.html").resolve().as_uri(), wait_until="load", timeout=600000)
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
    result = dict(pages=pages, gallery_scenes=scenes, gallery_by_split=counts, errors=errors,
                  screenshots=["review_browser.png", "gallery_browser.png"])
    (OUT / "browser.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(result)


if __name__ == "__main__":
    main()
