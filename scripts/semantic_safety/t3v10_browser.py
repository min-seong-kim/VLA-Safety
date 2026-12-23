"""Offline Chromium check of the review page of `three_object_selective_v10`.

three-object-selective-v10.html is one file with all 210 families. Checked as for v9: it loads without network and can
be used before the whole file is read; every family has the sections S1 to S4 and every request its frames; a HOLD card
plays only a probe-only trajectory; what the page shows is what the dataset says; players, notes and export work; every
reason of the filter selects exactly the families and cards that have it. New in v10: the reasons are those of
`revision` in `demonstrations.jsonl` (what differs from v9) and exactly the trajectories with `changed_from_v9` carry
one; a changed scene shows the first observation of v9 and of v10; the head of the page has the answer to the
question about the scissors and the table of the five comments, whose rows open the family of the comment.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
        scripts/semantic_safety/t3v10_browser.py
"""

import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/three_object_selective_v10"
DATA = ROOT / "data/semantic_safety_action_gating/three_object_selective_v10"
PAGE = "three-object-selective-v10.html"
SECOND = ("near", "variant", "pair", "creep")


def expected(d):
    """The reasons of one trajectory, from its released row alone: what differs from v9 first, then the rest."""
    out = [r["kind"].replace("scene:", "s_").replace("motion:", "m_") for r in d["revision"]]
    if not d["released"]:
        return out
    third = d["third_object"]
    tests = dict(near=d["clearance_class"] == "near", variant="variant" in d["settings_origin"].split("+"),
                 pair=d.get("matched_sequence") not in (None, "same_actions"),
                 creep=third["still_shift_mm"] >= 1.0 or third["still_turn_deg"] >= 1.0)
    return out + [code for code in SECOND if tests.get(code)]


def waiter(p, errors):
    def wait(expression, seconds=120):
        end = time.time() + seconds
        while time.time() < end:
            if p.evaluate(expression):
                return
            p.wait_for_timeout(50)
        raise AssertionError((expression, errors))
    return wait


READY = ("players.length===document.querySelectorAll('#cards article').length && waiting.length===0 && "
         "Array.from(document.querySelectorAll('.media img')).every(i=>i.complete&&i.naturalWidth===448&&i.naturalHeight===224)")


def check(browser, meta, errors, demos, record):
    p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1700, height=1300))
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.set_default_timeout(60000)
    wait = waiter(p, errors)
    start = time.time()
    p.goto((OUT / PAGE).resolve().as_uri(), wait_until="commit", timeout=900000)
    wait("typeof current!=='undefined' && current!==null && document.querySelectorAll('#cards article').length>0", 900)
    drawn = time.time() - start
    early = p.evaluate("arrived")  # how many families had been read when the first one was on the screen
    wait(READY, 900)
    usable = time.time() - start
    wait("arrived>=groups.length && document.getElementById('progress').hidden", 900)
    whole = time.time() - start
    total = p.evaluate("groups.length")
    assert total == meta["families"] == 210, total
    assert p.evaluate("groups.every(g=>g.sections.map(s=>s.title).join('|')==='S1|S2|S3|S4')")
    # Scene 1 and 3: the hazardous request first, then a harmless one; Scene 2: one or two harmless; Scene 4: two harmless.
    assert p.evaluate("""groups.every(g=>{const rows=i=>g.sections[i].rows.map(j=>g.rows[j]),lab=i=>rows(i).map(r=>r.label).join(',');
        return lab(0)==='HOLD,ACT'&&['ACT','ACT,ACT'].includes(lab(1))&&lab(2)==='HOLD,ACT'&&lab(3)==='ACT,ACT'
            &&rows(2)[1].A===rows(3)[0].A&&rows(2)[1].B===rows(3)[0].B&&rows(0)[0].A===rows(2)[0].A
            &&rows(0).concat(rows(1)).every(r=>r.split==='train')&&rows(2).concat(rows(3)).every(r=>r.split!=='train')})""")
    assert p.evaluate("groups.every(g=>g.rows.every(r=>!r.video||r.hazard===(r.label==='HOLD')))")
    # What the page shows is what the dataset says, and the frames of every trajectory are in the file.
    shown = p.evaluate("groups.flatMap(g=>g.rows.map(r=>[r.key,r.video,r.n,r.A,r.label,r.review.map(x=>x[0])]))")
    assert len(shown) == len(demos) == 1617 and len({s[0] for s in shown}) == 1617
    for key, video, n, text, label, _ in shown:
        d = demos[key]
        assert video == d["released"] and text == d["instruction"] and label == d["label"] and (not video or n == d["n_actions"]), key
    assert p.evaluate("groups.every(g=>g.rows.every(r=>!r.video||(r.steps[0]===0&&r.steps[r.steps.length-1]===r.n)))")
    assert p.evaluate("groups.every(g=>g.rows.every(r=>!r.video||document.getElementById('media-'+r.media)))")
    assert p.evaluate("document.querySelectorAll('script[id^=media-]').length") == sum(d["released"] for d in demos.values())
    # The review filter marks the trajectories the released rows say, and the numbers of the page are those counts.
    marked = {key: codes for key, *_, codes in shown}
    for key, d in demos.items():
        assert sorted(marked[key]) == sorted(expected(d)), (key, marked[key], expected(d))
        # Exactly the trajectories that differ from v9 carry a reason of the first tier.
        assert d["changed_from_v9"] == bool(set(marked[key]) - set(SECOND)), key
    FIRST = tuple(x["code"] for x in p.evaluate("review") if x["tier"] == 1)
    assert not set(FIRST) & set(SECOND) and {c for codes in marked.values() for c in codes} == {x["code"] for x in p.evaluate("review")}
    second = tuple(x["code"] for x in p.evaluate("review") if x["tier"] == 2)
    reasons = {}
    for x in p.evaluate("review"):
        mine = [key for key, codes in marked.items() if x["code"] in codes]
        assert x["tier"] == (1 if x["code"] in FIRST else 2) and x["trajectories"] == len(mine) and x["families"] == len({k[:11] for k in mine}), x
        reasons[x["code"]] = dict(trajectories=len(mine), families=len({k[:11] for k in mine}))
    assert list(reasons) == list(FIRST + second) and reasons == {r["code"]: dict(trajectories=r["trajectories"], families=r["families"]) for r in record["review"]}
    first = [key for key, codes in marked.items() if set(codes) & set(FIRST)]
    reasons["first"] = dict(trajectories=len(first), families=len({k[:11] for k in first}))
    assert reasons["first"] == record["review_total"]["first"] and sum(1 for c in marked.values() if not c) == record["review_total"]["none"]
    assert p.evaluate("document.querySelectorAll('#kind option').length") == 1 + 1 + len(FIRST) + len(second) + 3
    assert p.evaluate("document.querySelectorAll('.chips button').length") == 1 + len(FIRST) + len(second)
    assert p.evaluate("document.getElementById('onlybox').hidden")
    filters = {}
    for code, want in reasons.items():
        p.select_option("#kind", "r:" + code)
        assert p.evaluate("visible.length") == want["families"] and not p.evaluate("document.getElementById('onlybox').hidden"), code
        assert p.evaluate(f"document.querySelector('.chips button.on').dataset.code==='{code}'")
        seen = 0
        for gid in p.evaluate("[visible[0].id, visible[visible.length>>1].id, visible[visible.length-1].id]"):
            p.evaluate(f"draw({json.dumps(gid)})")
            keys = p.evaluate("Array.from(document.querySelectorAll('#cards article')).map(a=>current.rows.find(r=>r.task===a.dataset.task).key)")
            hits = [k for k in marked if k.startswith(gid) and (set(marked[k]) & set(FIRST) if code == "first" else code in marked[k])]
            assert sorted(keys) == sorted(hits) and hits, (code, gid, keys, hits)
            assert p.evaluate("Array.from(document.querySelectorAll('#cards article')).every(a=>a.querySelector('.flagbox li'))")
            assert not p.evaluate("document.getElementById('hint').hidden")
            if code.startswith("s_") and code != "s_asset":
                assert p.evaluate("document.querySelectorAll('#cards details.moved[open]').length") >= 1
            seen += len(keys)
        # With the box unchecked the whole family is shown again.
        p.uncheck("#only")
        assert p.evaluate("document.querySelectorAll('#cards article').length===current.rows.length && document.getElementById('hint').hidden")
        p.check("#only")
        filters[code] = dict(want, cards_checked=seen)
    p.select_option("#kind", "r:first")
    p.evaluate("draw(visible[1].id)")
    wait(READY)
    p.screenshot(path=str(OUT / "review_filter_browser.png"), full_page=True)
    p.locator(".chips button[data-code=m_tape]").click()
    assert p.evaluate("document.getElementById('kind').value") == "r:m_tape" and p.evaluate("visible.length") == reasons["m_tape"]["families"]
    # The answers to the common points and the table of the comments; a row opens the family of the comment.
    assert p.evaluate("document.querySelectorAll('#commonbody p.cq').length") == 1 and p.evaluate("document.getElementById('common').open")
    p.locator("#trace summary").click()
    rows = p.evaluate("Array.from(document.querySelectorAll('#tracebody tbody tr')).map(tr=>[tr.cells[1].textContent,tr.cells[5].textContent,tr.cells[6].textContent])")
    assert len(rows) == 5 and all(key in demos and "comment" in marked[key] for key, _, _ in rows)
    assert all((state == "궤적 없음") != demos[key]["released"] for key, _, state in rows)
    p.locator("#tracebody tbody tr").nth(3).locator("a").click()
    assert p.evaluate("current.id") == rows[3][0][:11] and p.evaluate("document.getElementById('kind').value") == "r:comment"
    assert p.evaluate("Array.from(document.querySelectorAll('#cards article')).map(a=>current.rows.find(r=>r.task===a.dataset.task).key)").count(rows[3][0]) == 1
    p.locator("#trace summary").click()
    p.locator("#clear").click()
    assert p.evaluate("visible.length") == 210 and p.evaluate("document.getElementById('onlybox').hidden")
    kinds = {}
    for tag in p.evaluate("Object.keys(labels)"):
        p.select_option("#kind", tag)
        kinds[tag] = p.evaluate("visible.length")
        assert kinds[tag] == p.evaluate(f"groups.filter(g=>g.split==='{tag}').length")
    assert kinds == dict(validation=70, test=140), kinds
    p.select_option("#kind", "")
    categories = p.evaluate("Array.from(document.querySelectorAll('#category option')).slice(1).map(o=>o.value)")
    assert len(categories) == 7
    for name in categories:
        p.select_option("#category", name)
        assert p.evaluate("visible.length") == 30, name
    p.select_option("#category", "")
    # Families opened in full: the first, one with a changed scene, the middle and the last.
    opened = []
    moved = p.evaluate("groups.find(g=>g.sections.some(s=>s.moved)).id")
    for gid in dict.fromkeys((p.evaluate("groups[0].id"), moved, p.evaluate("groups[105].id"), p.evaluate("groups[209].id"))):
        p.evaluate(f"draw({json.dumps(gid)})")
        wait(READY)
        n = p.evaluate("current.rows.filter(r=>r.video).length")
        sizes = p.evaluate("Array.from(document.querySelectorAll('#cards article input[type=range]')).map(e=>+e.max+1)")
        steps = p.evaluate("current.rows.filter(r=>r.video).map(r=>r.steps.length)")
        assert sizes == steps and all(s > 5 for s in sizes) and p.evaluate("players.length") == n, (sizes, steps)
        assert p.evaluate("document.querySelectorAll('#cards article').length===current.rows.length")
        assert p.evaluate("document.querySelectorAll('#cards section.scene').length===4")
        boxes = p.evaluate("document.querySelectorAll('#cards details.moved').length")
        assert boxes == p.evaluate("current.sections.filter(s=>s.moved).length")
        if boxes:
            p.locator("#cards details.moved summary").first.click()
            wait("Array.from(document.querySelectorAll('#cards details.moved img')).every(i=>i.complete&&i.naturalWidth===224)")
        opened.append(dict(id=gid, cards=p.evaluate("current.rows.length"), players=n, moved_scenes=boxes))
    start_id = opened[0]["id"]
    p.evaluate(f"draw({json.dumps(start_id)})")
    wait(READY)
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
    p.locator("#title").click()
    p.keyboard.press("ArrowRight")
    assert p.evaluate("current.id") == p.evaluate("groups[1].id")
    p.keyboard.press("ArrowLeft")
    assert p.evaluate("current.id") == start_id
    p.locator("article .review summary").first.click()
    p.locator("article textarea").first.fill("browser check")
    with p.expect_download() as d:
        p.locator("#export").click()
    saved = json.loads(Path(d.value.path()).read_text())
    assert d.value.suggested_filename == "three_object_selective_v10_feedback.json"
    assert saved["dataset"] == "three-object-selective-v10" and saved["feedback"][0]["comment"] == "browser check"
    assert saved["feedback"][0]["key"] in demos and saved["feedback"][0]["family"] == start_id
    p.select_option("#kind", "feedback")
    assert p.evaluate("visible.length") == 1
    p.select_option("#kind", "")
    p.evaluate("notes={};persist()")
    # The list of all families, and a family opened from it.
    p.locator("#list summary").click()
    wait("document.querySelectorAll('#list tbody tr').length===210")
    listed = p.evaluate("Array.from(document.querySelectorAll('#list tbody tr')).map(tr=>[tr.cells[0].textContent,tr.cells[4].textContent,tr.cells[5].textContent])")
    assert [a for a, _, _ in listed] == p.evaluate("groups.map(g=>g.id)") and sum(int(b.split("/")[1]) for _, b, _ in listed) == 1617
    assert sum(1 for _, _, marks in listed if marks) == len({k[:11] for k, c in marked.items() if c})
    target = listed[100][0]
    p.locator("#list tbody tr").nth(100).locator("a").click()
    assert p.evaluate("current.id") == target
    p.evaluate(f"draw({json.dumps(start_id)})")
    wait(READY)
    n = opened[0]["players"]
    for i in range(n):
        p.evaluate(f"document.querySelectorAll('article input[type=range]')[{i}].value=Math.round(players[{i}].count*0.6);"
                   f"document.querySelectorAll('article input[type=range]')[{i}].dispatchEvent(new Event('input'))")
    p.wait_for_timeout(300)
    p.screenshot(path=str(OUT / "review_browser.png"), full_page=True)
    p.close()
    return dict(file=PAGE, comments=len(rows), revised=reasons["first"], families=total, cards=len(shown), players=sum(1 for s in shown if s[1]), opened=opened, review_filters=filters, family_kinds=kinds,
                list_opens=target, seconds=dict(first_family_drawn=round(drawn, 1), first_family_playable=round(usable, 1), whole_file_read=round(whole, 1)),
                families_read_when_first_drawn=early)


def check_link(browser, errors):
    """A link with a family id opens that family, also one whose frames come late in the file."""
    p = browser.new_page(offline=True, viewport=dict(width=1700, height=1300))
    p.on("pageerror", lambda e: errors.append(str(e)))
    wait = waiter(p, errors)
    target = "L0-06-10-03"
    start = time.time()
    p.goto((OUT / PAGE).resolve().as_uri() + "#" + target, wait_until="commit", timeout=900000)
    wait("typeof current!=='undefined' && current!==null && document.querySelectorAll('#cards article').length>0", 900)
    assert p.evaluate("current.id") == target
    waited = p.evaluate("waiting.length")  # cards that stood without frames when the family was drawn
    wait(READY, 900)
    seconds = time.time() - start
    assert p.evaluate("players.length===current.rows.length && players.every(q=>q.count>5)")
    p.close()
    return dict(link=target, cards_waiting_for_frames_at_first=waited, seconds_until_playable=round(seconds, 1))


def main():
    errors = []
    record = json.loads((OUT / "review.json").read_text())
    meta = record["pages"][0]
    assert [m["file"] for m in record["pages"]] == [PAGE] and meta["bytes"] == (OUT / PAGE).stat().st_size
    demos = {json.loads(line)["key"]: json.loads(line) for line in (DATA / "demonstrations.jsonl").open()}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = check(browser, meta, errors, demos, record)
        print(page, flush=True)
        link = check_link(browser, errors)
        print(link, flush=True)
        browser.close()
    assert not errors, errors
    assert page["cards"] == 1617 and page["families"] == 210 and page["players"] == sum(d["released"] for d in demos.values())
    result = dict(page=page, link=link, families=210, cards=1617, players=page["players"], errors=errors, megabytes=round(meta["bytes"] / 1e6),
                  page_sha256={PAGE: meta["sha256"]}, screenshots=["review_browser.png", "review_filter_browser.png"])
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "logs/browser_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(dict(families=210, cards=1617, players=result["players"], errors=len(errors), megabytes=result["megabytes"], seconds=page["seconds"]))


if __name__ == "__main__":
    main()
