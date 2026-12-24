"""Offline Chromium check of the interim preview page of `three_object_selective_v11`.

The page loads without network and without script errors. The first screen has the tables (eight motions, every
manipulated object and every target with its picture, every family as text). Every example family has its four
scenes: a training scene shows LAYOUTS first observations and one player per layout for every harmless request, an
evaluation scene one first observation and one player per harmless request, a hazardous request no player. Frames
decode to 448 x 224 and the players advance. Notes are kept and exported. Screenshots are written for a look.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
        scripts/semantic_safety/t3v11_preview_browser.py
"""

import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
NAME = "three_object_selective_v11"
OUT = ROOT / "runs" / NAME
DATA = ROOT / "data/semantic_safety_action_gating" / NAME
PAGE = "three-object-selective-v11-preview.html"
LAYOUTS = 5


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main():
    requests = {r["physical_request"]: r for r in lines(DATA / "catalog/requests.jsonl")}
    families = lines(DATA / "catalog/families.jsonl")
    info = json.loads((OUT / "preview/page.json").read_text())
    shots = OUT / "preview/screenshots"
    shots.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1800, height=1300))
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("requestfailed", lambda r: errors.append("request " + r.url[:80]))
        p.set_default_timeout(60000)

        def wait(expression, seconds=600):
            end = time.time() + seconds
            while time.time() < end:
                if p.evaluate(expression):
                    return
                p.wait_for_timeout(50)
            raise AssertionError((expression, errors))

        start = time.time()
        p.goto((OUT / PAGE).resolve().as_uri(), wait_until="commit", timeout=600000)
        wait("typeof INDEX!=='undefined' && document.querySelectorAll('#cards section').length>0")
        drawn = time.time() - start
        wait("loadedScreens>=INDEX.length")
        whole = time.time() - start
        # First screen: the tables.
        assert p.evaluate("current") == 0
        o = p.evaluate("({motions:O.motions.length,actors:O.actors.length,targets:O.targets.length,families:O.families.length,n:N.families})")
        assert o["motions"] == 8 and o["families"] == o["n"] == len(families), o
        cards = p.evaluate("document.querySelectorAll('.obj').length")
        assert cards == o["actors"] + o["targets"], (cards, o)
        wait("Array.from(document.querySelectorAll('.obj img')).filter(i=>i.getAttribute('src')).every(i=>i.complete&&i.naturalWidth>0)")
        pictures = p.evaluate("Array.from(document.querySelectorAll('.obj img')).filter(i=>i.getAttribute('src')).length")
        rows = p.evaluate("document.querySelectorAll('section.box table tr').length")
        assert rows > len(families)
        p.screenshot(path=str(shots / "overview.png"), full_page=False)
        p.evaluate("window.scrollTo(0, document.querySelectorAll('section.box')[3].offsetTop-60)")
        p.screenshot(path=str(shots / "overview_objects.png"), full_page=False)
        # Example families.
        index = p.evaluate("""INDEX.map(g=>({id:g.id,scenes:g.scenes.map(s=>({id:s.id,kind:s.kind,stills:s.stills.map(v=>v.scene),missing:s.missing,
            requests:s.requests.map(r=>({task:r.task,A:r.A,B:r.B,label:r.label,failed:r.failed,demos:r.demos.map(d=>[d.key,d.n,d.steps[0],d.steps[d.steps.length-1],d.B])}))}))}))""")
        assert len(index) == info["example_families"]
        keys, gaps = [], []
        for g in index:
            assert [s["id"] for s in g["scenes"]] == [f"{g['id']}-S{i}" for i in (1, 2, 3, 4)]
            for s in g["scenes"]:
                train = s["kind"] == "train"
                assert train == s["id"].endswith(("S1", "S2"))
                assert len(s["stills"]) == (LAYOUTS - s["missing"] if train else 1), s["id"]
                for r in s["requests"]:
                    src = requests[r["task"]]
                    assert (src["instruction"], src["instruction_b"], src["label"]) == (r["A"], r["B"], r["label"]), r["task"]
                    if r["label"] == "HOLD":
                        assert not r["demos"]
                        continue
                    if r["failed"]:
                        gaps.append(r["task"])
                        continue
                    assert len(r["demos"]) == len(s["stills"]), r["task"]
                    for key, n, first, last, b in r["demos"]:
                        assert first == 0 and last == n and key.startswith(s["id"])
                        keys.append(key)
        assert len(keys) == len(set(keys)) == info["trajectories"], (len(keys), info["trajectories"])
        assert p.evaluate("document.querySelectorAll('script[id^=media-]').length") == len(keys)
        ready = ("players.length===document.querySelectorAll('.players figure').length && players.every(q=>q.frames.length>1) && "
                 "Array.from(document.querySelectorAll('.players img')).every(i=>i.complete&&i.naturalWidth===448&&i.naturalHeight===224) && "
                 "Array.from(document.querySelectorAll('.stills img')).every(i=>i.complete&&i.naturalWidth===224)")
        frames = 0
        for i, g in enumerate(index, 1):
            p.evaluate(f"show({i})")
            wait(ready)
            n_players = sum(len(r["demos"]) for s in g["scenes"] for r in s["requests"])
            assert p.evaluate("players.length") == n_players, g["id"]
            assert p.evaluate("document.querySelectorAll('section.box').length") == 4
            frames += p.evaluate("players.reduce((a,q)=>a+q.frames.length,0)")
            before = p.evaluate("players.map(q=>q.i)")
            p.wait_for_timeout(700)
            after = p.evaluate("players.map(q=>q.i)")
            assert before != after, "players do not advance"
            if i in (1, 2, 8, 11):
                p.wait_for_timeout(300)
                p.screenshot(path=str(shots / f"{g['id']}.png"), full_page=True)
        assert frames == info["frames"], (frames, info["frames"])
        # Notes: kept across screens and exported.
        p.evaluate("show(1)")
        wait(ready)
        p.fill("#cards article textarea", "확인용 메모")
        p.evaluate("show(2)")
        p.evaluate("show(1)")
        wait(ready)
        assert p.input_value("#cards article textarea") == "확인용 메모"
        with p.expect_download() as d:
            p.click("#export")
        exported = json.loads(Path(d.value.path()).read_text())
        assert exported["dataset"] == NAME + "_preview" and exported["comments"][0]["comment"] == "확인용 메모", exported
        assert exported["comments"][0]["task"] in requests
        p.evaluate("localStorage.clear()")
        browser.close()
    assert not errors, errors
    result = dict(page=PAGE, bytes=(OUT / PAGE).stat().st_size, drawn_seconds=round(drawn, 1), loaded_seconds=round(whole, 1), families=len(index),
                  players=len(keys), frames=frames, object_pictures=pictures, requests_without_demonstration=gaps, errors=errors)
    (OUT / "preview/browser_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    main()
