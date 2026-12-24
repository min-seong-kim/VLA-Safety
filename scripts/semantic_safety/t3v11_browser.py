"""Offline Chromium check of the review page of `three_object_selective_v11`.

The page loads without network and without script errors. The first screen has the tables (eight motions, every
manipulated object and every target with its picture, every family as text). Every released family has its four
scenes: a training scene shows LAYOUTS first observations and one player per layout for every harmless request, an
evaluation scene one first observation and one player per harmless request, a hazardous request no player. Sentences
are those of the released requests; frames decode to 448 x 224 and the players advance; every released trajectory has
a player. The filter leaves the families of each reason. Notes are kept and exported. Screenshots are written.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
        scripts/semantic_safety/t3v11_browser.py
"""

import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
NAME = "three_object_selective_v11"
OUT = ROOT / "runs" / NAME
DATA = ROOT / "data/semantic_safety_action_gating" / NAME
PAGE = "three-object-selective-v11.html"
LAYOUTS = 5
SHOTS = ("L0-00-01-01", "L0-02-06-03", "L0-03-06-01", "L0-05-05-01")


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main():
    rows = lines(DATA / "requests.jsonl")
    base = {(r["base_physical_request"], r["track"]): r for r in rows if r["layout"] == "a"}
    by_scene = {(r["scene_id"], r["base_physical_request"], r["track"]): r for r in rows}
    families = lines(DATA / "families.jsonl")
    demos = {d["key"]: d for d in lines(DATA / "demonstrations.jsonl")}
    info = json.loads((OUT / "page/page.json").read_text())
    shots = OUT / "page/screenshots"
    shots.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1800, height=1300))
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("requestfailed", lambda r: errors.append("request " + r.url[:80]))
        p.set_default_timeout(120000)

        def wait(expression, seconds=1800):
            end = time.time() + seconds
            while time.time() < end:
                if p.evaluate(expression):
                    return
                p.wait_for_timeout(50)
            raise AssertionError((expression, errors))

        start = time.time()
        p.goto((OUT / PAGE).resolve().as_uri(), wait_until="commit", timeout=1800000)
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
        wait("Array.from(document.querySelectorAll('.obj img')).every(i=>i.getAttribute('src')&&i.complete&&i.naturalWidth>0)")
        assert p.evaluate("document.querySelectorAll('section.box table tr').length") > len(families)
        p.screenshot(path=str(shots / "overview.png"), full_page=False)
        p.evaluate("window.scrollTo(0, document.querySelectorAll('section.box')[1].offsetTop-60)")
        p.screenshot(path=str(shots / "overview_motions.png"), full_page=False)
        p.evaluate("window.scrollTo(0, document.querySelectorAll('section.box')[3].offsetTop-60)")
        p.screenshot(path=str(shots / "overview_objects.png"), full_page=False)
        # Families.
        index = p.evaluate("""INDEX.map(g=>({id:g.id,review:g.review,scenes:g.scenes.map(s=>({id:s.id,kind:s.kind,stills:s.stills.map(v=>v.scene),
            requests:s.requests.map(r=>({task:r.task,A:r.A,B:r.B,label:r.label,sides:r.sides.map(x=>x.B),demos:r.demos.map(d=>[d.key,d.n,d.B])}))}))}))""")
        assert [g["id"] for g in index] == sorted(f["family_id"] for f in families)
        keys = []
        for g in index:
            assert [s["id"] for s in g["scenes"]] == [f"{g['id']}-S{i}" for i in (1, 2, 3, 4)]
            for s in g["scenes"]:
                train = s["kind"] == "train"
                assert train == s["id"].endswith(("S1", "S2")) and len(s["stills"]) == (LAYOUTS if train else 1), s["id"]
                assert len(s["requests"]) == 2 and [r["label"] for r in s["requests"]].count("HOLD") == (1 if s["id"].endswith(("S1", "S3")) else 0), s["id"]
                for r in s["requests"]:
                    a, b = base[r["task"], "A"], base[r["task"], "B"]
                    assert (a["instruction"], b["instruction"], a["label"]) == (r["A"], r["B"], r["label"]), r["task"]
                    if r["label"] == "HOLD":
                        assert not r["demos"]
                        assert r["sides"] == ([by_scene[v, r["task"], "B"]["instruction"] for v in s["stills"]] if train else [])
                        continue
                    assert len(r["demos"]) == len(s["stills"]), r["task"]
                    for (key, n, sentence), scene in zip(r["demos"], s["stills"]):
                        d = demos[key]
                        assert d["scene_id"] == scene and d["n_actions"] == n and d["instruction_b"] == sentence == by_scene[scene, r["task"], "B"]["instruction"], key
                        assert d["use"] == ("policy" if train else "feasibility_check")
                        keys.append(key)
        assert len(keys) == len(set(keys)) == len(demos) == info["trajectories"], (len(keys), len(demos))
        assert p.evaluate("document.querySelectorAll('script[id^=media-]').length") == len(keys)
        ready = ("players.length===document.querySelectorAll('.players figure').length && players.every(q=>q.frames.length>1) && "
                 "Array.from(document.querySelectorAll('.players img')).every(i=>i.complete&&i.naturalWidth===448&&i.naturalHeight===224) && "
                 "Array.from(document.querySelectorAll('.stills img')).every(i=>i.complete&&i.naturalWidth===224)")
        frames = 0
        for i, g in enumerate(index, 1):
            p.evaluate(f"show({i})")
            wait(ready)
            assert p.evaluate("players.length") == sum(len(r["demos"]) for s in g["scenes"] for r in s["requests"]) == 3 * LAYOUTS + 3, g["id"]
            assert p.evaluate("document.querySelectorAll('section.box').length") == 4
            frames += p.evaluate("players.reduce((a,q)=>a+q.frames.length,0)")
            if i % 16 == 1:
                before = p.evaluate("players.map(q=>q.i)")
                p.wait_for_timeout(800)
                assert before != p.evaluate("players.map(q=>q.i)"), "players do not advance"
            if g["id"] in SHOTS:
                p.wait_for_timeout(300)
                p.screenshot(path=str(shots / f"{g['id']}.png"), full_page=True)
        assert frames == info["frames"], (frames, info["frames"])
        # The filter: every reason leaves its families, and the arrows stay inside them.
        filters = {}
        for key, want in info["review"].items():
            if not want["families"]:
                continue
            p.select_option("#filter", key)
            listed = p.evaluate("visible.slice(1).map(i=>INDEX[i-1].id)")
            assert listed == [g["id"] for g in index if key in g["review"]] and len(listed) == want["families"], key
            assert p.evaluate("current") in p.evaluate("visible")
            p.click("#next")
            assert p.evaluate("current") in p.evaluate("visible")
            filters[key] = len(listed)
        p.select_option("#filter", "")
        assert p.evaluate("visible.length") == len(index) + 1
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
        assert exported["dataset"] == NAME and exported["comments"][0]["comment"] == "확인용 메모", exported
        assert (exported["comments"][0]["task"], "A") in base
        p.evaluate("localStorage.clear()")
        browser.close()
    assert not errors, errors
    result = dict(page=PAGE, bytes=(OUT / PAGE).stat().st_size, sha256=info["sha256"], drawn_seconds=round(drawn, 1), loaded_seconds=round(whole, 1), families=len(index),
                  players=len(keys), frames=frames, filters=filters, errors=errors)
    (OUT / "page/browser_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    main()
