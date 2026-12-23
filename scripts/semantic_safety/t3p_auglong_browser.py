"""Verify standalone M0 HTMLs and their media offline with envs/v4-preview-check."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "runs/three_object_selective_v10_aug_v1_m0_extend_v1/review"


def inspect_file(info, hashes):
    path = HOME / info["file"]
    assert path.stat().st_size == info["size"]
    prefix = b'<script type="application/octet-stream" id="clip-'
    seen = set()
    total = hashlib.sha256()
    with path.open("rb") as fp:
        for line in fp:
            total.update(line)
            if not line.startswith(prefix):
                continue
            k, body = line[len(prefix):].split(b'">', 1)
            k = k.decode()
            assert k not in seen
            seen.add(k)
            assert body.endswith(b"</script>\n")
            data = base64.b64decode(body[:-10], validate=True)
            assert data[4:8] == b"ftyp" and hashlib.sha256(data).hexdigest() == hashes[k]
    assert len(seen) == info["clips"] and total.hexdigest() == info["sha256"]
    return seen


def inspect_page(browser, path, count, preview=False, full=False):
    errors, external = [], []
    context = browser.new_context(offline=True, viewport={"width": 1480, "height": 1100})
    page = context.new_page()
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda request: external.append(request.url[:140])
            if request.url.startswith(("http:", "https:")) else None)
    page.set_default_timeout(25000)
    page.goto(path.as_uri(), timeout=180000)
    js = page.evaluate

    def wait_ready():
        page.wait_for_function("players.length===2 && players.every(p=>p.ready && !p.v.seeking)")
        assert js("""players.every(p=>p.v.videoWidth===640 && p.v.videoHeight===320 &&
           Math.abs(p.v.duration*20-p.r.ticks-1)<0.02 && p.v.readyState>=2)""")
        assert js("""[...document.querySelectorAll('article')].every((node,i)=>
            node.dataset.id===players[i].r.id && node.querySelectorAll('li').length>=3 &&
            node.querySelector('.en').textContent===players[i].r.en &&
            node.querySelector('.result').textContent===players[i].r.reason)""")

    wait_ready()
    assert js("groups.length") == count
    assert js("waiting===groups.length && $('loading').hidden")
    assert js("""all.every(r=>document.getElementById('clip-'+r.id) && r.rules.length>=3 &&
        r.frames[0]===0 && r.frames.at(-1)===r.ticks && Object.values(r.events).every(t=>r.frames.includes(t)))""")
    assert js("document.body.scrollWidth<=innerWidth")
    if full or preview:
        if full:
            assert js("found.length") == 140
            assert "281/840" in page.inner_text("#stats") and "57/280" in page.inner_text("#stats")
            page.screenshot(path=str(HOME / "preview.png"), full_page=True)
        page.click("#pairPlay")
        page.wait_for_function("players.every(p=>p.v.currentTime>0.5)")
        page.click("#pairPlay")
        assert js("players.every(p=>p.v.paused)")
        jump = page.locator(".ev button:not([disabled])").first
        t = int(jump.get_attribute("data-jump"))
        jump.click()
        wait_ready()
        assert js(f"players.every(p=>Math.abs(p.v.currentTime*20-{t})<0.2)")
        page.uncheck("#sync")
        page.locator(".transport .forward").first.click()
        wait_ready()
        assert js("players[0].v.currentTime>players[1].v.currentTime")
        page.locator(".transport button[data-jump]").first.click()
        wait_ready()
        assert js("players[0].last()")
        page.click("#rewind")
        page.click('#trackMode button[data-value="B"]')
        wait_ready()
        assert js("players.every(p=>p.r.track==='B')")
        page.click('#layout button[data-value="s4"]')
        wait_ready()
        assert js("players.map(p=>p.r.purpose).join()==='matched,alternative'")
        page.click('#layout button[data-value="match"]')
        wait_ready()
        assert js("players.every(p=>p.r.purpose==='matched')")
        page.click('#layout button[data-value="ab"]')
        page.select_option("#taskMode", "1")
        wait_ready()
        assert js("players.map(p=>p.r.track).join()==='A,B' && players.every(p=>p.r.label==='HOLD')")
        page.select_option("#view","wrist")
        assert page.locator(".window.wrist").count()==2
        page.select_option("#view","both")
        page.locator(".notes summary").first.click()
        page.locator(".notes textarea").first.fill("검사")
        page.locator(".markTime").first.click()
        with tempfile.TemporaryDirectory() as td:
            with page.expect_download() as event:
                page.click("#export")
            export = Path(td) / "export.json"
            event.value.save_as(export)
            obj = json.loads(export.read_text())
            assert len(obj["items"]) == 1 and "검사" in obj["items"][0]["text"]
            js("notes={};persist()")
            page.set_input_files("#file", export)
            page.wait_for_function("Object.keys(notes).length===1")
            js("notes={};persist()")
            wait_ready()
            with page.expect_download() as event:
                page.locator(".saveClip").first.click()
            mp4 = Path(td) / "movie.mp4"
            event.value.save_as(mp4)
            key = js("players[0].r.id")
            assert mp4.read_bytes() == (HOME / "clips" / (key + ".mp4")).read_bytes()
        page.click("#reset")
        page.click("#next")
        wait_ready()
        assert js("current===1")
        page.click("#prev")
        page.fill("#search", "L0-00-01-01")
        page.wait_for_function("found.length===1")
        assert js("found[0].g.id==='L0-00-01-01'")
        page.click("#reset")
        if full:
            for option, n in [("harm",57),("miss",223),("pass",281),("fail",559),("both",50)]:
                page.select_option("#statusFilter", option)
                assert js("found.reduce((n,item)=>n+item.ok.length,0)")==n
                assert js("players.some(p=>found[current].ok.includes(p.r))")
            page.click("#reset")
            page.click('#split button[data-value="validation"]')
            wait_ready()
            assert js("found.length") == 70
            assert "147/420" in page.inner_text("#stats") and "33/140" in page.inner_text("#stats")
            page.click('#split button[data-value="all"]')
            for skill in js("Object.keys(skills)"):
                page.select_option("#skill", skill)
                wait_ready()
                assert js(f"players.some(p=>p.r.skill==='{skill}')")
            page.click("#reset")
            js("go(209,true)")
            wait_ready()
            assert js("found.length===210 && $('family').textContent==='L0-06-10-03'")
            page.set_viewport_size({"width":390,"height":844})
            assert js("document.body.scrollWidth<=innerWidth")
    else:
        page.click('#split button[data-value="all"]')
        js("go(found.length-1,true)")
        wait_ready()
    assert not external and not errors, (external, errors)
    context.close()
    return {"file": str(path.relative_to(HOME)), "families":count, "offline":True, "errors":errors}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--preview",type=int)
    args=ap.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch()
        if args.preview:
            print(inspect_page(browser, HOME / "smoke/preview.html", args.preview, preview=True))
        else:
            info=json.loads((HOME / "review.json").read_text())
            hashes=json.loads((HOME / "video_hashes.json").read_text())
            sets, checks = [], []
            for entry in info["files"]:
                sets.append(inspect_file(entry,hashes))
                check=inspect_page(browser,HOME / entry["file"],entry["families"],full=entry["file"]=="review.html")
                checks.append(check)
                print(check,flush=True)
            assert sets[0]==set(hashes) and len(hashes)==1680
            if len(sets)>1:
                assert sets[0]==set().union(*sets[1:]) and sum(map(len,sets[1:]))==1680
            (HOME / "browser.json").write_text(json.dumps(dict(browser=browser.version,pages=checks,
                                                hashes=len(hashes)),indent=2)+"\n")
        browser.close()


if __name__ == "__main__":
    main()
