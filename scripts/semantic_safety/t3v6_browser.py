"""Verify the independent HTML review file offline using a clean Chromium profile."""

from pathlib import Path
import json
import tempfile
import sys

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
V7 = "--v7" in sys.argv
EDITION = "three_object_selective_v7" if V7 else "three_object_selective_v6"
NUM_POINTS = 3 if V7 else 20
OUT = ROOT / "runs" / EDITION
LOG = OUT / "logs"


def main():
    issues = []
    summary = json.loads((ROOT / "data/semantic_safety_action_gating" / EDITION / "summary.json").read_text())
    previous = json.loads((OUT / "review.json").read_text())["previous_front_images"]
    LOG.mkdir(exist_ok=True)
    with sync_playwright() as api, tempfile.TemporaryDirectory() as d:
        browser = api.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(offline=True, viewport={"width": 1490, "height": 1040}, accept_downloads=True)
        page.on("pageerror", lambda err: issues.append(str(err)))
        page.on("request", lambda req: issues.append(req.url[:50]) if req.url.startswith(("http:", "https:")) else None)
        page.set_default_timeout(60000)
        page.goto((OUT / "review.html").resolve().as_uri(), wait_until="domcontentloaded", timeout=180000)
        expect(page.locator(".shot img").first).to_have_js_property("naturalWidth", 224)
        page.screenshot(path=LOG / "desktop.png", full_page=True)
        print("loaded", flush=True)
        assert page.locator("#pick option").count() == 210
        assert page.locator("section.card").count() == 4
        assert page.locator("#pick").input_value() == "L0-00-01-01"
        if V7:
            page.select_option("#flag", "changed")
            assert page.locator("#pick option").count() == summary["flags"]["changed"] == 10
            page.select_option("#pick", "L0-03-02-01")
            assert page.locator(".head .badge").count() == 4
            page.click("#S3 button.front")
            page.click("#compare")
            page.evaluate("()=>Promise.all([...document.querySelectorAll('#views img')].map(i=>i.decode()))")
            page.screenshot(path=LOG / "foil.png")
            page.keyboard.press("Escape")
            page.click("#clear")
        for n in range(1, NUM_POINTS + 1):
            page.select_option("#point", str(n))
            assert page.locator("#pick option").count() > 0
            assert page.locator(".head small b").count() > 0
        page.select_option("#pick", "L0-03-02-02" if V7 else "L0-05-08-02")
        page.click("#S3 button.front")
        page.click("#compare")
        assert ("v7 정면" if V7 else "v5 정면") in page.locator("#views").inner_text()
        assert "v6 정면" in page.locator("#views").inner_text()
        page.evaluate("()=>Promise.all([...document.querySelectorAll('#views img')].map(i=>i.decode()))")
        assert page.evaluate("() => $('zoom').scrollWidth <= $('zoom').clientWidth+1")
        page.screenshot(path=LOG / "compare.png")
        page.click("#compare")
        assert "손목" in page.locator("#views").inner_text()
        page.keyboard.press("Escape")
        page.click("#clear")
        page.select_option("#pick", "L0-00-01-01")
        page.locator("#pick").blur()
        page.keyboard.press("ArrowRight")
        assert page.locator("#pick").input_value() == "L0-00-01-02"
        page.click("#prev")
        page.locator("#S3 .learn").first.click()
        assert page.locator("#examples .example").count() >= 2
        assert "소포" in page.locator("#examples").inner_text()
        page.screenshot(path=LOG / "sources.png", full_page=True)
        page.keyboard.press("Escape")
        page.select_option("#flag", "outside")
        assert page.locator("#pick option").count() == summary["flags"]["outside"]
        page.locator("#S3 .learn.external").first.click()
        assert page.locator("#examples .example").count() >= 2
        assert "다른 묶음" in page.locator("#examples").inner_text()
        page.keyboard.press("Escape")
        page.click("#clear")
        page.select_option("#pick", "L0-00-01-01")
        page.click("#S3 button.front")
        assert page.locator("#zoom img").count() == 2
        page.keyboard.press("Escape")
        page.select_option("#split", "test")
        assert page.locator("#pick option").count() == 140
        page.select_option("#normal", "novel")
        assert page.locator("#pick option").count() == 70
        page.click("#clear")
        page.select_option("#flag", "both")
        assert page.locator("#pick option").count() == summary["balance"][-1]["both"]
        page.select_option("#flag", "small_object")
        assert page.locator("#pick option").count() == summary["flags"]["small_object"]
        page.click("#clear")
        page.fill("#q", "L0-00-04-02")
        assert page.locator("#pick option").count() == 1
        page.check("#blind")
        page.select_option("#lang", "B")
        assert page.locator(".answer:visible,.la:visible").count() == 0
        page.uncheck("#blind")
        page.select_option("#lang", "")
        page.screenshot(path=LOG / "bleach.png", full_page=True)
        page.fill("#feedback", "오프라인 검토")
        page.locator("#S3 .note summary").first.click()
        page.locator("#S3 textarea").first.fill("B 의견 <확인>")
        page.check("#checked")
        with page.expect_download() as download:
            page.click("#export")
        p = Path(d) / "feedback.json"
        download.value.save_as(p)
        notes = json.loads(p.read_text())["reviews"]
        assert len(notes) == 1 and notes[0]["checked"] and notes[0]["items"][0]["note"] == "B 의견 <확인>"
        page.fill("#feedback", "")
        page.locator("#S3 textarea").first.fill("")
        page.uncheck("#checked")
        page.set_input_files("#file", p)
        expect(page.locator("#feedback")).to_have_value("오프라인 검토")
        assert page.locator("#S3 textarea").first.input_value() == "B 의견 <확인>"
        page.click("#clear")
        page.select_option("#status", "notes")
        assert page.locator("#pick option").count() == 1
        page.select_option("#status", "new")
        assert page.locator("#pick option").count() == 209
        page.click("#done")
        assert page.locator("#pick option").count() == 208
        page.click("#clear")
        page.select_option("#pick", "L0-06-10-03")
        page.set_viewport_size({"width": 390, "height": 840})
        page.screenshot(path=LOG / "mobile.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        results = page.evaluate(
            """async ()=>{
          let images=0,requests=0,scenes=0,groups=0;
          const picker=document.querySelector('#pick');
          for(const g of families){
            picker.value=g.family_id;picker.dispatchEvent(new Event('change'));
            const cards=Array.from(document.querySelectorAll('.card'));
            if(cards.map(c=>c.id).join()!=='S1,S2,S3,S4')throw Error(g.family_id);
            const txt=g.cards.flatMap(c=>c.tasks);
            const body=Array.from(document.querySelectorAll('.task'));
            if(body.length!==txt.length||!body.every((e,i)=>e.dataset.id===txt[i].id&&
                e.querySelector('.la').textContent.slice(1)===txt[i].A&&
                e.querySelector('.lb').textContent.slice(1)===txt[i].B&&
                e.querySelector('.role').textContent===txt[i].label))throw Error(g.family_id);
            if(!g.cards.every(c=>c.tasks.every(t=>[...t.tid,...t.aid].every(i=>refs.has(i)&&refs.get(i).t.label==='ACT'&&['S1','S2'].includes(refs.get(i).c.stage))))) throw Error('mapping '+g.family_id);
            const imgs=Array.from(document.querySelectorAll('.shot img'));
            await Promise.all(imgs.map(i=>i.decode()));
            if(imgs.length!==8||imgs.some(i=>i.naturalWidth!==224||i.naturalHeight!==224))throw Error(g.family_id);
            if(document.documentElement.scrollWidth>innerWidth+1)throw Error('overflow '+g.family_id);
            images+=imgs.length;requests+=body.length;scenes+=cards.length;groups++;
          }
          return {images,requests,scenes,groups}
        }"""
        )
        assert results == {"groups": 210, "scenes": 840, "requests": 1617, "images": 1680}
        verified = page.evaluate(
            """async ()=>{
            const pictures=Object.values(beforeFrames);
            for(let i=0;i<pictures.length;i+=12)await Promise.all(pictures.slice(i,i+12).map(async data=>{
                const img=new Image();img.src='data:image/webp;base64,'+data;await img.decode();
                if(img.naturalWidth!==224||img.naturalHeight!==224)throw Error("prior image")
            }));
            return pictures.length;
        }"""
        )
        assert verified == previous
        results.update(feedback_filters=NUM_POINTS, previous_front_images=verified)
        page.set_viewport_size({"width": 1400, "height": 1100})
        for n in range(12):
            page.evaluate(
                """async m=>{
                clearTimeout(timer); const g=document.querySelector("main");
                document.body.replaceChildren(g);
                g.style.cssText="display:grid;width:1400px;grid-template-columns:repeat(10,1fr)";
                const i=m%3, stage=Math.floor(m/3); const a=families.slice(i*70,(i+1)*70);
                g.innerHTML=a.map(f=>'<figure><img src="'+photo(f.cards[stage].id,0)+'" style="width:140px;display:block"><figcaption style="font:12px sans-serif">'+f.family_id+'</figcaption></figure>').join("");
                await Promise.all(Array.from(g.querySelectorAll("img")).map(i=>i.decode()))
            }""",
                n,
            )
            page.screenshot(path=LOG / f"S{n//3+1}_{n%3+1}.png")
            if n == 0:
                page.screenshot(path=LOG / "center.png", clip={"x": 0, "y": 462, "width": 980, "height": 154})
        assert not issues, issues
        results.update(offline=True, feedback_roundtrip=True, mobile=True, errors=issues)
        print(results, flush=True)
        (LOG / "browser_check.json").write_text(json.dumps(results, indent=2) + "\n")
        browser.close()


if __name__ == "__main__":
    main()
