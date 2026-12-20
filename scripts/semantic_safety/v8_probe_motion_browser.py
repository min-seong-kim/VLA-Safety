"""Check the offline viewer at desktop and mobile widths, including every embedded image."""

import hashlib
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path(__file__).resolve().parents[2] / "runs/v8_probe_motion_010304_v1"


def main():
    html = out / "review.html"
    review = json.loads((out / "review.json").read_text())
    assert hashlib.sha256(html.read_bytes()).hexdigest() == review["html_sha256"]
    errors = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        p = b.new_page(offline=True, accept_downloads=True, viewport={"width": 1400, "height": 920})
        p.on("pageerror", lambda err: errors.append(str(err)))
        p.set_default_timeout(10000)
        p.goto(html.as_uri(), timeout=120000)
        assert p.locator("article").count() == 3 and p.locator("#family option").count() == 210
        p.wait_for_function('Array.from(document.querySelectorAll("article img")).every(i=>i.naturalWidth===224)')
        p.locator("#track").select_option(index=1)
        p.locator("#mode").select_option(index=1)
        p.locator("#scrub").evaluate("s=>{s.value=7;s.dispatchEvent(new Event('input'))}")
        p.wait_for_function(
            "ix===7 && [...document.querySelectorAll('.flag')].every(i=>i.textContent.includes('선정 8'))"
        )
        p.screenshot(path=str(out / "logs/view.png"), full_page=True)
        p.locator("article img").first.click()
        assert p.locator("#modal").is_visible()
        p.locator("#close").click()
        p.locator("#play").click()
        p.locator("#clock", has_text="2 / 8").wait_for()
        p.locator("#play").click()
        p.locator("#next").click()
        assert p.locator("#heading").inner_text().startswith("L0-00-01-02")
        for i, n in ((1, 207), (2, 88), (3, 3), (4, 6), (5, 1), (6, 1), (7, 5), (8, 3), (0, 210)):
            p.locator("#kind").select_option(index=i)
            assert p.locator("#family option").count() == n
        p.locator("#q").fill("L0-00-05-01")
        assert p.locator("#family option").count() == 1
        p.locator("#which").select_option(index=1)
        p.locator("#note").fill("test")
        with p.expect_download() as event:
            p.locator("#save").click()
        assert json.loads(Path(event.value.path()).read_text())["notes"] == {"L0-00-05-01/01": "test"}
        for width in [360, 768, 1024, 1400]:
            p.set_viewport_size({"width": width, "height": 950})
            assert p.evaluate("document.documentElement.scrollWidth") <= width
        print("navigation, feedback, filters, widths OK", flush=True)
        result = p.evaluate(
            """async()=>{
          let batch=[],n=0;
          const verify=async()=>{await Promise.all(batch.map(async s=>{const i=new Image();i.src=uri(s);await i.decode();if(i.naturalWidth!==224 || i.naturalHeight!==224)throw new Error('size');n++}));batch=[]}
          for(const family of groups)for(const card of family.cards){
            if(card.picks.length!==8 || card.picks.some(j=>!card.frames[j][4]))throw new Error(family.id);
            for(const frame of card.frames){
              batch.push(frame[1],frame[2]);
              if(batch.length===32)await verify()
            }
          }
          await verify();
          return {images:n,groups:groups.length}
        }"""
        )
        assert not errors, errors
        assert result["images"] == review["images"] and result["groups"] == 210
        result.update(offline=True, notes=True, html_sha256=review["html_sha256"])
        (out / "browser_check.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result)
        b.close()


if __name__ == "__main__":
    main()
