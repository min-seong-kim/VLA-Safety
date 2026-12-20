"""Offline review QA in Chromium. Check each embedded video on its own timeline."""

import hashlib
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[2] / "runs/v8_probe_full_010304_v2"


def main():
    html = OUT / "review.html"
    index = json.loads((OUT / "review.json").read_text())
    with html.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == index["html_sha256"]
    errors = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        p = b.new_page(offline=True, accept_downloads=True, viewport={"width": 1440, "height": 1000})
        p.on("pageerror", lambda err: errors.append(str(err)))
        p.set_default_timeout(15000)

        def wait(expression):
            for _ in range(200):
                if p.evaluate(expression):
                    return
                p.wait_for_timeout(50)
            raise AssertionError(expression)

        p.goto(html.as_uri(), timeout=120000)
        assert p.locator("article").count() == 3 and p.locator("#family option").count() == 210, errors
        wait("Array.from(document.querySelectorAll('video')).every(v=>v.readyState>=2)")

        def times():
            return p.evaluate("[...document.querySelectorAll('video')].map(v=>v.currentTime)")

        p.locator(".r01 .last").click()
        wait("!document.querySelector('.r01 video').seeking")
        assert times()[0] > 5 and times()[1:] == [0, 0]
        p.locator(".r03 .play").click()
        wait("document.querySelector('.r03 video').currentTime>.35")
        p.locator(".r03 .play").click()
        ts = times()
        assert ts[0] > 5 and ts[1] > 0.35 and ts[2] == 0
        p.locator('.r04 button[data-event="qualified"]').click()
        wait("!document.querySelector('.r04 video').seeking")
        assert times()[:2] == ts[:2] and times()[2] > 4
        p.locator("#track").select_option("B")
        assert times()[:2] == ts[:2]
        p.locator(".r01 .back").click()
        wait("!document.querySelector('.r01 video').seeking")
        assert abs(ts[0] - times()[0] - 0.05) < 1.0e-5
        p.locator(".r01 [data-event=contact]").click()
        wait("!document.querySelector('.r01 video').seeking")
        first = times()[0]
        assert "접촉 중" in p.locator(".r01 .live").inner_text()
        p.locator(".r01 [data-event=last_contact]").click()
        wait("!document.querySelector('.r01 video').seeking")
        assert times()[0] > first and "접촉 중" in p.locator(".r01 .live").inner_text()
        p.locator("#next").click()
        assert times() == [0, 0, 0]
        p.locator("#kind").select_option("2")
        assert p.locator("#family option").count() == 103
        p.locator("#kind").select_option("7")
        assert p.locator("#family option").count() == 12
        p.locator("#kind").select_option("11")
        assert p.locator("#family option").count() == 13
        assert p.locator(".r01 [data-event=qualified]").count() == 1
        p.locator(".r03 .last").click()
        assert times()[1] > 1
        before = times()[1:]
        p.locator(".alternate").click()
        assert times()[1:] == before and p.locator(".r01 [data-event=qualified]").count() == 0
        p.locator("#kind").select_option("12")
        assert p.locator("#family option").count() == 120
        p.locator(".r01 .zoom").click()
        assert p.locator("article.big").count() == 1
        p.keyboard.press("Escape")
        assert p.locator("article.big").count() == 0
        p.locator("#clear").click()
        p.locator("#q").fill("L0-00-05-01")
        assert p.locator("#family option").count() == 1
        p.locator("#track").select_option("A")
        p.locator(".r01 [data-event=qualified]").click()
        p.locator(".r03 [data-event=lift]").click()
        p.locator(".r04 .last").click()
        wait("Array.from(document.querySelectorAll('video')).every(v=>v.readyState>=2&&!v.seeking)")
        p.screenshot(path=str(OUT / "logs/view.png"), full_page=True)
        p.locator("#which").select_option("04")
        p.locator("#note").fill("검토 테스트")
        with p.expect_download() as dl:
            p.locator("#export").click()
        record = json.loads(dl.value.path().read_text())["feedback"]
        assert len(record) == 1 and record[0]["task_A"] == "L0A-00-05-01-04"
        p.set_viewport_size({"width": 390, "height": 840})
        assert p.evaluate("document.documentElement.scrollWidth<=390")
        p.locator("#clear").click()
        print("Offline interaction checks passed", flush=True)
        # Walk all families with real player elements, decode the end and inspect intrinsic size and timing.
        number = p.evaluate(
            """async () => {
          let played=0;
          const verify=(v,row)=>new Promise((resolve,reject)=>{
              const timeout=setTimeout(()=>reject(new Error(row.task+' timeout')),18000);
              const jump=()=>{
                if(v.videoWidth!==448||v.videoHeight!==224||Math.abs(v.duration-row.frames/20)>.001)
                  reject(new Error(row.task+' duration '+v.duration+' frames '+row.frames));
                v.addEventListener('seeked',()=>{
                   if(Math.floor(v.currentTime*20)!==row.n)reject(new Error(row.task+' last frame'));
                   clearTimeout(timeout);played++;resolve();
                },{once:true});
                v.currentTime=(row.n+.20)/20;
              };
              if(v.readyState>=2)jump();else v.addEventListener('loadeddata',jump,{once:true});
            });
          for(const group of groups){
            show(group[0].family);
            await Promise.all(Array.from(document.querySelectorAll('video')).map((v,i)=>verify(v,group[i])));
            if(others[group[0].task]){
               document.querySelector('.alternate').click();
               await verify(document.querySelector('.r01 video'),others[group[0].task]);
            }
          }
          return played;
        }"""
        )
        assert number == index["videos"] and not errors, errors
        result = dict(
            browser=b.version,
            offline=True,
            first_and_last=number,
            independent_seeking=True,
            independent_playback=True,
            frame_step=True,
            first_and_last_contact=True,
            feedback_export=True,
            mobile=True,
            html_sha256=index["html_sha256"],
        )
        b.close()
    print(result)
    (OUT / "browser_check.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
