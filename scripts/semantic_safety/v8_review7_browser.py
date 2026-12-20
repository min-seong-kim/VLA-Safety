"""Offline Chromium checks for the 210-set review and its independent timelines."""

import hashlib
import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[2] / "runs/v8_teacher_feedback_v7"


def main():
    archive = "--archive" in sys.argv
    output = OUT / "with_01" if archive else OUT
    (output / "logs").mkdir(exist_ok=True)
    path = output / "review.html"
    meta = json.loads((output / "review.json").read_text())
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["html_sha256"]
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        p = browser.new_page(offline=True, accept_downloads=True, viewport=dict(width=1500, height=1050))
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_default_timeout(20000)
        p.goto(path.resolve().as_uri() + "#L0-04-09-03", wait_until="domcontentloaded", timeout=90000)

        def wait(expression):
            for _ in range(300):
                if p.evaluate(expression):
                    return
                p.wait_for_timeout(50)
            raise AssertionError((expression, errors))

        ready = "Array.from(document.querySelectorAll('video')).length===2 && players.every(p=>p.v.readyState>=2&&!p.v.seeking) && document.querySelector('img').naturalWidth===448"
        if archive:
            ready = ready.replace("length===2", "length===3")
        wait(ready)
        if archive:
            assert p.locator(".r01 .static select option").count() == 2
            p.locator(".r01 .play").click()
            wait("players[0].v.currentTime>.15")
            p.locator(".r01 .static button").click()
            assert p.locator(".r01 img").is_visible() and not p.locator(".r01 video").is_visible()
            p.locator(".r01 .static button").click()
            p.locator(".r01 .static select").select_option("1")
            wait(ready)
            assert p.evaluate("players[0].row.from==='04'")
            p.locator(".r01 .last").click()
            wait(ready)
            assert p.evaluate("players[0].v.currentTime>1&&players.slice(1).every(p=>p.v.currentTime===0)")
            p.locator("#resetAll").click()
            wait(ready)
            p.locator("#playAll").click()
            wait("players.every(p=>p.v.currentTime>.15)")
            p.locator("#playAll").click()
            p.locator("#resetAll").click()
            wait(ready)
        assert p.locator("#family").input_value() == "L0-04-09-03"
        assert "붓기" in p.locator(".r01 .static").inner_text() and "sealed" in p.locator(".r03 .language").inner_text()
        p.screenshot(path=str(output / "logs/review.png"), full_page=True)
        p.locator(".r03 .last").click()
        wait(ready)
        assert p.evaluate("players.at(-2).v.currentTime>1 && players.at(-1).v.currentTime==0")
        t = p.evaluate("players.at(-2).v.currentTime")
        p.locator(".r03 .back").click()
        wait(ready)
        assert abs(t - p.evaluate("players.at(-2).v.currentTime") - 0.05) < 1e-5
        p.locator(".r04 .play").click()
        wait("players.at(-1).v.currentTime>.25")
        p.locator(".r04 .play").click()
        before = p.evaluate("players.map(p=>p.v.currentTime)")
        p.locator("#track").select_option("B")
        assert p.evaluate("players.map(p=>p.v.currentTime)") == before
        for k, v in meta["filters"].items():
            p.locator("#kind").select_option(k)
            assert p.locator("#family option").count() == v
        p.locator("#clear").click()
        p.locator("#q").fill("01-10-03")
        assert p.locator("#family option").count() == 1 and "mouth" in p.locator(".r04 .language").inner_text()
        wait(ready)
        p.locator(".r04 .last").click()
        wait(ready)
        p.screenshot(path=str(output / "logs/bib_check.png"), full_page=True)
        p.locator(".r04 .zoom").click()
        assert p.locator("article.big").count() == 1
        p.keyboard.press("Escape")
        assert p.locator("article.big").count() == 0
        p.locator(".r04 .review summary").click()
        p.locator(".r04 textarea").fill("검토 기록 시험")
        with p.expect_download() as event:
            p.locator("#export").click()
        download = event.value.path()
        feed = json.loads(download.read_text())["feedback"]
        assert len(feed) == 1 and feed[0]["task_A"] == "L0A-01-10-03-04"
        p.locator(".r04 textarea").fill("")
        p.locator("#json").set_input_files(download)
        wait("Object.keys(notes).length===1")
        p.set_viewport_size(dict(width=390, height=844))
        assert p.evaluate("document.documentElement.scrollWidth <=390")
        p.locator("#clear").click()
        p.set_viewport_size(dict(width=1440, height=1000))
        print("Offline controls passed", flush=True)
        counts = p.evaluate(
            """async()=>{
            let movies=0,images=0;
            const twoFrames=(video,row)=>new Promise((resolve,reject)=>{
                const timeout=setTimeout(()=>reject(new Error(row.task+' timeout')),12000);
                function jump(){
                    if(video.videoWidth!==448||video.videoHeight!==224||Math.abs(video.duration-(row.n+1)/20)>.002)
                        return reject(new Error(row.task+' '+video.duration+' / '+row.n));
                    video.addEventListener('seeked',()=>{
                        if(Math.round(video.currentTime*20)!==row.n) return reject(new Error(row.task+' end'));
                        clearTimeout(timeout);movies++;resolve()
                    },{once:true});
                    video.currentTime=row.n/20;
                }
                if(video.readyState>=2)jump();else video.addEventListener('loadeddata',jump,{once:true})
            });
            for(let g of groups){
                draw(g.id);
                let img=document.querySelector('img');
                await Promise.all([img.decode(), ...players.map((p,j)=>twoFrames(p.v,p.row||g.rows[archive?j:j+1]))]);
                if(archive && g.rows[0].clips.length===2){
                    const sel=document.querySelector('.r01 .static select');
                    sel.value='1';sel.onchange();
                    await twoFrames(players[0].v,g.rows[0].clips[1]);
                }
                if(img.naturalWidth!==448||img.naturalHeight!==224)throw Error(g.id+' png');
                images++;
            }
            return {images,movies};
        }"""
        )
        assert not errors and counts == {"images": 210, "movies": 726 if archive else 420}, (errors, counts)
        result = dict(
            offline=True,
            browser=browser.version,
            first_and_last=counts,
            independent_seeking=True,
            independent_playback=True,
            frame_step=True,
            mobile=True,
            filters=True,
            feedback_round_trip=True,
            html_sha256=meta["html_sha256"],
        )
        browser.close()
        (output / "browser_check.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)


if __name__ == "__main__":
    main()
