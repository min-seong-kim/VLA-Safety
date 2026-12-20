"""Check the exported, self-contained v3 reviewer in offline Chromium."""

from pathlib import Path
import json
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/three_object_selective_v3"
DATA = ROOT / "data/semantic_safety_action_gating/three_object_selective_v3"


def main():
    summary = json.loads((DATA / "summary.json").read_text())
    report = json.loads((OUT / "review.json").read_text())
    errors = []
    with sync_playwright() as sp:
        browser = sp.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(offline=True, viewport={"width": 1392, "height": 1020}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url[:50]) if r.url.startswith(("http:", "https:")) else None)
        page.set_default_timeout(60000)
        page.goto((OUT / "review.html").resolve().as_uri(), wait_until="domcontentloaded", timeout=300000)
        page.wait_for_function("document.querySelector('.media img')?.naturalWidth===448")
        items = page.evaluate(
            """()=>({
          scenes: Object.keys(V).length, requests: list.length*2, panels: I.panels.length,
          refs: Object.keys(I.refs).length, cross: I.pairs.length,
          allImages: Object.keys(V).every(s=>!!$('s-'+s)),
          videos: list.filter(q=>!!$('v-'+q.id)).length,
          correctVideo: list.every(q=>!!$('v-'+q.id)===(q.label==='ACT')),
          noOldHold: Object.keys(I.refs).every(k=>!!$('r-'+k)&&['03','04'].includes(k.slice(-2))),
          allSources: I.original.length,
          allCovered: new Set(I.panels.flatMap(p=>[...p.a,...p.b].map(r=>r[1]))).size,
          staticOnly: list.filter(q=>q.label==='HOLD').length,
          allAngles: I.panels.slice(0,I.summary.groups).every(p=>['a','b'].every(k=>p[k].slice(0,4).map(r=>r[0]).join('')==='S1S2S3S4')),
          filters: document.querySelectorAll('#tag option').length
        })"""
        )
        print(items, flush=True)
        for k in ["scenes", "requests", "panels"]:
            assert items[k] == report[k]
        assert items["scenes"] == items["allCovered"] == summary["scenes"]
        assert items["allAngles"] and items["correctVideo"] and items["noOldHold"] and items["allImages"]
        assert items["videos"] == report["act_videos"] and items["refs"] == report["reference_only"] == 420
        assert items["staticOnly"] == summary["n_hold_initial"] and items["allSources"] == 630
        assert items["cross"] == sum(summary["new_relations"].values())

        def wait_image():
            page.wait_for_function("Array.from(document.querySelectorAll('.media img')).every(i=>i.naturalWidth===448)")

        def video_test():
            page.locator("[data-play]").first.click()
            page.wait_for_function("document.querySelector('.screen video')?.currentTime>0")
            page.locator("[data-tick]").last.click()
            page.wait_for_function("document.querySelector('.screen video')?.currentTime>1")
            page.locator("[data-step]").first.click()
            page.locator("[data-first]").first.click()
            wait_image()

        page.screenshot(path=str(OUT / "review_preview.png"))
        video_test()
        page.locator("[data-ref]").first.click()
        page.wait_for_function("document.querySelector('#big video')?.currentTime>0")
        page.locator("#close").click()
        page.locator("#b").click()
        page.select_option("#track", "B")
        page.locator("#next").click()
        wait_image()
        page.select_option("#jump", str(items["panels"] - 1))
        wait_image()
        video_test()
        page.locator("[data-tab=cross]").click()
        page.select_option("#tag", "exact")
        page.select_option("#split", "test")
        assert page.evaluate("items.length") == summary["exact_B"]["test"]
        assert page.evaluate("items.every(it=>it.rel.exact_B)")
        assert page.locator(".req .eng").count() == 2
        assert len(set(page.locator(".req .eng").all_inner_texts())) == 1
        page.locator("#reset").click()
        page.locator("#search").fill("L0-02-01-02-04")
        page.wait_for_function("items.length>0&&items.every(it=>it.rel.group==='L0-02-01-02-04')")
        page.select_option("#set", "C3")
        wait_image()
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=str(OUT / "review_comparison.png"), full_page=True)
        page.locator("#reset").click()
        page.locator("[data-tab=all]").click()
        assert page.evaluate("items.length") * 2 == report["requests"]
        page.select_option("#tag", "quarantine")
        assert page.evaluate("items.length") == summary["n_quarantine_a"]
        page.locator("details.feedback summary").first.click()
        page.locator("textarea").first.fill("offline check")
        page.locator("select[data-field=decision]").first.select_option("scene")
        page.locator("[data-tab=blind]").click()
        assert page.locator(".mono,.objects,.pill,video,[data-play]").count() == 0
        assert page.locator(".req .eng").count() == 1
        page.locator("button[data-judge=ACT]").first.click()
        with page.expect_download() as pending:
            page.locator("#export").click()
        dl = pending.value.path()
        content = json.loads(dl.read_text())
        assert content["feedback"][0]["comment"] == "offline check" and content["blind"][0]["answer"] == "ACT"
        assert content["feedback"][0]["decision"] == "scene"
        page.evaluate("edits={}; blind={}; save();")
        page.locator("#file").set_input_files(
            dict(name="notes.json", mimeType="application/json", buffer=dl.read_bytes())
        )
        page.wait_for_function("Object.keys(edits).length===1 && Object.keys(blind).length===1")
        page.locator("[data-tab=sets]").click()
        page.locator("#reset").click()
        page.locator("#catalog summary").click()
        page.locator("#onlyMissing").uncheck()
        page.locator("#findSource").fill("L0-00-01-01-03")
        page.locator("[data-source]").first.click()
        assert page.evaluate("items.length>0&&items.every(x=>x.q.source==='L0A-00-01-01-03')")
        page.set_viewport_size({"width": 390, "height": 842})
        assert page.evaluate("()=>document.body.scrollWidth<=window.innerWidth")
        assert not errors, errors
        items.update(
            ok=True,
            offline=True,
            tests=["A/B", "layouts", "filters", "playback", "feedback roundtrip", "mobile width", "blind", "catalog"],
        )
        (OUT / "browser_check.json").write_text(json.dumps(items, indent=2) + "\n")
        browser.close()
    print("offline review checks passed")


if __name__ == "__main__":
    main()
