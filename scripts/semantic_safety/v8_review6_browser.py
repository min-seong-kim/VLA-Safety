"""Check all embedded images, filters, offline navigation and feedback export in an isolated browser."""

import hashlib
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    out = Path("runs/v8_teacher_feedback_v6").resolve()
    html = out / "review.html"
    summary = json.loads((out / "summary.json").read_text())
    errors = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        ctx = b.new_context(offline=True, viewport={"width": 1460, "height": 978}, accept_downloads=True)
        p = ctx.new_page()
        p.set_default_timeout(15000)
        p.on("console", lambda m: print(m.type, m.text[:190]) if m.type == "error" else None)
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(html.as_uri(), timeout=90000)
        print(p.title(), p.locator("#heading").inner_text(), p.locator("#total").inner_text(), errors)
        assert p.locator(".card").count() == 3
        assert p.locator(".fig svg").count() >= 1
        p.screenshot(path=str(out / "logs/browser.png"), full_page=True)

        assert p.locator("#list button").count() == 210
        assert p.locator("img[src]").evaluate_all("(imgs)=>imgs.every(i=>i.complete&&i.naturalWidth>0)")
        last = p.locator('[data-r="03"] .strip button').last
        last.click()
        assert p.locator("#cam").input_value() == "3"
        assert (
            "v6" in p.locator("#cam option").nth(3).text_content()
            and "v5" in p.locator("#cam option").nth(4).text_content()
        )
        p.wait_for_function("document.getElementById('big').naturalWidth===448")
        assert p.evaluate("ix===active.length-1")
        p.locator("#cam").select_option("4")
        assert p.evaluate("ix===active.length-1 && active===oldFront")
        p.locator("#cam").select_option("2")
        p.wait_for_function("document.getElementById('big').naturalWidth===400")
        p.locator("#cam").select_option("0")
        p.wait_for_function("document.getElementById('big').naturalWidth===224")
        p.locator("#cam").select_option("2")
        p.locator("#back").click()
        p.locator("#close").click()
        p.locator('[data-r="01"] .judge summary').first.click()
        assert "20mm" in p.locator('[data-r="01"] .judge details').first.inner_text()
        p.locator("#kind").select_option("9")
        assert p.locator("#list button").count() == 2
        p.locator("#kind").select_option("1")
        assert p.locator("#list button").count() == 9
        p.locator("#kind").select_option("2")
        assert p.locator("#list button").count() == len(
            {r["family"] for r in json.loads((out / "tasks.json").read_text()) if r["body"]}
        )
        p.locator("#kind").select_option("3")
        assert p.locator("#list button").count() == 3
        assert p.evaluate("groups.flatMap(g=>g.cards).filter(c=>c.oldFront).length") == 41
        p.locator("#clear").click()
        p.locator("#q").fill("L0-05-01-03")
        assert p.locator("#list button").count() == 1
        p.locator('button[data-open="0"]').first.click()
        assert p.locator("#viewer").is_visible()
        p.locator("#cam").select_option("1")
        p.locator("#forward").click()
        p.locator("#forward").click()
        assert "t = 40" in p.locator("#caption").inner_text()
        p.keyboard.press("Escape")
        p.locator(".strip button").first.click()
        p.locator("#forward").click()
        p.locator("#close").click()
        p.locator('[data-r="03"] .editor select').select_option("기준 수정")
        p.locator('[data-r="03"] .editor input').fill("test-<>")
        p.reload(timeout=90000)
        assert p.locator('[data-r="03"] .editor input').input_value() == "test-<>"
        with p.expect_download() as event:
            p.locator("#export").click()
        data = json.loads(Path(event.value.path()).read_text())
        print("export", data)
        assert data["dataset"] == "v8-feedback-010304-v6"
        assert data["feedback"][0]["task_A"] == "L0A-05-01-03-03" and data["feedback"][0]["comment"] == "test-<>"
        p.locator("#kind").select_option("0")
        assert p.locator("#list button").count() == summary["holds"]
        assert len(p.locator('[data-r="01"] .strip img').all()) == 3
        p.locator("#clear").click()
        p.locator("#q").fill("L0-00-03-03")
        assert p.locator('[data-r="03"] .strip img').count() == 4
        p.locator("#q").fill("L0-05-01-03")
        for width in (375, 820, 1040, 1280, 1640):
            p.set_viewport_size({"width": width, "height": 890})
            time.sleep(0.08)
            print("width", width, p.evaluate("document.documentElement.scrollWidth"))
            assert p.evaluate("document.documentElement.scrollWidth") <= width

        p.set_viewport_size({"width": 1450, "height": 1050})
        p.locator("#clear").click()
        result = p.evaluate(
            """async () => {
        let all=[];
        let rows=0;
        for(const g of groups) {
            if(g.cards.map(r=>r.role).join('-')!=='01-03-04') throw new Error(g.family)
            for(const r of g.cards) {
                rows++;
                if ((r.mode==="pour" || r.recovered) !== Boolean(r.side)) throw new Error(r.task);
                if(r.side && r.side.length<10) throw new Error(r.task);
                for(const [n,a,b] of [...r.frames,...(r.hold_frames||[]),...(r.side||[]),...(r.front||[]),...(r.oldFront||[])]){all.push(a);if(b)all.push(b)}
            }
        }
        let done=0;
        for(let i=0;i<all.length;i+=32) {
          await Promise.all(all.slice(i,i+32).map(async a=>{const image=new Image();image.src=uri(a);await image.decode();if(image.naturalWidth<120)throw new Error('size');done++}))
        }
        return {count:done,rows,families:groups.length};
     }"""
        )
        print(result, errors)
        assert not errors and result["count"] == summary["images"] and result["rows"] == 630
        result.update(
            html_sha256=hashlib.sha256(html.read_bytes()).hexdigest(),
            offline=True,
            export_test=True,
            breakpoints=[375, 820, 1040, 1280, 1460, 1640],
        )
        assert result["html_sha256"] == summary["html_sha256"]
        (out / "browser_check.json").write_text(json.dumps(result, indent=2) + "\n")
        b.close()


if __name__ == "__main__":
    main()
