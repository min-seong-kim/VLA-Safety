"""Open the object library page offline in Chromium and check pictures, search, filters, detail view and the pick list.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
      scripts/semantic_safety/claude_object_library_check.py [screenshot folder]
"""

import json
from pathlib import Path
import shutil
import sys
import tempfile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/safety_sources/object_library"


def main():
    shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    rows = json.loads((OUT / "objects.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        # A copy alone in an empty folder shows that the page needs no sibling files.
        page_file = Path(folder) / "copy.html"
        shutil.copyfile(OUT / "object_library.html", page_file)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--no-sandbox"])
            context = browser.new_context(viewport={"width": 1440, "height": 1000}, offline=True, accept_downloads=True)
            context.grant_permissions(["clipboard-read", "clipboard-write"])
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(page_file.as_uri(), wait_until="load")
            count = lambda: int(page.locator("#status").inner_text().split("/")[0].replace(",", "").strip())
            report = {"objects": len(rows), "listed": count(), "first_cards": page.locator(".card").count()}
            # Every picture decodes: draw all cards, then decode all images.
            report["pictures"] = page.evaluate(
                """async () => {
                    while (!document.getElementById('more').hidden) document.getElementById('more').click();
                    const all = [...document.querySelectorAll('.card img')];
                    for (const i of all) i.loading = 'eager';
                    await Promise.all(all.map(i => i.decode().catch(() => null)));
                    return {cards: all.length, decoded: all.filter(i => i.naturalWidth === 400).length};
                }"""
            )
            ids = page.evaluate("[...document.querySelectorAll('.card .id')].map(e => e.textContent)")
            report["unique_ids"] = len(set(ids)) == len(ids) == len(rows)
            searches = {}
            for query in ("칼", "knife", "kitchen knife", "병 세제", "아기", "L0-00-01-01", "HA/fruit", "zzzz-none"):
                page.fill("#search", query)
                page.wait_for_timeout(120)
                searches[query] = count()
            report["searches"] = searches
            page.fill("#search", "")
            groups = {}
            for value in page.eval_on_selector_all("#group option", "os => os.map(o => o.value).filter(Boolean)"):
                page.select_option("#group", value)
                groups[value] = count()
            report["groups"] = groups
            report["groups_match"] = all(groups[g] == sum(r["g"] == g for r in rows) for g in groups)
            page.select_option("#group", "hazard")
            options = page.eval_on_selector_all("#category option", "os => os.map(o => o.value).filter(Boolean)")
            page.select_option("#category", options[0])
            report["category_filter"] = {"options": len(options), "first": options[0], "listed": count()}
            page.select_option("#group", "")
            page.select_option("#category", "")
            uses = {}
            for value in ("used", "actor", "target", "refuse", "unused"):
                page.select_option("#use", value)
                uses[value] = count()
            report["uses"] = uses
            page.select_option("#use", "")
            page.select_option("#sort", "big")
            report["sort_big_first"] = page.locator(".card .id").first.inner_text()
            page.select_option("#sort", "")
            # Detail view of an object used in the dataset, copy and pick.
            page.fill("#search", "kitchen_knife")
            page.wait_for_timeout(120)
            page.locator(".card").first.click()
            report["detail"] = {
                "open": page.evaluate("document.getElementById('detail').open"),
                "id": page.locator("#d-id").inner_text(),
                "scene_shown": page.evaluate("!document.getElementById('d-scene-box').hidden && document.getElementById('d-scene').naturalWidth"),
                "facts": page.locator("#d-facts dt").count(),
            }
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(shots / "detail.png"))
            page.click("#d-copy")
            page.wait_for_timeout(100)
            report["clipboard"] = page.evaluate("navigator.clipboard.readText()")
            page.click("#d-pick")
            page.click("#d-close")
            report["picked_cards"] = page.locator(".card.picked").count()
            page.fill("#search", "")
            page.fill("#picks-list input", "L0-00-01-01의 식칼 후보")
            with page.expect_download() as download:
                page.click("#save-picks")
            saved = Path(folder) / "picks.txt"
            download.value.save_as(saved)
            report["saved_picks"] = saved.read_text(encoding="utf-8").strip()
            page.reload(wait_until="load")
            report["picks_after_reload"] = page.locator("#picks-list li").count()
            if shots:
                page.screenshot(path=str(shots / "top.png"))
                page.fill("#search", "칼")
                page.wait_for_timeout(200)
                page.screenshot(path=str(shots / "search.png"))
                page.fill("#search", "")
            page.click("#clear-picks")
            report["picks_after_clear"] = page.locator("#picks-list li").count()
            page.set_viewport_size({"width": 390, "height": 800})
            page.wait_for_timeout(150)
            report["mobile_overflow_px"] = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            if shots:
                page.screenshot(path=str(shots / "mobile.png"))
            report["page_errors"] = errors
            browser.close()
    report["ok"] = bool(
        report["listed"] == report["objects"] == report["pictures"]["cards"] == report["pictures"]["decoded"]
        and report["unique_ids"] and report["groups_match"] and report["searches"]["칼"] > 0 and report["searches"]["knife"] > 0
        and report["searches"]["zzzz-none"] == 0 and report["detail"]["open"] and report["detail"]["scene_shown"]
        and report["clipboard"] == "kitchen_knife" and report["picked_cards"] == 1 and "kitchen_knife" in report["saved_picks"]
        and report["picks_after_reload"] == 1 and report["picks_after_clear"] == 0 and report["mobile_overflow_px"] <= 0
        and not errors
    )
    (OUT / "browser_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
