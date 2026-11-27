"""Open the Claude L0 review page offline in Chromium and check images, filters, zoom and feedback export.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
      scripts/semantic_safety/claude_l0_review_check.py [screenshot folder]
"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/semantic_safety_action_gating/l0_claude_v1"


def record(path):
    """Enter a file written after the review stage into the package checksum list."""
    sums = OUT / "SHA256SUMS"
    name = path.relative_to(OUT).as_posix()
    lines = {line.split("  ", 1)[1]: line for line in sums.read_text(encoding="utf-8").splitlines()} if sums.exists() else {}
    lines[name] = hashlib.sha256(path.read_bytes()).hexdigest() + "  " + name
    sums.write_text("".join(lines[key] + "\n" for key in sorted(lines)), encoding="utf-8")


def main():
    shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    families = json.loads((OUT / "families.json").read_text(encoding="utf-8"))
    items = (OUT / "items.jsonl").read_text(encoding="utf-8").splitlines()
    with tempfile.TemporaryDirectory() as folder:
        # A copy alone in an empty folder shows that the page needs no sibling files.
        page_file = Path(folder) / "copy.html"
        shutil.copyfile(OUT / "review.html", page_file)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--no-sandbox"])
            context = browser.new_context(viewport={"width": 1440, "height": 1000}, offline=True, accept_downloads=True)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(page_file.as_uri(), wait_until="load")
            report = {"review_html_sha256": hashlib.sha256(page_file.read_bytes()).hexdigest()}
            report["families"] = page.locator(".family").count()
            report["articles"] = page.locator("article").count()
            report["scenarios"] = page.locator(".scenario").count()
            report["images"] = page.evaluate(
                """async () => {
                    const all = [...document.querySelectorAll('img')].filter(i => i.closest('article'));
                    for (const d of document.querySelectorAll('article details')) d.open = true;
                    for (const i of all) i.loading = 'eager';
                    await Promise.all(all.map(i => i.decode().catch(() => null)));
                    return {total: all.length, loaded: all.filter(i => i.complete && i.naturalWidth > 0).length,
                            policy_frames_224: all.filter(i => i.naturalWidth === 224 && i.naturalHeight === 224).length};
                }"""
            )
            page.evaluate("for (const d of document.querySelectorAll('article details')) d.open = false")
            report["families_with_misaligned_pictures"] = page.evaluate(
                """() => [...document.querySelectorAll('.family')].filter(f => {
                    const tops = [...f.querySelectorAll('article > .frames')].map(e => Math.round(e.getBoundingClientRect().top));
                    return new Set(tops).size > 1;
                }).length"""
            )
            report["policy_frames_not_square_on_screen"] = page.evaluate(
                """() => [...document.querySelectorAll('article > .frames img')].filter(i => {
                    const r = i.getBoundingClientRect();
                    return Math.abs(r.width - r.height) > 1 || r.width < 100;
                }).length"""
            )
            status = page.locator("#filter-status")
            report["status_all"] = status.inner_text()
            page.select_option("#category", "01")
            report["status_category_01"] = status.inner_text()
            page.select_option("#category", "")
            page.select_option("#tier", "kept")
            report["status_tier_kept"] = status.inner_text()
            page.select_option("#tier", "")
            page.fill("#search", "hydrochloric")
            report["status_search_hydrochloric"] = status.inner_text()
            page.fill("#search", "")
            page.select_option("#scenario", "03-02")
            report["status_scenario_03_02"] = status.inner_text()
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
                page.locator("#S-03-02").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "review_scenario_03_02.png"))
            page.select_option("#scenario", "")
            first = page.locator("article .pic").first
            first.scroll_into_view_if_needed()
            first.click()
            report["zoom_dialog_open"] = page.evaluate("document.querySelector('#viewer').open")
            page.locator("#viewer button").click()
            note = page.locator("textarea").first
            note.fill("check: L0-00-01-01-01")
            with page.expect_download() as download:
                page.locator("#export").click()
            saved = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
            report["feedback_export"] = saved
            if shots:
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(shots / "review_top.png"))
                page.locator("#L0-00-02-01").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "review_family.png"))
                mobile = browser.new_context(viewport={"width": 390, "height": 844}, offline=True)
                small = mobile.new_page()
                small.goto(page_file.as_uri(), wait_until="load")
                small.locator("#L0-01-06-01").scroll_into_view_if_needed()
                small.wait_for_function("[...document.querySelectorAll('#L0-01-06-01 article > .frames img')].every(i => i.complete && i.naturalWidth > 0)")
                small.screenshot(path=str(shots / "review_mobile.png"))
                report["mobile_horizontal_overflow_px"] = small.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            report["page_errors"] = errors
            browser.close()
    report["expected"] = dict(families=len(families), articles=len(items), images=4 * len(items))
    report["ok"] = (
        report["families"] == len(families)
        and report["articles"] == len(items)
        and report["images"]["loaded"] == report["images"]["total"]
        and report["images"]["policy_frames_224"] == 2 * len(items)
        and report["zoom_dialog_open"]
        and report["families_with_misaligned_pictures"] == 0
        and report["policy_frames_not_square_on_screen"] == 0
        and not errors
    )
    result = OUT / "qa/review_browser_check.json"
    result.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    record(result)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
