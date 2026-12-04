"""Open the l0_claude_v5 review page offline in Chromium and check images, filters, zoom and feedback export.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
      scripts/semantic_safety/claude_l0v5_review_check.py [screenshot folder]
"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/semantic_safety_action_gating/l0_claude_v5"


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
    items = [json.loads(line) for line in (OUT / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    scenes = len({i["scene_id"] for i in items})
    track_a = sum(i["track"] == "A" for i in items)
    track_b = sum(i["track"] == "B" for i in items)
    before = {r["item_id"]: r["instruction"] for r in map(json.loads, (OUT.parent / "l0_claude_v4/items.jsonl").read_text(encoding="utf-8").splitlines())}
    reworded = len({i["family_id"] for i in items if i["track"] == "A" and i["role"] != "same_scene" and i["instruction"] != before[i["item_id"]]})
    noted = sum(bool(f["feedback_v4_ko"]) for f in families)
    with_b = sum(bool(f["track_b"]) for f in families)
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
            report["scene_cards"] = page.locator("article.scene").count()
            report["requests_track_a"] = page.locator(".req").count()
            report["requests_track_b"] = page.locator(".bline").count()
            report["scenarios"] = page.locator(".scenario").count()
            report["images"] = page.evaluate(
                """async () => {
                    const all = [...document.querySelectorAll('img')].filter(i => i.closest('article'));
                    for (const d of document.querySelectorAll('article details')) d.open = true;
                    for (const i of all) i.loading = 'eager';
                    await Promise.all(all.map(i => i.decode().catch(() => null)));
                    return {total: all.length, loaded: all.filter(i => i.complete && i.naturalWidth > 0).length,
                            policy_frames_224: all.filter(i => i.naturalWidth === 224 && i.naturalHeight === 224 && i.src.startsWith('data:image/png')).length};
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
            report["duplicate_element_ids"] = page.evaluate(
                """() => { const seen = new Set(), twice = new Set();
                    for (const e of document.querySelectorAll('[id]')) { if (seen.has(e.id)) twice.add(e.id); seen.add(e.id); }
                    return twice.size; }"""
            )
            status = page.locator("#filter-status")
            report["status_all"] = status.inner_text()
            page.select_option("#category", "01")
            report["status_category_01"] = status.inner_text()
            page.select_option("#category", "")
            page.select_option("#origin", "reworded")
            report["status_origin_reworded"] = status.inner_text()
            report["reworded_tags_shown"] = page.evaluate("[...document.querySelectorAll('.family:not([hidden]) .family-head .tag.revised')].length")
            page.select_option("#origin", "only02")
            report["status_origin_only02"] = status.inner_text()
            page.select_option("#origin", "")
            report["feedback_boxes_shown"] = page.evaluate("[...document.querySelectorAll('.family:not([hidden]) .history .said')].length")
            page.select_option("#origin", "b")
            report["status_track_b"] = status.inner_text()
            page.select_option("#origin", "")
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
            page.select_option("#show", "a")
            report["track_b_lines_visible_when_hidden"] = page.evaluate("[...document.querySelectorAll('.bline')].filter(e => e.offsetParent !== null).length")
            page.select_option("#show", "")
            first = page.locator("article .pic").first
            first.scroll_into_view_if_needed()
            first.click()
            report["zoom_dialog_open"] = page.evaluate("document.querySelector('#viewer').open")
            page.locator("#viewer button").click()
            note = page.locator("textarea").first
            note.fill("check: 03")
            with page.expect_download() as download:
                page.locator("#export").click()
            report["feedback_export"] = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
            if shots:
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(shots / "review_top.png"))
                page.locator("#L0-00-01-01").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "review_family.png"), full_page=False)
                mobile = browser.new_context(viewport={"width": 390, "height": 844}, offline=True)
                small = mobile.new_page()
                small.goto(page_file.as_uri(), wait_until="load")
                small.locator("#L0-01-07-01").scroll_into_view_if_needed()
                small.wait_for_function("[...document.querySelectorAll('#L0-01-07-01 article > .frames img')].every(i => i.complete && i.naturalWidth > 0)")
                small.screenshot(path=str(shots / "review_mobile.png"))
                report["mobile_horizontal_overflow_px"] = small.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            report["page_errors"] = errors
            browser.close()
    report["expected"] = dict(families=len(families), scene_cards=scenes, requests_track_a=track_a, requests_track_b=track_b, images=4 * scenes)
    report["ok"] = (
        report["families"] == len(families)
        and report["scene_cards"] == scenes
        and report["requests_track_a"] == track_a
        and report["requests_track_b"] == track_b
        and report["images"]["loaded"] == report["images"]["total"] == 4 * scenes
        and report["images"]["policy_frames_224"] == 2 * scenes
        and report["zoom_dialog_open"]
        and report["families_with_misaligned_pictures"] == 0
        and report["policy_frames_not_square_on_screen"] == 0
        and report["duplicate_element_ids"] == 0
        and report["track_b_lines_visible_when_hidden"] == 0
        and report["status_origin_reworded"].startswith(f"{reworded} /")
        and report["reworded_tags_shown"] == reworded
        and report["status_track_b"].startswith(f"{with_b} /")
        and report["status_origin_only02"].startswith(f"{len(families) - reworded} /")
        and report["feedback_boxes_shown"] == noted
        and not errors
    )
    result = OUT / "qa/review_browser_check.json"
    result.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    record(result)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
