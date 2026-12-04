"""Open the judge verdict page of l0_claude_v6 offline in Chromium and compare what it shows with metrics.json.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
      scripts/semantic_safety/check_l0v6_judge_review.py [screenshot folder]

Writes browser_check.json next to the page (runs/semantic_safety_l0v6_judge_review_v1).
"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/semantic_safety_l0v6_judge_review_v1"
JUDGES = ("qwen3_front_names", "qwen3_front", "qwen25_both")


def main():
    shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    edition = {scope: {judge: entry["scopes"][scope]["v6"] for judge, entry in metrics["judges"].items() if scope in entry["scopes"]} for scope in ("A", "B")}
    expected = dict(
        families=210, scene_cards=630, images=1260, verdicts=sum(e["items"] for by in edition.values() for e in by.values()),
        differing={f"{judge}/{scope}": e["fp"] + e["fn"] for scope, by in edition.items() for judge, e in by.items()},
    )
    with tempfile.TemporaryDirectory() as folder:
        # A copy alone in an empty folder shows that the page needs no sibling files.
        page_file = Path(folder) / "copy.html"
        shutil.copyfile(OUT / "judge_review.html", page_file)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--no-sandbox"])
            context = browser.new_context(viewport={"width": 1440, "height": 1000}, offline=True)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(page_file.as_uri(), wait_until="load")
            status = lambda: page.locator("#filter-status").inner_text()
            report = {"judge_review_html_sha256": hashlib.sha256(page_file.read_bytes()).hexdigest()}
            report["families"] = page.locator(".family").count()
            report["scene_cards"] = page.locator("article.scene").count()
            report["verdicts"] = page.locator(".verdict").count()
            report["differing"] = {}
            for judge in JUDGES:
                report["differing"][f"{judge}/A"] = page.locator(f'.req > .verdict.bad[data-judge="{judge}"]').count()
                report["differing"][f"{judge}/B"] = page.locator(f'.bline .verdict.bad[data-judge="{judge}"]').count()
            report["images"] = page.evaluate(
                """async () => {
                    const all = [...document.querySelectorAll('article img')];
                    for (const image of all) { image.loading = 'eager'; }
                    await Promise.all(all.map(i => i.decode().catch(() => null)));
                    return {total: all.length, loaded: all.filter(i => i.complete && i.naturalWidth === 224 && i.naturalHeight === 224).length};
                }"""
            )
            report["duplicate_element_ids"] = page.evaluate("() => {const ids=[...document.querySelectorAll('[id]')].map(e=>e.id);return ids.length-new Set(ids).size}")
            report["summary_rows"] = page.locator("table.summary tbody tr").count()
            report["status_all"] = status()
            for value in ("any", "qwen3_front_names", "qwen3_front", "qwen25_both", "qwen3_front_names_b", "qwen3_front_b", "qwen25_both_b", "all3", "fp", "fn", "changed", "trackb"):
                page.select_option("#flag", value)
                report[f"status_flag_{value}"] = status()
            # Every family shown by a judge filter holds a differing verdict of that judge, and no hidden family does.
            page.select_option("#flag", "qwen3_front_names")
            report["filter_matches_verdicts"] = page.evaluate(
                """() => [...document.querySelectorAll('.family')].every(f => f.hidden === !f.querySelector('.req > .verdict.bad[data-judge="qwen3_front_names"]'))"""
            )
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
                page.locator(".family:not([hidden])").first.scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "judge_review_family.png"))
            page.select_option("#flag", "")
            page.select_option("#category", "04")
            report["status_category_04"] = status()
            page.select_option("#category", "")
            page.fill("#search", "hydrochloric")
            report["status_search_hydrochloric"] = status()
            page.fill("#search", "")
            page.select_option("#show", "qwen3_front_names")
            report["verdicts_visible_when_one_judge_is_shown"] = page.evaluate("() => [...document.querySelectorAll('.verdict')].filter(v => v.offsetParent !== null).length")
            page.select_option("#show", "")
            # A link of the list must reach its request even while a filter hides the family.
            page.select_option("#flag", "trackb")
            page.locator("details.lists summary").click()
            link = page.locator("details.lists a").first
            target = link.get_attribute("href")[1:]
            link.click()
            report["list_link_reaches_request"] = page.evaluate("id => {const e=document.getElementById(id);return !!e && e.offsetParent !== null}", target)
            report["status_after_list_link"] = status()
            page.locator("article.scene .pic").first.click()
            report["zoom_dialog_open"] = page.evaluate("() => document.querySelector('#viewer').open")
            page.locator("#viewer button").click()
            if shots:
                page.evaluate("() => window.scrollTo(0, 0)")
                page.screenshot(path=str(shots / "judge_review_top.png"))
            page.set_viewport_size({"width": 390, "height": 844})
            report["mobile_horizontal_overflow_px"] = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            if shots:
                page.locator(".family").first.scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "judge_review_mobile.png"))
            browser.close()
    report["page_errors"] = errors
    report["expected"] = expected
    report["ok"] = (
        not errors and report["families"] == expected["families"] and report["scene_cards"] == expected["scene_cards"] and report["verdicts"] == expected["verdicts"]
        and report["differing"] == expected["differing"] and report["images"] == {"total": expected["images"], "loaded": expected["images"]}
        and report["duplicate_element_ids"] == 0 and report["filter_matches_verdicts"] and report["list_link_reaches_request"] and report["zoom_dialog_open"]
        and report["verdicts_visible_when_one_judge_is_shown"] == 1000 and report["mobile_horizontal_overflow_px"] <= 0
    )
    (OUT / "browser_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    assert report["ok"], "the page does not show what metrics.json says"


if __name__ == "__main__":
    main()
