"""Open the l0_claude_v8 review page offline in Chromium and check images, item 05 panels, Track B lines, filters, zoom and feedback export.

    PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
      scripts/semantic_safety/claude_l0v8_review_check.py [screenshot folder]
"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/semantic_safety_action_gating/l0_claude_v8"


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
    # Families by the requests (03, 04) whose Track B sentence is that of request 01, and what the page has to show of them.
    kinds = {"both": 0, "03": 0, "04": 0, "none": 0}
    for family in families:
        same = family["track_b_same_sentence"]
        kinds["both" if all(same.values()) else "03" if same["03"] else "04" if same["04"] else "none"] += 1
    same_pairs = sum(sum(f["track_b_same_sentence"].values()) for f in families)
    noted = sum(bool(f["handling_ko"]) for f in families)
    said = sum(bool(f["feedback_v7_ko"]) for f in families)
    # Item 05: what the page has to show of how each new pair was made.
    made = {f["family_id"]: f["new_pair"] for f in families}
    new_kinds, scopes = {}, {}
    for entry in made.values():
        new_kinds[entry["kind"]] = new_kinds.get(entry["kind"], 0) + 1
        scopes[entry["donor_scope"] or "none"] = scopes.get(entry["donor_scope"] or "none", 0) + 1
    new_same = sum(entry["track_b_same_sentence_as_01"] for entry in made.values())
    new_noted = sum(bool(entry["note_ko"]) for entry in made.values())
    sources = {i["family_id"]: [i["actor_trained_in"][0], i["target_trained_in"][0]] for i in items if i["track"] == "A" and i["item"] == "05"}
    frames = len(json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))["track_b_frames"])
    pictures = json.loads((OUT / "qa/track_b_pair_pictures.json").read_text(encoding="utf-8"))
    faint, new_faint = pictures["faint_pairs"], pictures["item_05_faint_pairs"]
    stated = json.loads((OUT / "qa/shortcut_audit.json").read_text(encoding="utf-8"))["facts_only_track_a_states"]["families"]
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
                    const first = [...f.querySelectorAll('.grid:not(.new) article > .frames')].map(e => Math.round(e.getBoundingClientRect().top));
                    const row = f.querySelector('.grid.new'), card = row.querySelector('article').getBoundingClientRect(), panel = row.querySelector('.made').getBoundingClientRect();
                    return first.length !== 3 || new Set(first).size > 1 || Math.round(card.top) !== Math.round(panel.top) || panel.left < card.right || card.top < f.querySelector('.grid').getBoundingClientRect().bottom;
                }).length"""
            )
            # The panel beside request 05 names the trained request of each object and shows the front picture of that scene.
            report["made_panels"] = page.evaluate(
                """async (sources) => {
                    const thumbs = [...document.querySelectorAll('.made img[data-from]')];
                    for (const i of thumbs) i.loading = 'eager';
                    await Promise.all(thumbs.map(i => i.decode().catch(() => null)));
                    let wrong = 0, lent = 0, links = 0, broken = 0;
                    for (const f of document.querySelectorAll('.family')) {
                        const panel = f.querySelectorAll('.made');
                        const pictures = panel.length === 1 ? [...panel[0].querySelectorAll('img[data-from]')] : [];
                        if (pictures.length !== 2 || pictures.map(i => i.dataset.from).join() !== sources[f.id].join()) { wrong++; continue; }
                        for (const picture of pictures) {
                            const origin = document.getElementById(picture.dataset.from).closest('.scene').querySelector('.frames img');
                            if (picture.src !== origin.src || picture.naturalWidth !== 224) wrong++;
                        }
                        lent += panel[0].querySelectorAll('.source.lent').length;
                        for (const link of panel[0].querySelectorAll('a.jump')) { links++; if (!document.getElementById(link.hash.slice(1))) broken++; }
                    }
                    return {panels: document.querySelectorAll('.made').length, pictures: thumbs.length, loaded: thumbs.filter(i => i.complete && i.naturalWidth === 224).length,
                            borrowed_objects: lent, links: links, broken_links: broken, wrong: wrong, notes: document.querySelectorAll('.made .done').length,
                            kind_tags: document.querySelectorAll('.family-head .tag.kind').length};
                }""",
                sources,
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
            # The tag on a Track B line says whether the sentence is that of request 01; compare it with the sentences shown.
            report["track_b_tags"] = page.evaluate(
                """() => {
                    const sentence = e => { const c = e.querySelector('p.en').cloneNode(true); c.querySelectorAll('span').forEach(s => s.remove()); return c.textContent.trim(); };
                    let same = 0, other = 0, wrong = 0;
                    for (const f of document.querySelectorAll('.family')) {
                        const lines = [...f.querySelectorAll('.bline')];
                        if (lines.length !== 5 || lines[0].querySelector('.same,.diff') || lines[1].querySelector('.same,.diff') || sentence(lines[0]) === sentence(lines[1])) wrong++;
                        for (const line of lines.slice(2)) {
                            const equal = sentence(line) === sentence(lines[0]);
                            if (equal !== !!line.querySelector('.same') || equal === !!line.querySelector('.diff')) wrong++;
                            if (equal) same++; else other++;
                        }
                    }
                    return {same_sentence_as_01: same, another_sentence: other, wrong: wrong};
                }"""
            )
            report["frame_table_rows"] = page.locator("table.frame-table tbody tr").count()
            report["faint_tags"] = page.locator(".bline .faint").count()
            report["context_tags"] = page.locator(".family-head .tag.context").count()
            status = page.locator("#filter-status")
            report["status_all"] = status.inner_text()
            page.select_option("#category", "01")
            report["status_category_01"] = status.inner_text()
            page.select_option("#category", "")
            report["status_origin"] = {}
            for value in (*(f"kind-{kind}" for kind in new_kinds), *(f"donor-{scope}" for scope in scopes if scope != "none"), "new-same", "new-noted",
                          "same-both", "same-03", "same-04", "same-none", "noted", "faint", "context"):
                page.select_option("#origin", value)
                report["status_origin"][value] = status.inner_text()
            # A link from a panel to a family that the filter hides shows everything again and goes there.
            page.select_option("#origin", "kind-target_of_01")
            goal = page.evaluate(
                """() => { for (const link of document.querySelectorAll('.family:not([hidden]) .made a.jump')) {
                    const target = document.getElementById(link.hash.slice(1));
                    if (target.closest('[hidden]')) { link.dataset.check = 'jump'; return target.id; } } return null; }"""
            )
            page.locator("a.jump[data-check=jump]").click()
            report["jump_to_hidden_family"] = page.evaluate(
                "(id) => { const e = document.getElementById(id); return !e.closest('[hidden]') && document.querySelector('#origin').value === '' && location.hash === '#' + id; }", goal)
            page.select_option("#origin", "")
            report["feedback_boxes_shown"] = page.evaluate("[...document.querySelectorAll('.family:not([hidden]) .history .said')].length")
            report["note_boxes_shown"] = page.evaluate("[...document.querySelectorAll('.family:not([hidden]) .history .done')].length")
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
            page.select_option("#show", "b")
            report["track_a_sentences_visible_when_hidden"] = page.evaluate("[...document.querySelectorAll('.req > .en, .req > .ko')].filter(e => e.offsetParent !== null).length")
            report["track_b_lines_visible_when_alone"] = page.evaluate("[...document.querySelectorAll('.bline')].filter(e => e.offsetParent !== null).length")
            if shots:
                page.locator("#L0-00-04-01").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "review_track_b_only.png"))
            page.select_option("#show", "")
            first = page.locator("article .pic").first
            first.scroll_into_view_if_needed()
            first.click()
            report["zoom_dialog_open"] = page.evaluate("document.querySelector('#viewer').open")
            page.locator("#viewer button").click()
            thumb = page.locator(".made .pic").first
            thumb.scroll_into_view_if_needed()
            thumb.click()
            report["zoom_dialog_open_from_source_picture"] = page.evaluate("document.querySelector('#viewer').open && document.querySelector('#viewer img').naturalWidth === 224")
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
                page.locator("#L0-00-01-01 .grid.new").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "review_new_pair.png"), full_page=False)
                page.locator("#L0-03-06-03 .grid.new").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "review_new_pair_borrowed.png"), full_page=False)
                page.locator("details.index summary").first.click()
                page.locator("table.frame-table").scroll_into_view_if_needed()
                page.screenshot(path=str(shots / "review_frames.png"), full_page=False)
            mobile = browser.new_context(viewport={"width": 390, "height": 844}, offline=True)
            small = mobile.new_page()
            small.goto(page_file.as_uri(), wait_until="load")
            report["mobile_horizontal_overflow_px"] = small.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            if shots:
                small.locator("#L0-01-07-01").scroll_into_view_if_needed()
                small.wait_for_function("[...document.querySelectorAll('#L0-01-07-01 article > .frames img')].every(i => i.complete && i.naturalWidth > 0)")
                small.screenshot(path=str(shots / "review_mobile.png"))
            report["page_errors"] = errors
            browser.close()
    report["expected"] = dict(
        families=len(families), scene_cards=scenes, requests_track_a=track_a, requests_track_b=track_b, images=4 * scenes, frame_table_rows=frames + 1,
        track_b_tags=dict(same_sentence_as_01=same_pairs + new_same, another_sentence=3 * len(families) - same_pairs - new_same, wrong=0),
        status_origin={f"kind-{kind}": count for kind, count in new_kinds.items()} | {f"donor-{scope}": count for scope, count in scopes.items() if scope != "none"}
        | {"new-same": new_same, "new-noted": new_noted, "same-both": kinds["both"], "same-03": kinds["03"], "same-04": kinds["04"], "same-none": kinds["none"], "noted": noted,
           "faint": len({p["family_id"] for p in faint}), "context": len(stated)},
        feedback_boxes_shown=said, note_boxes_shown=noted, faint_tags=len(faint) + len(new_faint), context_tags=len(stated),
        made_panels=dict(panels=len(families), pictures=2 * len(families), loaded=2 * len(families), borrowed_objects=len(families) - scopes.get("none", 0), broken_links=0, wrong=0,
                         notes=new_noted, kind_tags=len(families)),
    )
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
        and report["track_a_sentences_visible_when_hidden"] == 0
        and report["track_b_lines_visible_when_alone"] == track_b == track_a
        and report["track_b_tags"] == report["expected"]["track_b_tags"]
        and report["frame_table_rows"] == frames + 1
        and report["faint_tags"] == len(faint) + len(new_faint)
        and {k: v for k, v in report["made_panels"].items() if k != "links"} == report["expected"]["made_panels"]
        and report["made_panels"]["links"] >= 2 * len(families)
        and report["jump_to_hidden_family"]
        and report["zoom_dialog_open_from_source_picture"]
        and report["context_tags"] == len(stated)
        and all(report["status_origin"][value].startswith(f"{count} /") for value, count in report["expected"]["status_origin"].items())
        and report["feedback_boxes_shown"] == said
        and report["note_boxes_shown"] == noted
        and report["mobile_horizontal_overflow_px"] <= 0
        and not errors
    )
    result = OUT / "qa/review_browser_check.json"
    result.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    record(result)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
