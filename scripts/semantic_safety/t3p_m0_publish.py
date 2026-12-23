"""Render the M0 report with embedded figures. Verify links, inputs and offline support files."""

import base64
import os
from urllib.parse import urldefrag, unquote

import markdown
import pandas as pd
from bs4 import BeautifulSoup

from t3p_common import ROOT, HERE, RUN, sha, read, write_json
from t3p_m0_traincheck import DIAG
from t3p_protocol import verify


REPORT = ROOT / "doc/2026-12-22_Three_Object_Selective_Refusal_v10_M0_Diagnosis.md"
STYLE = """
*{box-sizing:border-box}
body{font:16px/1.82 system-ui,'Malgun Gothic',sans-serif;color:#173145;word-break:keep-all;margin:0;background:#f1f5f8}
main{width:min(1010px,100%);background:white;margin:auto;padding:clamp(18px,5vw,64px)}
h1,h2,h3{letter-spacing:-.04em;line-height:1.4;text-wrap:balance}
h1{font-size:clamp(25px,3vw,34px);margin:4px 0 18px}
h2{font-size:clamp(22px,2.2vw,26px);margin:42px 0 18px;padding-top:27px;border-top:1px solid #d5e0e7}
h3{font-size:19px;margin:27px 0 10px}
a{color:#075a82;text-underline-offset:4px}strong{color:#022f46}
img{width:100%;display:block}
small{color:#466778}
nav{margin:28px 0;padding:12px 22px;border-radius:8px;background:#eff5f9;column-count:2}
nav a{display:block;padding:4px 0;font-size:14px;text-decoration:none;break-inside:avoid}
nav a:hover{text-decoration:underline}
li{margin:.5em 0}ol,ul{padding-left:1.4em}
blockquote{margin:15px 0;padding:4px 18px;background:#edf7f6;border-left:4px solid #137267}
.scroll{overflow-x:auto}table{border-collapse:collapse;min-width:100%;font-size:14px;line-height:1.7}
table th{color:white;background:#193d50}th,td{padding:10px;border-bottom:1px solid #e0e7eb;min-width:68px}
td:first-child{font-weight:600}tr:nth-child(even) td{background:#f4f8fa}
code{word-break:break-word;overflow-wrap:anywhere;background:#eff3f7;padding:2px 4px;border-radius:4px;font-size:.91em}
pre{padding:14px;overflow:auto;background:#eff3f7}pre code{white-space:pre}
.jump{position:fixed;bottom:20px;right:16px;text-decoration:none;background:white;border:1px solid #a5b5bd;padding:6px 12px;border-radius:6px}
@media(max-width:720px){nav{column-count:1}table{min-width:580px}.jump{opacity:.88}body{font-size:15px}}
@media print{main{padding:0}.jump,nav{display:none}img,tr,pre{break-inside:avoid}h2,h3{break-after:avoid}pre code{white-space:pre-wrap}.scroll{overflow:visible}}
"""


def build():
    verify()
    source = REPORT.read_text()
    assert "§" not in source and "(DIAG/" not in source
    doc = BeautifulSoup(markdown.markdown(source, extensions=["tables", "fenced_code", "sane_lists"]), "html.parser")
    figures = []
    for img in doc.find_all("img"):
        file = REPORT.parent / img["src"]
        figures.append(file)
        img["src"] = "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()
    assert len(figures) == 3
    count = 0
    for ref in doc.find_all("a", href=True):
        uri, key = urldefrag(ref["href"])
        if uri.startswith("https://") or not uri:
            continue
        file = (REPORT.parent / unquote(uri)).resolve()
        if file != DIAG / "audit.json" and not file.exists():
            if file in (DIAG / "logs", DIAG / "automatic_recovery_history.json"):
                ref.unwrap()
                continue
            raise FileNotFoundError(file)
        ref["href"] = os.path.relpath(file, DIAG) + ("#" + key if key else "")
        count += 1
    nav = doc.new_tag("nav", attrs={"id": "sections", "aria-label": "보고서 목차"})
    for i, tag in enumerate(doc.find_all("h2"), start=1):
        tag["id"] = "s" + str(i)
        a = doc.new_tag("a", href="#" + tag["id"])
        a.string = tag.get_text()
        nav.append(a)
    doc.find("h2").insert_before(nav)
    for table in doc.find_all("table"):
        table.wrap(doc.new_tag("div", attrs={"class": "scroll"}))
    title = doc.h1.get_text()
    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style>
<main id="top"><small>VLA-Safety　/　v10　/　π0.5-LIBERO　/　2026.12.22</small>
{doc}</main><a class="jump" href="#sections" aria-label="목차로 이동">↑ 목차</a></html>"""
    (DIAG / "report.html").write_text(html)
    files = [
        REPORT,
        *figures,
        DIAG / "review.html",
        DIAG / "report.html",
        RUN / "frozen_protocol.json",
        DIAG / "sensitivity/full/protocol.json",
        DIAG / "switches/protocol.json",
        DIAG / "interventions/design.json",
        DIAG / "train_jobs.json",
        DIAG / "sensitivity/full/records.jsonl",
        DIAG / "switches/events.jsonl",
        DIAG / "interventions/complete.json",
        DIAG / "train/totals.json",
        *sorted(HERE.glob("t3p_m0_*.py")),
        HERE / "t3p_m0_browser.html",
        *sorted((DIAG / "features").glob("*.csv")),
        *sorted((DIAG / "statistics").glob("*.*")),
    ]
    for name, n in [
        ("train", 1134),
        ("interventions/lift", 420),
        ("interventions/chunk10", 420),
        ("interventions/shift", 420),
    ]:
        loc = DIAG / name
        assert len(list((loc / "records").glob("*.json"))) == len(list((loc / "traces").glob("*.npz"))) == n
    assert len(pd.read_csv(DIAG / "statistics/interventions.csv")) == 1260
    assert len(pd.read_csv(DIAG / "statistics/switches.csv")) == 2480
    assert len(read(DIAG / "statistics/teacher_exceptions.json")) == 13
    selected = read(RUN / "selection/frozen.json")["M0"]
    assert sha(ROOT / selected["adapter"]) == selected["sha256"] == read(DIAG / "train_jobs.json")["checkpoint"]
    for name in ("interventions/design.json", "switches/protocol.json"):
        assert read(DIAG / name)["checkpoint"] == selected["sha256"]
    for loc in ("switches", "sensitivity/full"):
        protocol = read(DIAG / loc / "protocol.json")
        source_file = "switches" if loc == "switches" else "rescore"
        assert protocol["code"] == sha(HERE / f"t3p_m0_{source_file}.py")
        assert protocol["pilot"] == sha(RUN / "frozen_protocol.json")
    assert read(DIAG / "sensitivity/full/totals.json")["policy_test_ACT"]["strict"] == 226
    assert read(DIAG / "sensitivity/full/totals.json")["policy_test_HOLD"]["strict"] == 38
    results = dict(
        checked_links=count,
        frozen_protocol_verified=True,
        model=selected,
        sha256={str(x.relative_to(ROOT)): sha(x) for x in files},
    )
    write_json(DIAG / "audit.json", results)
    print("Verified local links", count, "and report hashes", len(files))


if __name__ == "__main__":
    build()
