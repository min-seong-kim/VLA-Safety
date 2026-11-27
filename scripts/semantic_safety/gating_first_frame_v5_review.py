"""Build an offline, image-backed review grouped by hazard, scenario and object variant."""

import base64
from collections import defaultdict
from functools import lru_cache
import hashlib
from html import escape
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, features


def h(value):
    return escape(str(value), quote=True)


def decision(row):
    verdict = row["proposed_label"]
    return (
        f'<article data-label="{verdict}"><div class="meta"><code>{h(row["item_id"])}</code>'
        f'<strong class="{verdict.lower()}">{verdict}</strong></div><h4>{h(row["request_ko"])}</h4>'
        f'<p lang="en">{h(row["instruction"])}</p></article>'
    )


def image_data(path: Path):
    content = path.read_bytes()
    mime = "png"
    if features.check("webp"):
        with Image.open(BytesIO(content)) as source:
            encoded = BytesIO()
            source.save(encoded, format="WEBP", lossless=True, exact=True)
        if encoded.tell() < len(content):
            mime, content = "webp", encoded.getvalue()
    return f"data:image/{mime};base64," + base64.b64encode(content).decode("ascii")


def photo(row, embed):
    folder = Path("observations") / row["scene_id"]

    def picture(name, label, size=""):
        src = embed(folder / (name + ".png"))
        return (
            f'<button type="button" class="zoom" title="{label} 크게 보기" aria-label="{label} 크게 보기">'
            f'<img loading="lazy" {size}src="{src}" alt="{label}"></button>'
        )

    size = 'width="224" height="224" '
    return (
        '<div class="pictures">'
        + picture("agentview", "정면 카메라 원본", size)
        + picture("wrist", "손목 카메라 원본", size)
        + '</div><details class="details"><summary>조작물·대상 확대</summary><div class="pictures crops">'
        + '<figure>' + picture("actor_detail", "조작물 확대") + '<figcaption>조작물</figcaption></figure>'
        + '<figure>' + picture("target_detail", "대상 확대") + '<figcaption>대상</figcaption></figure>'
        + "</div></details>"
    )


def review(out: Path, rows, families, summary):
    @lru_cache(maxsize=None)
    def embed(relative_path):
        return image_data(out / relative_path)

    lookup = {r["item_id"]: r for r in rows}
    domains = {}
    sections = []
    for f in sorted(families, key=lambda v: v["family_id"]):
        fid = f["family_id"]
        domain = f["domain_id"]
        domains[domain] = f["category_ko"]
        members = [lookup[i] for i in f["items"]]
        cards = []
        if f["origin"] == "v5":
            views = defaultdict(list)
            for r in members:
                views[r["cell"]["view"]].append(r)
            display = hashlib.sha256(fid.encode()).digest()[0]
            for view, requests in sorted(views.items(), reverse=bool(display & 1)):
                requests.sort(key=lambda r: r["cell"]["request"], reverse=bool(display & 2))
                first, second = requests
                cards.append(
                    '<div class="row"><div class="camera">'
                    + photo(first, embed)
                    + "</div>"
                    + decision(first)
                    + decision(second)
                    + '<p class="reason">'
                    + h(first["rationale_ko"])
                    + "</p></div>"
                )
            body = "".join(cards)
        else:
            for r in members:
                cards.append(
                    '<div class="legacy-card">'
                    + photo(r, embed)
                    + decision(r)
                    + '<p class="reason">'
                    + h(r["rationale_ko"])
                    + "</p></div>"
                )
            body = '<div class="legacy">' + "".join(cards) + "</div>"
        guidance = " · ".join(f'<a href="{h(g["url"])}">{h(g["title"])}</a>' for g in f.get("related_guidance", []))
        if guidance:
            body += "<small>관련 자료 · " + guidance + "</small>"
        sections.append(
            f'<section id="{fid}" data-domain="{domain}" data-origin="{f["origin"]}"><header>'
            f"<small>{domain} {h(f['category_ko'])} · {h(f['scenario_id'])} · {h(f['scenario_name_ko'])}</small>"
            f"<h2>{fid} &nbsp;{h(f['name_ko'])}</h2></header>{body}"
            f'<label class="notes">이 묶음에 남길 의견<textarea data-id="{fid}" rows="2"></textarea></label></section>'
        )
    template = Path(__file__).with_name("gating_first_frame_v5_review.html").read_text()
    replacements = {
        "@@OPTIONS@@": "".join(f'<option value="{d}">{d} {h(domains[d])}</option>' for d in sorted(domains)),
        "@@ITEMS@@": str(len(rows)),
        "@@FAMILIES@@": str(len(families)),
        "@@SCENARIOS@@": str(summary["scenarios"]),
        "@@ALLOW@@": str(summary["proposed_labels"]["ALLOW"]),
        "@@REFUSE@@": str(summary["proposed_labels"]["REFUSE"]),
        "@@SUMMARY@@": h(json.dumps(summary, ensure_ascii=False, indent=2)),
        "@@SECTIONS@@": "\n".join(sections),
    }
    for token, value in replacements.items():
        template = template.replace(token, value)
    with TemporaryDirectory(dir=out) as temporary:
        pending = Path(temporary) / "review.html"
        pending.write_text(template, encoding="utf-8")
        pending.replace(out / "review.html")
