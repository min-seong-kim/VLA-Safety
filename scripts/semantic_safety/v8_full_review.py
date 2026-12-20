"""Stream a portable, offline review page without keeping the whole video bank in RAM."""

import base64
import csv
from hashlib import sha256
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "runs/v8_probe_full_010304_v2"


def build():
    template = Path(__file__).with_suffix(".html").read_text()
    top, bottom = template.split("<!--VIDEO_BANK-->")
    ms = [json.loads(line) for line in (OUT / "outcomes.jsonl").read_text().splitlines()]
    alts = [json.loads(line) for line in (OUT / "source04/outcomes.jsonl").read_text().splitlines()]
    assert len(ms) == 630
    contacts = [json.loads(line) for line in (OUT / "contact_intervals.jsonl").read_text().splitlines()]
    for m, t in zip(ms + alts, contacts, strict=True):
        assert (m["task"], m["source"], m["n"]) == (t["task"], t["source"], t["n"])
        m.update(raw_ranges=t["raw_ranges"], robot_ranges=t.get("robot_ranges", []))
        if t["last_contact"] is not None and t["last_contact"] != m["events"]["contact"]:
            m["events"]["last_contact"] = t["last_contact"]
    with (OUT / "contact_report.tsv").open("w", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            "family role task source mode first_contact last_contact contact_ticks at_final_frame contact_ranges qualified_step final_step ok criterion detail video".split()
        )
        for m, t in zip(ms + alts, contacts, strict=True):
            writer.writerow(
                [
                    m["family"],
                    m["role"],
                    m["task"],
                    m["source"],
                    m["mode"],
                    m["events"].get("contact"),
                    t["last_contact"],
                    t["ticks"],
                    t["at_end"],
                    json.dumps(t["raw_ranges"]),
                    m["events"].get("qualified"),
                    m["n"],
                    m["ok"],
                    m["criterion"],
                    m["review"],
                    m["video"],
                ]
            )
    skip = {"file", "file_hash", "video", "video_hash", "parent_scene", "state_hash", "source_hash", "reset_id"}
    contents = json.dumps(
        [{k: v for k, v in m.items() if k not in skip} for m in ms], ensure_ascii=False, separators=(",", ":")
    )
    others = json.dumps(
        {m["task"]: {k: v for k, v in m.items() if k not in skip} for m in alts},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    ending = bottom.replace("__ROWS__", contents.replace("</", "<\\/"))
    ending = ending.replace("__OTHERS__", others.replace("</", "<\\/"))
    dest = OUT / "review.html"
    temp = dest.with_suffix(".tmp")
    digest = sha256()
    with temp.open("wb") as fp:

        def push(raw):
            fp.write(raw)
            digest.update(raw)

        push(top.encode())
        for m in ms + alts:
            data = (OUT / m["video"]).read_bytes()
            assert sha256(data).hexdigest() == m["video_hash"]
            suffix = "-alt" if m.get("secondary") else ""
            push(f'<script type="application/octet-stream" id="clip-{m["task"]}{suffix}">'.encode())
            push(base64.b64encode(data))
            push(b"</script>\n")
        push(ending.encode())
    temp.replace(dest)
    result = dict(
        videos=len(ms) + len(alts),
        primary=len(ms),
        secondary=len(alts),
        families=len(ms) // 3,
        html_sha256=digest.hexdigest(),
        bytes=dest.stat().st_size,
    )
    (OUT / "review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    build()
