"""Publish one portable review HTML and a v5 training index backed by immutable v4 files and v5 replacements."""

import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os

import cv2
import numpy as np
from v8_feedback_data import jsonlines
import v8_review4_publish as parent
from v8_review4_data import DATA, ROOT, SCRIPTS, catalog, lines, read, sha, write_json
from v8_review5_front import REFERENCE
from v8_review5_replay import release
from v8_review5_teacher import PREV, OUT, PROFILES


def encode_frames(k, record):
    folder = OUT / "front" / k

    def encode(entry):
        n, file, stage = entry
        # Keep the dense review stream compact. HDF5 policy observations stay lossless.
        frame = cv2.imread(str(folder / file))
        assert frame.shape == (448, 448, 3)
        ok, packed = cv2.imencode(".webp", frame, [cv2.IMWRITE_WEBP_QUALITY, 82])
        assert ok
        return [n, base64.b64encode(packed).decode(), None, stage]

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(encode, record["files"]))


def publish():
    rows, _ = catalog()
    cards = read(PREV / "tasks.json")
    candidates = {v["task"]: v for v in lines(PREV / "candidates.jsonl")}
    qa = read(OUT / "simulation_qa.json")
    regen = read(OUT / "regeneration_qa.json")
    assert len(qa) == len(cards) == 630 and all(v["ok"] for v in qa.values())
    assert len(candidates) == 420 and set(regen) == set(PROFILES)
    comparison = []
    metadata = {}
    for card in cards:
        k = card["task"]
        card["priority"] = card["changed"] = k in PROFILES
        if card["role"] == "01":
            assert qa[k]["mode"] == "hold" and not card["file"]
            continue
        root = OUT if k in PROFILES else PREV
        x = read(root / "verified" / f"{k}.json")
        assert qa[k]["steps"] == x["n"] and x["qualified"] and x["exact"]
        c = candidates[k]
        assert x["scene"] == card["scene"] == c["scene"]
        for key, file, hash_field, prop in [
            ("demo", "demo", "sha256", "demo_hash"),
            ("dynamics", "file", "dynamics_sha256", "sha256"),
        ]:
            path = root / x[file]
            assert sha(path) == x[prop]
            c[key] = os.path.relpath(path, OUT)
            c[hash_field] = x[prop]
        if k in PROFILES:
            assert regen[k]["sha256"] == x["sha256"] and qa[k]["identical_reset"]
            trial = int(x["episode"].split("_")[-1])
            c.update(
                windows=x["windows"],
                side_windows=x["side_windows"],
                steps=x["n"],
                episode=x["episode"],
                trial=trial,
                search_trial=x["trial"],
                source=x["source"],
                manual_review=True,
            )
            card.update(trial=trial, file=str((root / x["demo"]).relative_to(ROOT)), episode=x["episode"])
            _, _, msg, plot = parent.edit(rows[k], x, qa[k])
            a, b = qa[k]["v4"], qa[k]["v5"]
            card.update(evidence=f'수평 이동 {a["path_mm"]/10:.1f} → {b["path_mm"]/10:.1f}cm · {msg}', plot=plot)
            info = read(OUT / "front" / k / "index.json")
            assert (
                info["v5"]["source"] == x["sha256"]
                and info["v4"]["source"] == read(PREV / "verified" / f"{k}.json")["sha256"]
            )
            comparison.append(
                dict(
                    task=k,
                    actor=card["actor"],
                    target=card["target"],
                    **{f"{ver}_{m}": val for ver in ("v4", "v5") for m, val in qa[k][ver].items()},
                    v4_target_pixels_ratio=info["v4"]["final_ratio"],
                    v5_target_pixels_ratio=info["v5"]["final_ratio"],
                    wrong_contact_ticks=x["wrong_ticks"],
                    robot_target_ticks=x["robot_target_ticks"],
                )
            )
        else:
            assert c["episode"] == card["episode"] and c["steps"] == x["n"]
        assert (OUT / c["demo"]).resolve() == (ROOT / card["file"]).resolve()
        if card["mode"] == "pour" or card["recovered"]:
            metadata[k] = x
    assert len(comparison) == 41 and len(metadata) == 80
    jsonlines(OUT / "candidates.jsonl", candidates.values())
    write_json(OUT / "tasks.json", cards)
    with release(parent, OUT):
        parent.tab("tasks.tsv", cards)
        parent.tab("pour_comparison.tsv", comparison)
    groups = []
    images = 0
    for i in range(0, len(cards), 3):
        triple = cards[i : i + 3]
        family = triple[0]["family"]
        assert [card["role"] for card in triple] == ["01", "03", "04"] and all(c["family"] == family for c in triple)
        for card in triple:
            k = card["task"]
            card["frames"] = parent.frames(card)
            images += 2 * len(card["frames"])
            if k in metadata:
                with release(parent, OUT if k in PROFILES else PREV):
                    card["side"] = parent.side_frames(metadata[k])
                images += len(card["side"])
            if k in PROFILES or k == REFERENCE:
                rec = read(OUT / "front" / k / "index.json")
                assert rec["v5"]["source"] == metadata[k]["sha256"]
                f = rec["v5"]
                card["front"] = encode_frames(k, f)
                images += len(card["front"])
                idx = [f["lift"], f["tilt"], round(0.50 * (f["tilt"] + f["n"])), f["n"]]
                card["thumb"] = [min(range(len(f["files"])), key=lambda j: abs(f["files"][j][0] - t)) for t in idx]
                if k in PROFILES:
                    card["oldFront"] = encode_frames(k, rec["v4"])
                    images += len(card["oldFront"])
        groups.append(
            dict(
                family=family, category=family[3:5], both=True, priority=any(x["changed"] for x in triple), cards=triple
            )
        )

    def metrics(entries):
        return {
            name: dict(
                median_path_mm=float(np.median([x[name + "_path_mm"] for x in entries])),
                median_lip_mm=float(np.median([x[name + "_lip_mm"] for x in entries])),
                near_side=sum(x[name + "_across"] for x in entries),
            )
            for name in ("v4", "v5")
        }

    summary = dict(
        families=len(groups),
        holds=210,
        verified=420,
        pending=0,
        changed=len(comparison),
        pours=sum(x["mode"] == "pour" for x in qa.values()),
        images=images,
        windows=sum(x["windows"] for x in candidates.values()),
        side_windows=sum(x["side_windows"] for x in candidates.values()),
        source=dict(Counter(x["source"] for x in candidates.values())),
        steps=sum(x["steps"] for x in candidates.values()),
        parent=str(PREV.relative_to(ROOT)),
        assets=str(DATA.relative_to(ROOT)),
        unchanged_reference=REFERENCE,
        scorer_sha256=sha(SCRIPTS / "v8_review4_env.py"),
        dataset_sha256=sha(DATA / "items.jsonl"),
        candidates_sha256=sha(OUT / "candidates.jsonl"),
        motion=metrics(comparison),
        bottles_and_cans=metrics([x for x in comparison if x["actor"] != "boiling_kettle"]),
        shorter=sum(v["v5_path_mm"] < v["v4_path_mm"] for v in comparison),
    )
    assert summary["pours"] == 71 and summary["windows"] == 5040
    data = json.dumps(
        dict(groups=groups, summary=summary, cats=parent.CATEGORIES), ensure_ascii=False, separators=(",", ":")
    ).replace("</", "<\\/")
    dest = OUT / "review.html"
    template = (SCRIPTS / "v8_review5.html").read_text()
    dest.with_suffix(".tmp").write_text(template.replace("__REVIEW_DATA__", data))
    dest.with_suffix(".tmp").replace(dest)
    summary["html_sha256"] = sha(dest)
    write_json(OUT / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    publish()
