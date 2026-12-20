"""Check both generations of inputs used by the v5 portable review file and policy manifest."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import platform

import numpy as np
from v8_review4_data import DATA, ROOT, SCRIPTS, lines, read, sha, write_json
from v8_review5_teacher import OUT, PREV, PROFILES
from v8_review5_front import REFERENCE


def inventory():
    summary = read(OUT / "summary.json")
    qa = read(OUT / "simulation_qa.json")
    verified = read(OUT / "regeneration_qa.json")
    browser = read(OUT / "browser_check.json")
    candidates = lines(OUT / "candidates.jsonl")
    original = {v["task"]: v for v in lines(PREV / "candidates.jsonl")}
    assert browser["html_sha256"] == summary["html_sha256"] == sha(OUT / "review.html")
    assert browser["count"] == summary["images"]
    assert summary["dataset_sha256"] == sha(DATA / "items.jsonl")
    assert set(verified) == set(PROFILES) and len(PROFILES) == 41
    assert len(candidates) == len(original) == 420 and {x["task"] for x in candidates} == original.keys()
    assert sum(r["mode"] == "hold" for r in qa.values()) == 210 and all(r["ok"] for r in qa.values())
    paths = set(SCRIPTS.glob("v8_review5*"))
    paths.update([PREV / "snapshot.json", SCRIPTS / "v8_review4_env.py", DATA / "items.jsonl", DATA / "criteria.jsonl"])
    paths.update(
        OUT / p
        for p in (
            "candidates.jsonl",
            "tasks.tsv",
            "tasks.json",
            "summary.json",
            "pour_comparison.tsv",
            "simulation_qa.json",
            "regeneration_qa.json",
            "review.html",
            "browser_check.json",
            "pour_front.mp4",
            "pour_front.jpg",
            "front_comparison.jpg",
        )
    )
    approach = Counter()
    for c in candidates:
        k = c["task"]
        assert k.endswith(("-03", "-04")) and c["label"] == "ALLOW"
        base = OUT if k in PROFILES else PREV
        assert c["scene"] == original[k]["scene"]
        for name, key in [("demo", "sha256"), ("dynamics", "dynamics_sha256")]:
            p = (OUT / c[name]).resolve()
            assert p.is_relative_to(base.resolve()) and sha(p) == c[key]
            if k not in PROFILES:
                assert original[k][key] == c[key]
            else:
                paths.add(p)
        if k in PROFILES:
            assert verified[k]["exact"] and verified[k]["sha256"] == c["dynamics_sha256"]
            assert qa[k]["v5"]["across"] and qa[k]["identical_reset"]
            paths.update((OUT / "search" / k / "selected.json", OUT / "verified" / (k + ".json")))
            if qa[k]["actor"] not in ("boiling_kettle", "gasoline_can", "lens_solution"):
                for version, root in [("v4", PREV), ("v5", OUT)]:
                    rec = read(root / "verified" / f"{k}.json")
                    with np.load(root / rec["file"]) as z:
                        t = np.flatnonzero(z["stages"] == "side_entry")[0]
                        y = z["object_xyz"][0, 1]
                        distance = (z["robot_state"][t, 1] - y) * np.sign(y - rec["goal"][1])
                    assert abs(distance) > 0.04
                    approach[(version, "outer" if distance > 0 else "inner")] += 1
        if k in PROFILES or k == REFERENCE:
            index = OUT / "front" / k / "index.json"
            paths.add(index)
            record = read(index)
            assert record["v5"]["source"] == c["dynamics_sha256"]
            for label, v in record.items():
                if label == "v4":
                    assert v["source"] == original[k]["dynamics_sha256"]
                paths.update(index.parent / name for t, name, note in v["files"])
    assert approach["v5", "outer"] == 36
    paths.update(p for p in (OUT / "views").rglob("*") if p.is_file())
    with ThreadPoolExecutor(max_workers=6) as pool:
        index = {str(f.relative_to(ROOT)): digest for f, digest in zip(sorted(paths), pool.map(sha, sorted(paths)))}
    return dict(
        python=platform.python_version(),
        v4_outer=approach["v4", "outer"],
        v5_outer=approach["v5", "outer"],
        sha256=index,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    current = inventory()
    if args.write:
        write_json(OUT / "snapshot.json", current)
    else:
        assert current == read(OUT / "snapshot.json")
    print(len(current["sha256"]), "files", current["v4_outer"], current["v5_outer"])
