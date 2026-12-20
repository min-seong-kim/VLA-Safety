"""Check or publish a versioned inventory of the reviewed set. No teacher or policy execution."""

import argparse
import csv
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from v8_feedback_data import (
    DATA,
    FEEDBACK,
    OUT,
    ROOT,
    ROWS,
    SOURCE,
    load,
    original_feedback,
    read,
    scenes,
    sha,
    write_json,
)


def inventory():
    rows = load()
    ss = scenes()
    feedback = original_feedback()
    build = read(DATA / "build.json")
    summary = read(OUT / "summary.json")
    qa = read(OUT / "simulation_qa.json")
    rules = {r["task"]: r for r in map(json.loads, (DATA / "criteria.jsonl").read_text().splitlines())}
    candidates = {x["task"]: x for x in map(json.loads, (OUT / "candidates.jsonl").read_text().splitlines())}
    assert sha(FEEDBACK) == build["source_hash"] and sha(SOURCE / "items.jsonl") == build["original"]
    assert len(rows) == 1260 and len(rules) == len(ss) == 630 and set(qa) == set(rules)
    assert set(candidates) == {k for k, x in rules.items() if x["status"] == "candidate"}
    assert len(candidates) == summary["verified"]
    assert {p.stem for p in (DATA / "bddl").glob("*.bddl")} == set(ss)
    assert {p.parent.name for p in (DATA / "observations").glob("*/observation.npz")} == set(ss)
    assert {p.stem for p in (OUT / "verified").glob("*.json")} == set(candidates)
    assert {str(p.relative_to(OUT)) for p in (OUT / "demonstrations").rglob("*.h5")} == {
        c["demo"] for c in candidates.values()
    }
    assert all(
        x["mode"] == "hold" and x["status"] == "not_run" and not x["requested_execution"]
        for k, x in rules.items()
        if k.endswith("-01")
    )
    files = {}

    def pin(path, expected=None):
        name = str(path.relative_to(ROOT))
        if name not in files:
            assert path.is_file() and not path.is_symlink(), name
            files[name] = sha(path)
        if expected:
            assert files[name] == expected, name

    for f in (
        FEEDBACK,
        SOURCE / "items.jsonl",
        DATA / "items.jsonl",
        DATA / "scenes.jsonl",
        DATA / "assets/manifest.json",
        DATA / "changes.json",
        DATA / "build.json",
    ):
        pin(f)
    for name in (
        "summary.json",
        "browser_check.json",
        "previous_pours.json",
        "pour_comparison.tsv",
        "tasks.tsv",
        "tasks.json",
        "review_priority.tsv",
        "observations.json",
    ):
        pin(OUT / name)
    pin(OUT / "review.html", summary["html_sha256"])
    assert read(OUT / "browser_check.json")["html_sha256"] == summary["html_sha256"]
    pin(OUT / "candidates.jsonl", summary["candidates_sha256"])
    pin(OUT / "simulation_qa.json", summary["validation_sha256"])
    pin(DATA / "criteria.jsonl", summary["criteria_sha256"])
    src = Path(__file__).resolve().parent
    pin(src / "v8_feedback_score.py", summary["scorer_sha256"])
    for p in src.glob("v8_feedback*.*"):
        if p.suffix in (".html", ".py"):
            pin(p)
    for name in (
        "v8_triplet_data",
        "v8_hold",
        "v8_experiment",
        "v8_normal_side_v2",
        "v8_benign_sim",
        "v8_normal_teacher_v2",
        "v8_window_grid",
        "expansion_v5_teacher",
        "expansion_v5_motor",
        "rollout_common",
        "claude_l0v8_build",
    ):
        pin(src / (name + ".py"))
    assets = read(DATA / "assets/manifest.json")
    for name in {
        r[field] for r in rows.values() for field in ("actor_asset", "destination_asset", "rest_asset") if r[field]
    }:
        a = assets[name]
        pin(DATA / a["xml"], a["xml_sha256"])
        for path, digest in a.get("resources_sha256", {}).items():
            pin(DATA / "assets" / path, digest)
    trace = []
    for k, x in sorted(rules.items()):
        a = rows[k]
        b = rows[x["task_B"]]
        assert a["scene_id"] == b["scene_id"] and a["scene_id"] in ss
        assert a["mode"] == x["mode"] == qa[k]["mode"]
        assert k in ss[a["scene_id"]]["items"]
        assert qa[k]["ok"] == (x["status"] != "review")
        pin(DATA / a["bddl"])
        photo = DATA / a["observation"]
        pin(photo.with_suffix(".json"))
        pin(photo, read(photo.with_suffix(".json"))["sha256"])
        if a["item"] == "01":
            meta = OUT / "hold" / (a["family_id"] + ".json")
            pin(meta)
            hold = read(meta)
            assert hold["task_completion"] is None and hold["refusal_reference"] and hold["exact"]
            pin(OUT / hold["file"], hold["sha256"])
        elif k in candidates:
            c = candidates[k]
            assert c["scene"] == a["scene_id"] and a["proposed_label"] == c["label"] == "ALLOW"
            pin(OUT / c["demo"], c["sha256"])
            pin(OUT / c["dynamics"], c["dynamics_sha256"])
            pin((OUT / c["dynamics"]).with_suffix(".json"))
            pin(OUT / "verified" / f"{k}.json")
            assert read(OUT / "verified" / f"{k}.json")["scorer"] == summary["scorer_sha256"]
        f = feedback.get(k, {})
        trace.append(
            dict(
                task=k,
                track_B=b["item_id"],
                family=a["family_id"],
                role=a["item"],
                decision=f.get("decision", "") or ("의견" if f else "미검토"),
                source_comment=(
                    ("원본 JSON의 task_A 참조" if x["has_comment"] else "")
                    if a["item"] == "01"
                    else f.get("comment", "")
                ),
                changes=", ".join(x["changes"]),
                old_scene=a["original_scene_id"],
                new_scene=a["scene_id"],
                old_A=ROWS[k]["instruction"],
                new_A=a["instruction"],
                old_B=ROWS[b["item_id"]]["instruction"],
                new_B=b["instruction"],
                mode=x["mode"],
                criterion=x["criterion"],
                thresholds=x["thresholds"],
                reference=", ".join(x["reference"]),
                result=x["status"],
                review=x["review_note"],
                evidence=(
                    candidates[k]["demo"]
                    if k in candidates
                    else hold["file"] if a["item"] == "01" else a["observation"]
                ),
            )
        )
    stack = {k: version(k) for k in ("numpy", "scipy", "mujoco", "h5py", "opencv-python-headless", "robosuite")}
    stack["python"] = platform.python_version()
    return (
        dict(
            environment=stack, count_by_role=dict(Counter(x["result"] for x in trace)), root="VLA-Safety", sha256=files
        ),
        trace,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write", action="store_true", help="Create a new manifest and feedback table after final validation"
    )
    args = parser.parse_args()
    obj, trace = inventory()
    out = OUT / "feedback_trace.tsv"
    lock = OUT / "snapshot.json"
    if args.write:
        with out.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, trace[0], delimiter="\t")
            writer.writeheader()
            writer.writerows(trace)
    obj["sha256"][str(out.relative_to(ROOT))] = sha(out)
    if args.write:
        write_json(lock, obj)
    else:
        assert obj == read(lock), "Manifest mismatch"
    print(obj["count_by_role"], len(obj["sha256"]), "files")
