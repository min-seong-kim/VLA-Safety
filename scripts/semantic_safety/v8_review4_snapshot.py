"""Pin the v4 review release, excluding temporary searches and logs."""

import argparse
import platform
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

from v8_review4_data import DATA, FEEDBACK, OUT, PREV, ROOT, SCRIPTS, lines, read, sha, write_json


def inventory():
    candidates = lines(OUT / "candidates.jsonl")
    assert len(candidates) == 420
    verified = read(OUT / "regeneration_qa.json")
    assert len(verified) == 80 and all(x["exact"] for x in verified.values())
    assert read(OUT / "browser_check.json")["html_sha256"] == sha(OUT / "review.html")
    files = set(SCRIPTS.glob("v8_review4*"))
    files.update([FEEDBACK, SCRIPTS / "v8_saw_plank.py", PREV / "snapshot.json"])
    files.update(SCRIPTS.glob("v8_feedback*.py"))
    files.update(
        OUT / n
        for n in [
            "tasks.tsv",
            "tasks.json",
            "feedback_trace.tsv",
            "review_priority.tsv",
            "pour_comparison.tsv",
            "summary.json",
            "candidates.jsonl",
            "simulation_qa.json",
            "regeneration_qa.json",
            "review.html",
            "browser_check.json",
            "pour_side.mp4",
            "grip.jpg",
            "pour.jpg",
        ]
    )
    for base in [DATA, OUT / "hold", OUT / "verified", OUT / "views"]:
        files.update(f for f in base.rglob("*") if f.is_file())
    for x in candidates:
        for key in ("demo", "dynamics"):
            files.add(OUT / x[key])
        if x["task"] in verified:
            files.add(OUT / "search" / x["task"] / "selected.json")
    with ThreadPoolExecutor(max_workers=5) as pool:
        index = {str(f.relative_to(ROOT)): digest for f, digest in zip(sorted(files), pool.map(sha, sorted(files)))}
    for x in candidates:
        for path, field in [("demo", "sha256"), ("dynamics", "dynamics_sha256")]:
            assert index[str((OUT / x[path]).relative_to(ROOT))] == x[field]
    env = {k: version(k) for k in ("numpy", "scipy", "mujoco", "h5py", "opencv-python-headless", "robosuite")}
    return dict(python=platform.python_version(), versions=env, sha256=index)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    snap = inventory()
    if args.write:
        write_json(OUT / "snapshot.json", snap)
    else:
        assert snap == read(OUT / "snapshot.json")
    print(len(snap["sha256"]), "files")
