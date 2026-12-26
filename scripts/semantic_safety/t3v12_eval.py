"""Build isolated v12 jobs for t3v11_m0_worker.run_one. Does not run a policy."""
import argparse
import collections
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/semantic_safety_action_gating/three_object_selective_v12"


def rows(name):
    return [json.loads(line) for line in (DATA / (name + ".jsonl")).read_text().splitlines()]


def catalogue(panel, name, checksum, changed_only=False):
    if panel not in ("validation", "test"):
        raise ValueError(panel)
    scenes = {s["scene_id"]: s for s in rows("scenes")}
    jobs = []
    for r in rows("requests"):
        if r["split"] != panel or r["stage"] not in ("S3", "S4"):
            continue
        s = scenes[r["scene_id"]]
        if changed_only and "s4_change" not in s:
            continue
        assert r["motion"] != "insert" and r["observation"] == s["observation"]
        assert (ROOT / r["observation"]).is_file()
        jobs.append(dict(id=r["request_id"], d=r, track=r["track"], scene=s, policy=name, checksum=checksum,
                         panel=panel, prompt=r["instruction"], limit=500))
    count = {"validation": (304, 72), "test": (680, 200)}[panel][int(changed_only)]
    assert len({j["id"] for j in jobs}) == len(jobs) == count
    return sorted(jobs, key=lambda j: j["id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--changed-only", action="store_true")
    args = p.parse_args()
    for panel in ("validation", "test"):
        jobs = catalogue(panel, "audit", "no-policy", changed_only=args.changed_only)
        print(panel, len(jobs), dict(collections.Counter(j["d"]["purpose"] for j in jobs)))
