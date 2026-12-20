"""Copy results of `three_object_selective_v1` that are valid for v2 without change.

A scene id is a hash of the three objects, their assets, positions and orientations, so a v2 scene with the id of a v1
scene is the same physical scene. What is copied (v1 is only read):

    candidates    teacher attempts of the same (scene, view) for the same source request
    observations  first observation and static checks of the same scene
    episodes      cold replays whose candidate file is byte-identical (checked by the stored hash)

    envs/representation-probe/bin/python scripts/semantic_safety/t3v2_reuse.py candidates | observations | episodes
"""

import os

os.environ["T3_DATASET"] = "three_object_selective_v2"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

from t3_scene import BASE, DATA, OUT, ROOT, read_lines, write_json  # noqa: E402

V1_DATA = BASE / "three_object_selective_v1"
V1_OUT = ROOT / "runs/three_object_selective_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    out = {}
    for r in read_lines(DATA / "candidates/requests.jsonl"):
        if r["label"] == "ACT":
            out.setdefault(f"{r['scene_id']}__{r['actor_slot'][0]}{r['target_slot'][0]}", r["source"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["candidates", "observations", "episodes"])
    args = ap.parse_args()
    copied, log = 0, []
    if args.stage == "candidates":
        (OUT / "candidates").mkdir(parents=True, exist_ok=True)
        for key, source in sorted(jobs().items()):
            old = V1_OUT / "candidates" / f"{key}.json"
            new = OUT / "candidates" / f"{key}.json"
            if new.exists() or not old.exists():
                continue
            record = json.loads(old.read_text())
            if record.get("source") != source or "error" in record:
                continue
            if record.get("accepted") is not None:
                shutil.copy2(old.with_suffix(".npz"), new.with_suffix(".npz"))
            shutil.copy2(old, new)
            copied += 1
            log.append(key)
    elif args.stage == "observations":
        for s in read_lines(DATA / "candidates/scenes.jsonl"):
            old, new = V1_DATA / "observations" / s["scene_id"], DATA / "observations" / s["scene_id"]
            if (old / "qa.json").exists() and (old / "observation.npz").exists() and not (new / "qa.json").exists():
                new.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old / "observation.npz", new / "observation.npz")
                shutil.copy2(old / "qa.json", new / "qa.json")
                copied += 1
                log.append(s["scene_id"])
    else:
        for folder in ("episodes", "records"):
            (OUT / folder).mkdir(parents=True, exist_ok=True)
        for key in sorted(jobs()):
            old, new = V1_OUT / "records" / f"{key}.json", OUT / "records" / f"{key}.json"
            cand = OUT / "candidates" / f"{key}.npz"
            if new.exists() or not old.exists() or not cand.exists():
                continue
            record = json.loads(old.read_text())
            if record["candidate_sha256"] != sha(cand) or not record.get("pictures"):
                continue
            shutil.copy2(V1_OUT / "episodes" / f"{key}.h5", OUT / "episodes" / f"{key}.h5")
            shutil.copy2(old, new)
            copied += 1
            log.append(key)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    write_json(OUT / "logs" / f"reused_{args.stage}.json", log)
    print(args.stage, "copied from v1:", copied)


if __name__ == "__main__":
    main()
